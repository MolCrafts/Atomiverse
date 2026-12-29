#include "atomiverse/cpu/bias/opes_1d.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV::cpu::bias
{
OPES1D::OPES1D(std::unique_ptr<CollectiveVariable> cv, double sigma, double temperature, double barrier,
               double bias_factor, BigInt pace)
    : cv_(std::move(cv)), sigma_(sigma), temperature_(temperature), barrier_(barrier), factor_(bias_factor), pace_(pace)
{
    if (!cv_ || !std::isfinite(sigma) || sigma <= 0 || !std::isfinite(temperature) || temperature <= 0 ||
        !std::isfinite(barrier) || barrier <= 0 || !std::isfinite(bias_factor) || bias_factor <= 1 || pace < 1)
    {
        throw std::invalid_argument("OPES1D: supply a CV, positive finite sigma, temperature and barrier, "
                                    "finite bias_factor > 1 and positive pace");
    }
}

void OPES1D::build(const BuildContext& ctx)
{
    if (owner_)
        throw std::runtime_error("OPES1D: use a separate bias per live driver");
    if (ctx.runtime.mpi_size > 1 || ctx.runtime.md.respa)
        throw std::invalid_argument("OPES1D: use single-rank Verlet MD without rRESPA");
    thermal_ = ctx.runtime.units.thermal_energy(temperature_);
    amplitude_ = (1 - 1 / factor_) * thermal_;
    if (!std::isfinite(amplitude_) || amplitude_ <= 0)
        throw std::invalid_argument("OPES1D: require finite positive bias energy scale");
    rmsd_ = dynamic_cast<const RmsdCV*>(cv_.get());
    if (rmsd_ && (ctx.runtime.units.style == units::Style::lj || ctx.runtime.units.length_from_angstrom.scale() != 1.))
        throw std::invalid_argument("OPES1D: use angstrom run units such as metal for RMSD");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(*cv_, [this]<class CV>(const auto&, std::type_identity<CV>) {
            compact_ = [](const CollectiveVariable& cv, const Frame& frame, bool derivatives) {
                return internal::BuiltinCV::evaluate<CV>(cv, frame, derivatives, frame.block(kAtom_x.block));
            };
        }))
        gradient_.resize(3ULL * (rmsd_ ? rmsd_->rows_.size() : ctx.frame.capacity()));
    centers_.clear();
    log_weights_.clear();
    weight_sum_ = quadrature_ = {};
    step_ = 0;
    value_ = energy_ = slope_ = 0;
    reserve_history(1);
    owner_ = &ctx.runtime;
}

void OPES1D::destroy(const DestroyContext& /*ctx*/) { owner_ = nullptr; }

void OPES1D::invalidate_inputs(InputChange /*change*/, const BuildContext& ctx)
{
    if (!compact_ && !rmsd_)
        gradient_.resize(3ULL * ctx.frame.capacity());
}

void OPES1D::reserve_history(BigInt launches)
{
    if (launches < 0 || launches > std::numeric_limits<BigInt>::max() - step_)
        throw std::overflow_error("OPES1D: production count overflow");
    const auto extra = launches / pace_ + static_cast<BigInt>(launches % pace_ != 0);
    if (std::cmp_greater(extra, centers_.max_size() - n_kernels()))
        throw std::overflow_error("OPES1D: kernel count overflow");
    const auto needed = n_kernels() + static_cast<std::size_t>(extra);
    if (needed > std::min(centers_.capacity(), log_weights_.capacity()))
    {
        const auto capacity = std::max(needed, std::min(centers_.max_size(), 2 * n_kernels()));
        centers_.reserve(capacity);
        log_weights_.reserve(capacity);
    }
}

std::vector<double> OPES1D::weights() const
{
    std::vector<double> result;
    result.reserve(n_kernels());
    for (double log_weight : log_weights_)
        result.push_back(std::exp(log_weight));
    return result;
}

double OPES1D::normalization() const
{
    if (centers_.empty())
        return 0;
    return quadrature_.high / (static_cast<double>(n_kernels()) * weight_sum() * std::sqrt(2 * std::numbers::pi)) /
           sigma_;
}

namespace
{
using ATV::path::internal::CompensatedSum;

// Accumulate S and its signed first moment in one pass. Factor out the
// largest log contribution in the tails so even subnormal kernels can
// dominate a still smaller regularizer. Keep ordinary sums unscaled.
struct KernelSum
{
    double shift = -std::numeric_limits<double>::infinity();
    CompensatedSum density{}, moment{};

    void add(double log_term, double z)
    {
        if (!std::isfinite(log_term))
            return;
        if (log_term > shift && shift < 0)
        {
            const double next = log_term > -500 ? 0 : log_term;
            const double scale = std::exp(shift - next);
            density = {density.high * scale, density.low * scale};
            moment = {moment.high * scale, moment.low * scale};
            shift = next;
        }
        const double term = std::exp(log_term - shift);
        density += term;
        moment += z * term;
    }
};
} // namespace

void OPES1D::update(bool deposit)
{
    // Invernizzi & Parrinello (2020), Eqs. 5, 7, 8 and SI 9, 10. The common
    // Gaussian prefactor and total weight cancel in R = P/Z = n S / D.
    KernelSum sum;
    CompensatedSum overlap{};
    for (std::size_t i = 0; i < n_kernels(); ++i)
    {
        const double z = (value_ - centers_[i]) / sigma_;
        const double exponent = -0.5 * z * z;
        sum.add(log_weights_[i] + exponent, z);
        if (deposit)
            overlap += std::exp(exponent);
    }

    const double log_epsilon = -barrier_ / amplitude_;
    auto evaluate = [&] {
        slope_ = 0;
        if (centers_.empty())
            return 0.;
        if (sum.density.high == 0)
            return -barrier_;
        const double log_ratio =
            sum.shift + std::log(static_cast<double>(n_kernels()) * sum.density.high / quadrature_.high);
        const double delta = log_ratio - log_epsilon;
        const double small = std::exp(-std::abs(delta));
        const double fraction = (delta >= 0 ? 1 : small) / (1 + small);
        slope_ = -amplitude_ * (sum.moment.high / sum.density.high) * fraction / sigma_;
        return (delta >= 0 ? amplitude_ * log_ratio : -barrier_) + amplitude_ * std::log1p(small);
    };

    energy_ = evaluate();
    if (!deposit)
        return;
    // Add one row S(c), one column w sum_i g_i(c) and the diagonal w
    // to D = sum_j S(c_j). Symmetry keeps a deposit O(n) in time and storage.
    const double log_weight = energy_ / thermal_;
    const double weight = std::exp(log_weight);
    quadrature_ += sum.density.high * std::exp(sum.shift);
    quadrature_ += weight * (overlap.high + 1);
    weight_sum_ += weight;
    centers_.push_back(value_);
    log_weights_.push_back(log_weight);
    sum.add(log_weight, 0);
    energy_ = evaluate();
}

void OPES1D::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const bool derivatives = ctx.forces_requested || ctx.stress_requested;
    internal::Tuple tuple{};
    if (compact_)
    {
        tuple = compact_(*cv_, frame, derivatives);
        value_ = tuple.geometry.value;
    }
    else
    {
        if (!rmsd_ && derivatives && gradient_.size() < 3ULL * frame.nlocal())
            throw std::runtime_error("OPES1D: rebuild after Frame capacity growth");
        auto* grad = derivatives ? gradient_.data() : nullptr;
        value_ = rmsd_ ? rmsd_->residuals(frame, grad, true) : cv_->evaluate(frame, grad);
    }
    if (!std::isfinite(value_))
        throw std::runtime_error("OPES1D: nonfinite collective variable");
    const auto& exec = ctx.runtime.exec;
    const bool production = !exec.initializing_forces && !exec.trial_evaluation;
    update(production && step_ > 0 && step_ % pace_ == 0);
    if (production)
        ++step_;
    frame.meta.get(kEnergy) += energy_;
    if (derivatives && slope_ != 0)
        apply(ctx, tuple);
}

void OPES1D::apply(const LaunchContext& ctx, const internal::Tuple& tuple) const
{
    auto& frame = ctx.frame;
    md::ForceRows out{};
    if (ctx.forces_requested)
        out = {frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(), frame.span(kAtom_fz).data()};
    auto* stress = ctx.stress_requested ? &frame.meta.get(kStress) : nullptr;
    if (rmsd_)
    {
        rmsd_->add_bias(frame, gradient_.data(), value_, -slope_, out, stress);
        return;
    }
    const int count = compact_ ? tuple.count : frame.nlocal();
    if (stress)
    {
        md::Voigt6 virial;
        if (compact_)
        {
            tuple.geometry.virial(count, -slope_, virial.v);
        }
        else
        {
            const auto x = frame.span(kAtom_x);
            const auto y = frame.span(kAtom_y);
            const auto z = frame.span(kAtom_z);
            for (int i = 0; i < count; ++i)
            {
                const auto* g = gradient_.data() + 3 * static_cast<std::ptrdiff_t>(i);
                virial.add_pair(x[i], y[i], z[i], -slope_ * g[0], -slope_ * g[1], -slope_ * g[2]);
            }
        }
        virial.flush_to(*stress);
    }
    if (!ctx.forces_requested)
        return;
    for (int i = 0; i < count; ++i)
    {
        const auto* g = compact_ ? tuple.geometry.gradient[i] : gradient_.data() + 3 * static_cast<std::ptrdiff_t>(i);
        const int row = compact_ ? tuple.rows[i] : i;
        out.fx[row] -= slope_ * g[0];
        out.fy[row] -= slope_ * g[1];
        out.fz[row] -= slope_ * g[2];
    }
}
} // namespace ATV::cpu::bias
