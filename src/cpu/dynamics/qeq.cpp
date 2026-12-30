/// @file cpu/dynamics/qeq.cpp
/// @brief QEq / fluctuating-charge equilibration.

#include "atomiverse/cpu/dynamics/qeq.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/qeq_pcg.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/dynamics/charge_packer.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/cpu/units/frame.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::md
{

namespace
{
namespace pcg = ATV::internal::qeq;

/// Dense symmetric positive-definite solve via Cholesky (row-major), the
/// same private per-TU pattern as the const-potential electrode solvers.
/// A is overwritten with L (lower).
void cholesky_factor(int n, std::vector<double>& A)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            double s = A[static_cast<std::size_t>(i) * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[static_cast<std::size_t>(i) * n + k] * A[static_cast<std::size_t>(j) * n + k];
            if (i == j)
            {
                if (!(s > 0.0) || !std::isfinite(s))
                {
                    throw std::runtime_error("QEq: hardness matrix not SPD (Cholesky); eta too "
                                             "small vs 1/r coupling");
                }
                A[static_cast<std::size_t>(i) * n + j] = std::sqrt(s);
            }
            else
            {
                A[static_cast<std::size_t>(i) * n + j] = s / A[static_cast<std::size_t>(j) * n + j];
            }
        }
    }
}

/// Forward/back substitution reusing an already-computed factor L in A.
void cholesky_substitute(int n, const std::vector<double>& L, std::vector<double>& x)
{
    for (int i = 0; i < n; ++i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = 0; k < i; ++k)
            s -= L[static_cast<std::size_t>(i) * n + k] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * n + i];
    }
    for (int i = n - 1; i >= 0; --i)
    {
        double s = x[static_cast<std::size_t>(i)];
        for (int k = i + 1; k < n; ++k)
            s -= L[static_cast<std::size_t>(k) * n + i] * x[static_cast<std::size_t>(k)];
        x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * n + i];
    }
}

void require_finite_positions(const cpu::Frame& frame)
{
    for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const StorageReal* q = frame.span(key);
        if (!std::all_of(q, q + frame.nlocal(), [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("QEq: nonfinite position");
    }
}

} // namespace

double QEq::coupling_(int i, int j, double r_sq) const
{
    if (!std::isfinite(r_sq))
        throw std::runtime_error("QEq: invalid distance");
    if (r_sq > cutoff_ * cutoff_)
        return 0;
    const double r = std::sqrt(r_sq);
    if (shielding_.empty())
    {
        if (!(r > 0))
            throw std::runtime_error("QEq: coincident atoms");
        return coulomb_ / r;
    }
    // Aktulga et al., Parallel Computing 38 (2012), 245–259.
    // Factor the seventh-degree taper about the upper endpoint to avoid cancellation.
    const double x = r / cutoff_;
    const double y2 = (1 - x) * (1 - x);
    const double taper = y2 * y2 * (1 + x * (4 + x * (10 + 20 * x)));
    return coulomb_ * taper / std::cbrt(r_sq * r + shielding_[i] * shielding_[j]);
}

QEq::QEq(double cutoff) : QEq(cutoff, 0.0) {}

QEq::QEq(double cutoff, double qtot) : cutoff_(cutoff), qtot_(qtot)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("QEq: cutoff must be finite and > 0 [length]");
    set_total_charge(qtot);
}

void QEq::set_total_charge(double qtot)
{
    if (!std::isfinite(qtot))
        throw std::invalid_argument("QEq: qtot must be finite [charge]");
    if (qtot != 0 && shielded_())
        throw std::invalid_argument("QEq: shielded charges require a neutral target");
    if (qtot != qtot_)
        ++revision_;
    qtot_ = qtot;
}

void QEq::set_type(int type, double chi, double eta, std::optional<double> gamma)
{
    if (!std::isfinite(chi))
        throw std::invalid_argument("QEq: chi must be finite");
    if (!(eta > 0.0) || !std::isfinite(eta))
        throw std::invalid_argument("QEq: eta must be > 0 [energy/charge²]");
    if (!params_.empty() && shielded_() != gamma.has_value())
        throw std::invalid_argument("QEq: supply gamma for all types or none");
    TypeParam param{type, chi, eta, std::nullopt};
    if (gamma)
    {
        if (qtot_ != 0)
            throw std::invalid_argument("QEq: shielded charges require a neutral target");
        if (!(*gamma > 0) || !std::isfinite(*gamma))
            throw std::invalid_argument("QEq: gamma must be finite and positive [1/length]");
        param.shielding = std::pow(*gamma, -1.5);
    }
    predicted_ = false;
    const auto it = std::ranges::find(params_, type, &TypeParam::type);
    if (it == params_.end())
    {
        params_.push_back(param);
    }
    else
    {
        *it = param;
    }
    ++revision_;
}

void QEq::prepare_(const cpu::Frame& frame, const units::UnitSystem& run)
{
    predicted_ = false;
    coulomb_ = run.coulomb_constant();
    if (shielded_())
    {
        const auto& u = run.physical();
        constexpr auto metal = units::PhysicalUnits::from_style("metal");
        hardness_scale_ = units::convert(1., metal.energy() / (metal.charge() * metal.charge()),
                                         u.energy() / (u.charge() * u.charge()));
        coulomb_ = 14.4 * hardness_scale_ * run.length_from_angstrom(1.);
    }
    const std::size_t n = frame.nlocal();
    if (!n && qtot_ != 0.)
        throw std::invalid_argument("QEq: nonzero target on an empty frame");
    if (n && params_.empty())
        throw std::runtime_error("QEq: register per-type parameters via set_type(type, chi, eta)");
    offsets_.resize(n + 1);
    inverse_eta_.resize(n);
    shielding_.resize(shielded_() ? n : 0);
    chi_i_.resize(n);
    eta_i_.resize(n);
    s_.resize(n);
    t_.resize(n);
    residual_.resize(n);
    direction_.resize(n);
    product_.resize(n);
    q_.reserve(n);
    if (n)
        collect_params_(frame);
}

void QEq::run(cpu::Frame& frame, std::string_view style)
{
    if (mounted_)
        throw std::logic_error("QEq: use a separate model for a standalone solve during an MD trajectory");
    const auto run_units = units::from_style(style);
    units::Conversion length;
    units::Conversion restore;
    if (units::needs_conversion(frame, style))
    {
        const auto source =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto target = units::PhysicalUnits::from_style(style);
        length = units::Conversion(source.length(), target.length());
        restore = units::Conversion(target.charge(), source.charge());
    }
    prepare_(frame, units::for_frame(run_units, frame));
    if (frame.nlocal() > 0)
    {
        collect_edges_(frame, length);
        constexpr int kDirect = 16; // Cholesky is exact and as fast for a molecule.
        if (shielded_() || (frame.nlocal() > kDirect && diagonally_dominant_()))
        {
            pcg_solve_([&] { multiply_edges_(); });
        }
        else
        {
            dense_solve_();
        }
    }
    write_(frame, restore);
}

void QEq::build(const BuildContext& ctx)
{
    prepare_(ctx.frame, ctx.runtime.units);
    const std::size_t n = ctx.frame.nlocal();
    history_.resize(shielded_() ? n : 0);
    // Half the expected coordination at uniform density, plus 25% headroom.
    // Bound the reservation, never the number of interactions.
    double per_atom = 64;
    if (shielded_() && ctx.frame.box.volume() > 0)
    {
        per_atom = std::max(per_atom, 1.25 * (2 * std::numbers::pi / 3) * cutoff_ * cutoff_ * cutoff_ * n /
                                          ctx.frame.box.volume());
    }
    constexpr std::size_t budget = (1ULL << 30) / (sizeof(double) + sizeof(int));
    const auto count = static_cast<std::size_t>(std::min<double>({budget, n * per_atom, n * (0.5 * n)}));
    partners_.reserve(count);
    weights_.reserve(count);
    mounted_ = true;
}

void QEq::launch(const LaunchContext& ctx)
{
    collect_params_(ctx.frame);
    const int n = ctx.frame.nlocal();
    const NearestPairs pairs(ctx, NeighborListMode::Half, cutoff_, "QEq");
    require_finite_positions(ctx.frame);
    const auto tags = ctx.frame.span(kAtom_tag);
    if (predicted_)
    {
        for (int i = 0; i < n; ++i)
            predicted_ &= history_[i].tag == tags[i];
    }

    partners_.clear();
    weights_.clear();
    const auto capacity = std::min(partners_.capacity(), weights_.capacity());
    bool overflow = false;
    for (int i = 0; i < n && !overflow; ++i)
    {
        offsets_[i] = weights_.size();
        pairs.for_each(i, [&](int j, double, double, double, double r2) {
            if (weights_.size() == capacity)
            {
                overflow = true;
                return;
            }
            weights_.push_back(coupling_(i, j, r2));
            partners_.push_back(j);
        });
    }
    offsets_[n] = weights_.size();
    if (overflow)
    {
        pcg_solve_([&] {
            for (int i = 0; i < n; ++i)
            {
                pairs.for_each(i, [&](int j, double, double, double, double r2) {
                    const double w = coupling_(i, j, r2);
                    for (int d = 0; d < 2; ++d)
                    {
                        product_[i][d] += w * direction_[j][d];
                        product_[j][d] += w * direction_[i][d];
                    }
                });
            }
        });
    }
    else
    {
        pcg_solve_([&] { multiply_edges_(); });
    }
    write_(ctx.frame);
    ChargePacker::forward(ctx);
    if (shielded_())
    {
        for (int i = 0; i < n; ++i)
        {
            auto& h = history_[i];
            if (!predicted_)
                h = {};
            h = {tags[i], {s_[i], h.s[0], h.s[1], h.s[2]}, {t_[i], h.t[0], h.t[1]}};
        }
        predicted_ = true;
    }
}

double QEq::net_charge() const
{
    double s = 0.0;
    for (double qi : q_)
        s += qi;
    return s;
}

void QEq::collect_params_(const cpu::Frame& frame)
{
    const int n = frame.nlocal();
    auto type = frame.span(kAtom_type);
    if (static_cast<std::size_t>(n) != chi_i_.size())
        throw std::runtime_error("QEq: rebuild after changing the atom count");
    for (int i = 0; i < n; ++i)
    {
        const int ti = static_cast<int>(type[i]);
        const TypeParam* found = nullptr;
        for (const auto& p : params_)
        {
            if (p.type == ti)
            {
                found = &p;
                break;
            }
        }
        if (!found)
        {
            throw std::runtime_error("QEq: no set_type parameters for atom type " + std::to_string(ti) +
                                     " (no fallback)");
        }
        chi_i_[static_cast<std::size_t>(i)] = found->chi;
        eta_i_[static_cast<std::size_t>(i)] = found->eta;
        inverse_eta_[i] = 1 / found->eta;
        if (found->shielding)
            shielding_[i] = *found->shielding;
    }
}

void QEq::dense_solve_()
{
    iterations_ = {};
    const std::size_t n = s_.size();
    std::vector<double> factor(n * n);
    for (std::size_t i = 0; i < n; ++i)
    {
        factor[i * n + i] = eta_i_[i];
        s_[i] = -chi_i_[i];
        t_[i] = -1.0;
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        for (auto k = offsets_[i]; k < offsets_[i + 1]; ++k)
        {
            const std::size_t j = partners_[k];
            factor[std::max(i, j) * n + std::min(i, j)] = weights_[k];
        }
    }
    cholesky_factor(static_cast<int>(n), factor);
    cholesky_substitute(static_cast<int>(n), factor, s_);
    cholesky_substitute(static_cast<int>(n), factor, t_);
}

void QEq::collect_edges_(const cpu::Frame& frame, units::Conversion length)
{
    require_finite_positions(frame);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const int n = frame.nlocal();
    double reach = length.inverse(cutoff_);
    // No nearest image is farther than half the sum of the cell vectors.
    if (std::ranges::all_of(frame.box.periodic(), [](bool p) { return p; }))
    {
        double sum = 0;
        for (const Vec3& e : {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}})
            sum += frame.box.to_cartesian(e).norm();
        reach = std::min(reach, 0.5 * sum);
    }
    // The list only selects candidates. Rounding of the positions and of the
    // unit conversion must not lose a pair at the inclusive cutoff.
    double extent = reach;
    for (int i = 0; i < n; ++i)
        extent = std::max<double>({extent, std::abs(x[i]), std::abs(y[i]), std::abs(z[i])});
    reach += 16 * std::numeric_limits<StorageReal>::epsilon() * extent;

    FramePairs list(frame, reach, NeighborListMode::Half);
    const auto context = list.context();
    const NearestPairs pairs(context, NeighborListMode::Half, reach, "QEq");
    weights_.clear();
    partners_.clear();
    for (int i = 0; i < n; ++i)
    {
        offsets_[i] = weights_.size();
        pairs.for_each(i, [&](int j, double, double, double, double) {
            // Convert the displacement. Converted positions can round a
            // translated pair outside the cutoff.
            double dx = x[j] - x[i];
            double dy = y[j] - y[i];
            double dz = z[j] - z[i];
            frame.box.min_image(dx, dy, dz);
            const Vec3 d{length(dx), length(dy), length(dz)};
            const double w = coupling_(i, j, d.norm_squared());
            if (w != 0.0)
            {
                weights_.push_back(w);
                partners_.push_back(j);
            }
        });
    }
    offsets_[n] = weights_.size();
}

bool QEq::diagonally_dominant_() const
{
    std::vector<double> row_sum(eta_i_.size());
    for (std::size_t i = 0; i < row_sum.size(); ++i)
    {
        for (auto k = offsets_[i]; k < offsets_[i + 1]; ++k)
        {
            row_sum[i] += weights_[k];
            row_sum[partners_[k]] += weights_[k];
        }
    }
    // Strict dominance certifies a positive definite matrix. Keep a margin for conditioning.
    for (std::size_t i = 0; i < row_sum.size(); ++i)
    {
        if (row_sum[i] > .9 * eta_i_[i])
            return false;
    }
    return true;
}

// Both lanes share compressed half rows. Only the partner product scatters.
void QEq::multiply_edges_()
{
    for (std::size_t i = 0; i < product_.size(); ++i)
    {
        Pair sum = product_[i];
        const Pair p = direction_[i];
        // Independent partial sums overlap the two chains of multiply-adds.
        // Only the row reduction changes order. PCG still checks the true
        // residual (relative tolerance 1e-12 for shielded charges).
        Pair odd{};
        const auto add = [&](std::size_t k, Pair& row) {
            const int j = partners_[k];
            const double w = weights_[k];
            const Pair q = direction_[j];
            for (int d = 0; d < 2; ++d)
            {
                row[d] += w * q[d];
                product_[j][d] += w * p[d];
            }
        };
        auto k = offsets_[i];
        const auto end = offsets_[i + 1];
        for (; k + 1 < end; k += 2)
        {
            add(k, sum);
            add(k + 1, odd);
        }
        if (k < end)
            add(k, sum);
        for (int d = 0; d < 2; ++d)
            sum[d] += odd[d];
        product_[i] = sum;
    }
}

QEq::Pair QEq::initial_guess_()
{
    const int n = static_cast<int>(s_.size());
    Pair norm{0, static_cast<double>(n)};
    for (int i = 0; i < n; ++i)
    {
        s_[i] = t_[i] = 0;
        if (predicted_)
        {
            const auto& h = history_[i];
            s_[i] = 4 * h.s[0] - 6 * h.s[1] + 4 * h.s[2] - h.s[3];
            t_[i] = 3 * h.t[0] - 3 * h.t[1] + h.t[2];
        }
        norm[0] += chi_i_[i] * chi_i_[i];
    }
    if (norm[0] == 0)
        std::ranges::fill(s_, 0.);
    return norm;
}

double QEq::pcg_update_(int d, double rho)
{
    const int n = static_cast<int>(s_.size());
    double curvature = 0;
    for (int i = 0; i < n; ++i)
        curvature += direction_[i][d] * product_[i][d];
    if (!(curvature > 0) || !std::isfinite(curvature))
        throw std::runtime_error("QEq: nonpositive or invalid curvature");
    const double alpha = rho / curvature;
    auto& solution = d == 0 ? s_ : t_;
    double next = 0;
    for (int i = 0; i < n; ++i)
    {
        solution[i] += alpha * direction_[i][d];
        double& r = residual_[i][d];
        r -= alpha * product_[i][d];
        next += r * r * inverse_eta_[i];
    }
    const double beta = next / rho;
    for (int i = 0; i < n; ++i)
        direction_[i][d] = residual_[i][d] * inverse_eta_[i] + beta * direction_[i][d];
    ++iterations_[d];
    return next;
}

void QEq::pcg_solve_(const auto& multiply_off_diagonal)
{
    const int n = static_cast<int>(s_.size());
    iterations_ = {};
    const bool shield = shielded_();
    auto multiply = [&] {
        for (int i = 0; i < n; ++i)
        {
            for (int d = 0; d < 2; ++d)
                product_[i][d] = eta_i_[i] * direction_[i][d];
        }
        multiply_off_diagonal();
    };
    const Pair norm = initial_guess_();
    // Recompute b-Hx at entry and after convergence. A drifted residual
    // restarts the same two-lane solve within the original update budget.
    const auto restart = [&](bool zero_guess) {
        if (!zero_guess)
        {
            for (int i = 0; i < n; ++i)
                direction_[i] = {s_[i], t_[i]};
            multiply();
        }
        Pair error{};
        for (int i = 0; i < n; ++i)
        {
            const Pair hx = zero_guess ? Pair{} : product_[i];
            residual_[i] = {-chi_i_[i] - hx[0], -1 - hx[1]};
            for (int d = 0; d < 2; ++d)
            {
                direction_[i][d] = residual_[i][d] * inverse_eta_[i];
                error[d] += direction_[i][d] * residual_[i][d];
            }
        }
        if (!std::isfinite(error[0]) || !std::isfinite(error[1]))
            throw std::runtime_error("QEq: nonfinite residual");
        return error;
    };
    Pair rho = restart(!predicted_);
    Pair threshold{};
    // Shielded stopping norm is sqrt(r^T D^-1 r)/||b|| in eV and e.
    for (int d = 0; d < 2; ++d)
        threshold[d] = shield ? 1e-24 * norm[d] / hardness_scale_ : pcg::residual_tol_sq * rho[d];
    const Pair initial = rho;
    const auto active = [&](int d) { return rho[d] > threshold[d]; };
    const int limit = pcg::max_iterations - (shield ? 1 : 0);
    int iter = 0;
    for (;;)
    {
        while (iter < limit && (active(0) || active(1)))
        {
            ++iter;
            multiply();
            for (int d = 0; d < 2; ++d)
            {
                if (!active(d))
                    continue;
                rho[d] = pcg_update_(d, rho[d]);
            }
        }
        if (active(0) || active(1))
            break;
        rho = restart(false);
        if (!shield)
        {
            if (rho[0] <= pcg::recomputed_tol_sq * initial[0] && rho[1] <= pcg::recomputed_tol_sq * initial[1])
                return;
            break;
        }
        if (!active(0) && !active(1))
            return;
    }
    throw std::runtime_error("QEq: failed residual check");
}

void QEq::write_(cpu::Frame& frame, units::Conversion restore)
{
    const int n = frame.nlocal();
    q_.resize(n);
    if (n == 0)
    {
        iterations_ = {};
        energy_ = 0;
        return;
    }
    double s_sum = 0.0;
    double t_sum = 0.0;
    for (int i = 0; i < n; ++i)
    {
        s_sum += s_[i];
        t_sum += t_[i];
    }
    // For SPD H the denominator is -1ᵀ H⁻¹ 1 < 0 in every unit style.
    if (!(t_sum < 0) || !std::isfinite(t_sum))
        throw std::runtime_error("QEq: invalid charge constraint denominator");
    const double u = (s_sum - qtot_) / t_sum;
    double chi_q = 0.0;
    for (int i = 0; i < n; ++i)
    {
        q_[i] = s_[i] - u * t_[i];
        chi_q += chi_i_[i] * q_[i];
    }
    // Hq = -χ + u1, so the objective needs no second matrix traversal.
    const double objective = 0.5 * (chi_q + u * qtot_);
    if (!std::isfinite(objective))
        throw std::runtime_error("QEq: nonfinite solution");
    energy_ = objective;

    auto charge = frame.span(kAtom_charge);
    for (int i = 0; i < n; ++i)
        charge[i] = restore(q_[static_cast<std::size_t>(i)]);
}

} // namespace ATV::cpu::md
