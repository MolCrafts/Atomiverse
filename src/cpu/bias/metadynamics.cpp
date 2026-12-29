/// @file src/cpu/bias/metadynamics.cpp
#include "atomiverse/cpu/bias/metadynamics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV::cpu::bias
{

struct Metadynamics::Scratch
{
    internal::Tuple (*compact)(const CollectiveVariable&, const Frame&, bool) = nullptr;
    internal::Tuple tuple{};
    const RmsdCV* rmsd = nullptr;
    std::vector<double> gradient;
};

Metadynamics::Metadynamics(Metadynamics&&) noexcept = default;
Metadynamics::~Metadynamics() = default;

Metadynamics::Metadynamics(std::vector<std::unique_ptr<CollectiveVariable>> cvs, double height,
                           std::vector<double> sigma, double temperature, double bias_factor, BigInt pace)
    : cvs_(std::move(cvs)), h0_(height), sigma_(std::move(sigma)), temperature_(temperature), gamma_(bias_factor),
      pace_(pace)
{
    if (cvs_.empty())
        throw std::invalid_argument("Metadynamics: empty CV set");
    for (const auto& c : cvs_)
    {
        if (!c)
            throw std::invalid_argument("Metadynamics: null CV");
    }
    if (sigma_.size() != cvs_.size())
        throw std::invalid_argument("Metadynamics: sigma size != n_cv");
    if (!std::isfinite(h0_) || !std::isfinite(temperature_) || !std::isfinite(gamma_) || !(h0_ > 0.0) ||
        !(temperature_ > 0.0) || !(gamma_ >= 1.0) || pace_ < 1)
        throw std::invalid_argument("Metadynamics: invalid parameters");
    for (double s : sigma_)
    {
        if (!std::isfinite(s) || s <= 0.0)
            throw std::invalid_argument("Metadynamics: sigma must be finite and positive");
    }
}

void Metadynamics::build(const BuildContext& ctx)
{
    if (owner_)
        throw std::runtime_error("Metadynamics: use a separate bias per live driver");
    if (ctx.runtime.mpi_size > 1 || ctx.runtime.md.respa)
        throw std::invalid_argument("Metadynamics: use single-rank Verlet MD without rRESPA");
    tempering_energy_ = (gamma_ - 1) * ctx.runtime.units.thermal_energy(temperature_);
    if (gamma_ > 1 && (!std::isfinite(tempering_energy_) || tempering_energy_ <= 0))
        throw std::invalid_argument("Metadynamics: require a positive finite tempering energy");
    scratch_.resize(ndim());
    for (std::size_t a = 0; a < ndim(); ++a)
    {
        auto& work = scratch_[a];
        work.rmsd = dynamic_cast<const RmsdCV*>(cvs_[a].get());
        if (work.rmsd &&
            (ctx.runtime.units.style == units::Style::lj || ctx.runtime.units.length_from_angstrom.scale() != 1.))
            throw std::invalid_argument("Metadynamics: use whole coordinates and angstrom run units for RMSD");
        cvs_[a]->build(ctx.frame);
        if (!internal::BuiltinCV::visit(cv(a), [&work]<class CV>(const auto&, std::type_identity<CV>) {
                work.compact = [](const CollectiveVariable& coordinate, const Frame& frame, bool derivatives) {
                    return internal::BuiltinCV::evaluate<CV>(coordinate, frame, derivatives,
                                                             frame.block(kAtom_x.block));
                };
            }))
            work.gradient.resize(3ULL * (work.rmsd ? work.rmsd->rows_.size() : ctx.frame.capacity()));
    }
    last_s_.assign(ndim(), 0);
    z_.resize(ndim());
    moment_.resize(ndim());
    centers_.clear();
    heights_.clear();
    step_ = 0;
    last_u_ = 0;
    reserve_history(8);
    owner_ = &ctx.runtime;
}

void Metadynamics::destroy(const DestroyContext& /*ctx*/) { owner_ = nullptr; }

void Metadynamics::invalidate_inputs(InputChange /*change*/, const BuildContext& ctx)
{
    for (auto& work : scratch_)
    {
        if (!work.compact && !work.rmsd)
            work.gradient.resize(3ULL * ctx.frame.capacity());
    }
}

void Metadynamics::reserve_history(BigInt launches)
{
    if (launches < 0 || launches > std::numeric_limits<BigInt>::max() - step_)
        throw std::overflow_error("Metadynamics: production count overflow");
    const auto extra = launches / pace_ + static_cast<BigInt>(launches % pace_ != 0);
    const auto limit = std::min(heights_.max_size(), centers_.max_size() / ndim());
    if (std::cmp_greater(extra, limit - n_hills()))
        throw std::overflow_error("Metadynamics: hill storage overflow");
    const auto needed = n_hills() + static_cast<std::size_t>(extra);
    if (needed > std::min(heights_.capacity(), centers_.capacity() / ndim()))
    {
        const auto capacity = std::max(needed, std::min(limit, 2 * n_hills()));
        centers_.reserve(capacity * ndim());
        heights_.reserve(capacity);
    }
}

void Metadynamics::update(bool derivatives, bool deposit)
{
    // Each joint Gaussian G contributes G*z[a]/sigma[a] to -dV/ds[a].
    // Accumulate all moments in one O(hills * ndim) pass, then scale once per axis.
    last_u_ = 0;
    if (derivatives)
        std::ranges::fill(moment_, 0.);
    for (std::size_t k = 0; k < n_hills(); ++k)
    {
        double norm2 = 0;
        for (std::size_t a = 0; a < ndim(); ++a)
        {
            z_[a] = (last_s_[a] - centers_[k * ndim() + a]) / sigma_[a];
            norm2 += z_[a] * z_[a];
        }
        const double g = heights_[k] * std::exp(-0.5 * norm2);
        last_u_ += g;
        if (derivatives && g != 0) // z may overflow in a vanishing tail.
        {
            for (std::size_t a = 0; a < ndim(); ++a)
                moment_[a] += g * z_[a];
        }
    }
    if (deposit)
    {
        if (n_hills() == heights_.capacity() || centers_.capacity() - centers_.size() < ndim())
            throw std::runtime_error("Metadynamics: exhausted MD hill budget");
        const double h = gamma_ == 1 ? h0_ : h0_ * std::exp(-last_u_ / tempering_energy_);
        centers_.insert(centers_.end(), last_s_.begin(), last_s_.end());
        heights_.push_back(h);
        last_u_ += h; // The new hill is stationary at this point.
    }
}

void Metadynamics::launch(const LaunchContext& ctx)
{
    auto& frame = ctx.frame;
    const bool derivatives = ctx.forces_requested || ctx.stress_requested;
    for (std::size_t a = 0; a < ndim(); ++a)
    {
        auto& work = scratch_[a];
        if (work.compact)
        {
            work.tuple = work.compact(cv(a), frame, derivatives);
            last_s_[a] = work.tuple.geometry.value;
        }
        else
        {
            if (derivatives && !work.rmsd && work.gradient.size() < 3ULL * frame.nlocal())
                throw std::runtime_error("Metadynamics: rebuild after Frame capacity growth");
            auto* grad = derivatives ? work.gradient.data() : nullptr;
            last_s_[a] = work.rmsd ? work.rmsd->residuals(frame, grad, true) : cv(a).evaluate(frame, grad);
        }
        if (!std::isfinite(last_s_[a]))
            throw std::runtime_error("Metadynamics: nonfinite collective variable");
    }
    const auto& exec = ctx.runtime.exec;
    const bool production = !exec.initializing_forces && !exec.trial_evaluation;
    update(derivatives, production && step_ > 0 && step_ % pace_ == 0);
    if (production)
        ++step_;
    frame.meta.get(kEnergy) += last_u_;
    if (derivatives && !heights_.empty())
        apply(ctx);
}

void Metadynamics::apply(const LaunchContext& ctx) const
{
    auto& frame = ctx.frame;
    md::ForceRows out{};
    if (ctx.forces_requested)
        out = {frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(), frame.span(kAtom_fz).data()};
    auto* stress = ctx.stress_requested ? &frame.meta.get(kStress) : nullptr;
    for (std::size_t a = 0; a < ndim(); ++a)
    {
        const double scale = moment_[a] / sigma_[a];
        if (scale == 0)
            continue;
        const auto& work = scratch_[a];
        if (work.rmsd)
        {
            work.rmsd->add_bias(frame, work.gradient.data(), last_s_[a], scale, out, stress);
            continue;
        }
        const auto& tuple = work.tuple;
        const int count = work.compact ? tuple.count : frame.nlocal();
        md::Voigt6 virial;
        if (stress && work.compact)
            tuple.geometry.virial(count, scale, virial.v);
        for (int i = 0; i < count; ++i)
        {
            const auto* g =
                work.compact ? tuple.geometry.gradient[i] : work.gradient.data() + 3 * static_cast<std::ptrdiff_t>(i);
            if (stress && !work.compact)
            {
                virial.add_pair(frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i], scale * g[0],
                                scale * g[1], scale * g[2]);
            }
            if (ctx.forces_requested)
            {
                const int row = work.compact ? tuple.rows[i] : i;
                out.fx[row] += scale * g[0];
                out.fy[row] += scale * g[1];
                out.fz[row] += scale * g[2];
            }
        }
        if (stress)
            virial.flush_to(*stress);
    }
}

} // namespace ATV::cpu::bias
