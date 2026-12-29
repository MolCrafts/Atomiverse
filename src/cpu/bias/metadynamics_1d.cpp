/// @file src/cpu/bias/metadynamics_1d.cpp
#include "atomiverse/cpu/bias/metadynamics_1d.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"
#include "torsion_difference.h"

namespace ATV::cpu::bias
{

Metadynamics1D::Metadynamics1D(std::unique_ptr<CollectiveVariable> cv, double height, double sigma, double temperature,
                               double bias_factor, int pace, bool periodic)
    : cv_(std::move(cv)), h0_(height), sigma_(sigma), temperature_(temperature), gamma_(bias_factor), pace_(pace),
      periodic_(periodic)
{
    if (!cv_)
        throw std::invalid_argument("Metadynamics1D: null CV");
    if (periodic_)
        internal::require_dihedral(*cv_);
    if (!std::isfinite(h0_) || !std::isfinite(sigma_) || !std::isfinite(temperature_) || !std::isfinite(gamma_) ||
        !(h0_ > 0.0) || !(sigma_ > 0.0) || !(temperature_ > 0.0) || !(gamma_ >= 1.0) || pace_ < 1)
        throw std::invalid_argument("Metadynamics1D: invalid parameters");
}

void Metadynamics1D::build(const BuildContext& ctx)
{
    if (ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("Metadynamics1D: use a single rank");
    rmsd_ = dynamic_cast<const RmsdCV*>(cv_.get());
    if (rmsd_ && (ctx.runtime.units.style == units::Style::lj || ctx.runtime.units.length_from_angstrom.scale() != 1.))
        throw std::invalid_argument("Metadynamics1D: use angstrom run units such as metal for RMSD");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(*cv_, [this]<class CV>(const auto&, std::type_identity<CV>) {
            compact_ = [](const CollectiveVariable& cv, const Frame& f, bool force) {
                return internal::BuiltinCV::evaluate<CV>(cv, f, force, f.block(kAtom_x.block));
            };
        }))
        grad_.resize(3ULL * (rmsd_ ? rmsd_->rows_.size() : ctx.frame.capacity()));
    hills_.clear();
    step_ = 0;
    last_u_ = last_cv_ = 0;
}

void Metadynamics1D::reserve_history(BigInt launches)
{
    // At most ceil(launches / pace) deposits regardless of the starting phase.
    const std::size_t extra = launches / pace_ + static_cast<BigInt>(launches % pace_ != 0);
    const auto needed = hills_.size() + extra;
    if (needed > hills_.capacity())
        hills_.reserve(std::max(needed, 2 * hills_.size()));
}

void Metadynamics1D::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx)
{
    if (!compact_ && !rmsd_)
        grad_.resize(3ULL * ctx.frame.capacity());
}

void Metadynamics1D::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    const bool stress = (compact_ != nullptr || rmsd_ != nullptr) && ctx.stress_requested;
    const bool need_gradient = ctx.forces_requested || stress;
    internal::Tuple tuple{};
    if (compact_)
    {
        tuple = compact_(*cv_, f, need_gradient);
        last_cv_ = tuple.geometry.value;
    }
    else if (rmsd_)
    {
        last_cv_ = rmsd_->residuals(f, need_gradient ? grad_.data() : nullptr, true);
    }
    else
    {
        if (need_gradient && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error("Metadynamics1D: rebuild after Frame capacity growth");
        last_cv_ = cv_->evaluate(f, need_gradient ? grad_.data() : nullptr);
    }

    last_u_ = 0;
    double scale = 0;
    auto sum = [&]<bool periodic> {
        for (const auto& hill : hills_)
        {
            // Normalize first so even a width whose square underflows is valid.
            const double d = periodic ? internal::torsion_difference(last_cv_, hill.center) : last_cv_ - hill.center;
            const double z = d / sigma_;
            const double g = hill.height * std::exp(-0.5 * z * z);
            last_u_ += g;
            // In the far tail z can be infinite while the Gaussian is zero.
            if (need_gradient && g != 0)
                scale += z * g;
        }
    };
    if (periodic_)
    {
        sum.template operator()<true>();
    }
    else
    {
        sum.template operator()<false>();
    }

    const bool production = !ctx.runtime.exec.initializing_forces && !ctx.runtime.exec.trial_evaluation;
    if (production && step_ > 0 && step_ % pace_ == 0)
    {
        double h = h0_;
        if (gamma_ > 1.0)
        {
            const double kT = ctx.runtime.units.boltzmann_constant() * temperature_;
            h *= std::exp(-last_u_ / ((gamma_ - 1.0) * kT));
        }
        hills_.push_back({last_cv_, h});
        last_u_ += h; // A hill at its own center has zero slope.
    }
    if (production)
        ++step_;
    f.meta.get(kEnergy) += last_u_;
    if (scale == 0)
        return;
    scale /= sigma_;
    if (rmsd_)
    {
        md::ForceRows out{};
        if (ctx.forces_requested)
            out = {f.span(kAtom_fx).data(), f.span(kAtom_fy).data(), f.span(kAtom_fz).data()};
        rmsd_->add_bias(f, grad_.data(), last_cv_, scale, out, stress ? &f.meta.get(kStress) : nullptr);
        return;
    }
    if (stress)
    {
        md::Voigt6 virial;
        tuple.geometry.virial(tuple.count, scale, virial.v);
        virial.flush_to(f.meta.get(kStress));
    }
    if (!ctx.forces_requested)
        return;
    auto fx = f.span(kAtom_fx);
    auto fy = f.span(kAtom_fy);
    auto fz = f.span(kAtom_fz);
    const int n = compact_ ? tuple.count : f.nlocal();
    for (int i = 0; i < n; ++i)
    {
        const auto* g = compact_ ? tuple.geometry.gradient[i] : grad_.data() + 3 * static_cast<std::ptrdiff_t>(i);
        const int row = compact_ ? tuple.rows[i] : i;
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}

} // namespace ATV::cpu::bias
