/// @file src/cpu/bias/metadynamics_1d.cpp
#include "atomiverse/cpu/bias/metadynamics_1d.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

Metadynamics1D::Metadynamics1D(std::unique_ptr<CollectiveVariable> cv,
                               double height, double sigma, double temperature,
                               double bias_factor, int pace)
    : cv_(std::move(cv)), h0_(height), sigma_(sigma), temperature_(temperature),
      gamma_(bias_factor), pace_(pace) {
    if (!cv_)
        throw std::invalid_argument("Metadynamics1D: null CV");
    if (!std::isfinite(h0_) || !std::isfinite(sigma_)
        || !std::isfinite(temperature_) || !std::isfinite(gamma_)
        || !(h0_ > 0.0) || !(sigma_ > 0.0) || !(temperature_ > 0.0)
        || !(gamma_ >= 1.0) || pace_ < 1)
        throw std::invalid_argument("Metadynamics1D: invalid parameters");
}

void Metadynamics1D::build(const BuildContext& ctx) {
    if (ctx.runtime.mpi_size > 1)
        throw std::invalid_argument("Metadynamics1D: use a single rank");
    cv_->build(ctx.frame);
    if (!internal::BuiltinCV::visit(
            *cv_, [this]<class CV>(const auto&, std::type_identity<CV>) {
                compact_ = [](const CollectiveVariable& cv, const Frame& f,
                              bool force) {
                    return internal::BuiltinCV::evaluate<CV>(
                        cv, f, force, f.block(kAtom_x.block));
                };
            }))
        grad_.resize(3ULL * ctx.frame.capacity());
    centers_.clear();
    heights_.clear();
    step_ = 0;
    last_u_ = last_cv_ = 0;
}

void Metadynamics1D::reserve_history(BigInt steps) {
    // At most ceil(steps / pace) deposits regardless of the starting phase.
    const std::size_t extra = steps / pace_ + (steps % pace_ != 0);
    const auto needed = centers_.size() + extra;
    if (needed > centers_.capacity() || needed > heights_.capacity()) {
        const auto capacity = std::max(needed, 2 * centers_.size());
        centers_.reserve(capacity);
        heights_.reserve(capacity);
    }
}

void Metadynamics1D::invalidate_inputs(InputChange, const BuildContext& ctx) {
    if (!compact_)
        grad_.resize(3ULL * ctx.frame.capacity());
}

void Metadynamics1D::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const bool force = ctx.forces_requested;
    internal::Tuple tuple{};
    if (compact_) {
        tuple = compact_(*cv_, f, force);
        last_cv_ = tuple.geometry.value;
    } else {
        if (force && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error(
                "Metadynamics1D: rebuild after Frame capacity growth");
        last_cv_ = cv_->evaluate(f, force ? grad_.data() : nullptr);
    }

    const double inv_s2 = 1.0 / (sigma_ * sigma_);
    last_u_ = 0;
    double scale = 0;
    for (std::size_t k = 0; k < centers_.size(); ++k) {
        const double d = last_cv_ - centers_[k];
        const double g = heights_[k] * std::exp(-0.5 * d * d * inv_s2);
        last_u_ += g;
        if (force)
            scale += d * g;
    }

    const bool production = !ctx.runtime.exec.initializing_forces
                            && !ctx.runtime.exec.trial_evaluation;
    if (production && step_ > 0 && step_ % pace_ == 0) {
        double h = h0_;
        if (gamma_ > 1.0) {
            const double kT =
                ctx.runtime.units.boltzmann_constant() * temperature_;
            h *= std::exp(-last_u_ / ((gamma_ - 1.0) * kT));
        }
        centers_.push_back(last_cv_);
        heights_.push_back(h);
        last_u_ += h; // A hill at its own center has zero slope.
    }
    if (production)
        ++step_;
    f.meta.get(kEnergy) += last_u_;
    if (!force || scale == 0)
        return;
    scale *= inv_s2;
    auto fx = f.span(kAtom_fx), fy = f.span(kAtom_fy), fz = f.span(kAtom_fz);
    const int n = compact_ ? tuple.count : f.nlocal();
    for (int i = 0; i < n; ++i) {
        const auto* g =
            compact_ ? tuple.geometry.gradient[i] : grad_.data() + 3 * i;
        const int row = compact_ ? tuple.rows[i] : i;
        fx[row] += scale * g[0];
        fy[row] += scale * g[1];
        fz[row] += scale * g[2];
    }
}

} // namespace bias
} // namespace cpu
} // namespace ATV
