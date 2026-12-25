/// @file src/cpu/bias/harmonic_bias.cpp
#include "atomiverse/cpu/bias/harmonic_bias.h"

#include <cmath>
#include <stdexcept>
#include <typeinfo>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "compact.h"

namespace ATV {
namespace cpu {
namespace bias {

HarmonicBias::HarmonicBias(std::unique_ptr<CollectiveVariable> cv, double k,
                           double center)
    : cv_(std::move(cv)), k_(k), center_(center) {
    if (!cv_)
        throw std::invalid_argument("HarmonicBias: null CV");
    if (!(k_ > 0.0))
        throw std::invalid_argument("HarmonicBias: k must be > 0");
}

template <class CV>
internal::Tuple HarmonicBias::evaluate_tuple(const CollectiveVariable& base,
                                             const Frame& frame,
                                             bool derivatives) {
    const auto& cv = static_cast<const CV&>(base);
    return internal::compact(frame, cv.tags_, cv.rows_, cv.revision_,
                             derivatives);
}

void HarmonicBias::build(const BuildContext& ctx) {
    cv_->build(ctx.frame);
    // Exact types only: subclasses may override evaluate().
    const auto& type = typeid(*cv_);
    if (type == typeid(DistanceCV))
        compact_ = evaluate_tuple<DistanceCV>;
    else if (type == typeid(AngleCV))
        compact_ = evaluate_tuple<AngleCV>;
    else if (type == typeid(DihedralCV))
        compact_ = evaluate_tuple<DihedralCV>;
    else
        grad_.resize(3ULL * ctx.frame.capacity());
}

void HarmonicBias::invalidate_inputs(InputChange, const BuildContext& ctx) {
    if (!compact_)
        grad_.resize(3ULL * ctx.frame.capacity());
}

void HarmonicBias::launch(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const bool force = ctx.forces_requested;
    const bool stress = compact_ && ctx.stress_requested;
    internal::Tuple tuple{};
    if (compact_) {
        tuple = compact_(*cv_, f, force || stress);
        last_cv_ = tuple.geometry.value;
    } else {
        if (force && grad_.size() < 3ULL * f.nlocal())
            throw std::runtime_error(
                "HarmonicBias: rebuild after Frame capacity growth");
        last_cv_ = cv_->evaluate(f, force ? grad_.data() : nullptr);
    }
    const double d = last_cv_ - center_;
    last_u_ = 0.5 * k_ * d * d;
    f.meta.get(kEnergy) += last_u_;
    const double scale = -k_ * d;
    if (stress) {
        md::Voigt6 virial;
        tuple.geometry.virial(tuple.count, scale, virial.v);
        virial.flush_to(f.meta.get(kStress));
    }
    if (!force)
        return;
    auto* fx = f.span(kAtom_fx).data();
    auto* fy = f.span(kAtom_fy).data();
    auto* fz = f.span(kAtom_fz).data();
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
