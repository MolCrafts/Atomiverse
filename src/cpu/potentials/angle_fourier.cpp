/// @brief Fourier bending on two minimum-image legs.
/// Port of LAMMPS src/EXTRA-MOLECULE/angle_fourier.cpp and src/angle.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/internal/angle_loop.h"
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cpu {

AngleFourier::AngleFourier(const std::vector<double>& K,
                           const std::vector<double>& C0,
                           const std::vector<double>& C1,
                           const std::vector<double>& C2) {
    if (K.empty() || C0.size() != K.size() || C1.size() != K.size()
        || C2.size() != K.size())
        throw std::invalid_argument(
            "AngleFourier: supply four nonempty tables of equal length");
    coeffs_.reserve(K.size());
    for (std::size_t t = 0; t < K.size(); ++t) {
        if (!std::isfinite(K[t]) || !std::isfinite(C0[t])
            || !std::isfinite(C1[t]) || !std::isfinite(C2[t]))
            throw std::invalid_argument(
                "AngleFourier: coefficients must be finite");
        coeffs_.push_back({K[t], C0[t], C1[t], C2[t]});
    }
}

void AngleFourier::build(const BuildContext& ctx) {
    cache_.flat.reserve(4ULL * ctx.frame.capacity()
                        * ctx.frame.meta.get(kAnglePerAtom));
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(device::max_team(), ctx.frame.capacity());
}

void AngleFourier::launch(const LaunchContext& ctx) {
    internal::angle_loop(
        ctx, cache_, drops_, coeffs_.size(), "AngleFourier",
        [&]<bool Gradient>(int type, double cosine) {
            const auto& p = coeffs_[type];
            const double e =
                p.scale
                * (p.c0 + p.c1 * cosine + p.c2 * (2 * cosine * cosine - 1));
            // Differentiate in cos(theta), including at collinearity.
            return std::pair{e, Gradient ? p.scale * (p.c1 + 4 * p.c2 * cosine)
                                         : 0.};
        });
}

void AngleFourier::destroy(const DestroyContext& /*ctx*/) {
    drops_.report("AngleFourier");
    drops_.reset();
    cache_.clear();
}

} // namespace cpu
} // namespace ATV
