/// @file cuda/potentials/internal/coulomb_pair.cuh
/// @brief Standalone Coulomb terms. Shell weights belong to the evaluator,
/// so other consumers of the same tiles still see every neighbor.
#pragma once

#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "cluster_tile.cuh"
#include "shell_weights.cuh"
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::internal {

struct CoulombWeights {
    force_t shell[3] = {1, 1, 1};

    bool ordinary() const {
        return shell[0] == 1 && shell[1] == 1 && shell[2] == 1;
    }

    void set(double a, double b, double c) {
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
            throw std::invalid_argument("Coulomb shell weights must be finite");
        *this = {{force_t(a), force_t(b), force_t(c)}};
    }
};

template <bool Screened>
struct CoulombPair {
    tile::Coulomb base;
    ShellWeights weights;
    CoulombPair() = default;
    CoulombPair(const Frame& frame, potentials::CoulKernel kernel,
                CoulombWeights w)
        : base{kernel, frame.atoms.charge},
          weights(frame, w.shell[0], w.shell[1], w.shell[2]) {}
    struct Param {
        force_t q;
        int row;
    };
    __device__ Param param(int row) const { return {base.charge[row], row}; }
    __device__ static Param shfl(Param p, int lane) {
        return {warp::shuffle_converged(p.q, lane),
                warp::shuffle_converged(p.row, lane)};
    }
    __device__ tile::Contribution pair(force_t r2, Param a, Param b) const {
        const force_t s = weights.scale(a.row, b.row);
        if constexpr (Screened)
            return base.kernel.raw(r2, a.q, b.q, force_t(1) - s);
        if (s == 0)
            return {0, 0};
        const force_t inv = rsqrt(r2);
        const force_t u = s * force_t(base.kernel.qqr2e) * a.q * b.q * inv;
        return {u * inv * inv, u};
    }
    __device__ tile::RadialCurvature curvature(force_t r2, Param a,
                                               Param b) const {
        return base.curvature(r2, {a.q}, {b.q},
                              force_t(1) - weights.scale(a.row, b.row));
    }
};
} // namespace ATV::cuda::internal
