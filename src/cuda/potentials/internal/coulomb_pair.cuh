/// @file cuda/potentials/internal/coulomb_pair.cuh
/// @brief Standalone Coulomb terms. Shell weights belong to the evaluator,
/// so other consumers of the same tiles still see every neighbor.
#pragma once

#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "cluster_tile.cuh"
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
    CoulombWeights weights;
    const int* counts = nullptr;
    const std::int64_t *partners = nullptr, *tags = nullptr;
    int stride = 0;

    CoulombPair() = default;
    CoulombPair(const Frame& frame, potentials::CoulKernel kernel,
                CoulombWeights w)
        : base{kernel, frame.atoms.charge}, weights(w) {
        if (w.ordinary())
            return;
        const auto& a = frame.atoms;
        if (frame.n_bonds() && (!a.nspecial || !a.special || !a.maxspecial))
            throw std::invalid_argument(
                "Coulomb shell weights require Frame::build_special_list() "
                "after adding bonds");
        counts = a.nspecial;
        partners = a.special;
        tags = a.tag;
        stride = a.maxspecial;
    }

    struct Param {
        force_t q;
        int row;
    };
    __device__ Param param(int row) const { return {base.charge[row], row}; }
    __device__ static Param shfl(Param p, int lane) {
        return {warp::shuffle_converged(p.q, lane),
                warp::shuffle_converged(p.row, lane)};
    }
    __device__ force_t scale(int i, int j) const {
        if (!counts)
            return 1;
        const int* ends = counts + 3 * i;
        const auto* list = partners + std::size_t(i) * stride;
        for (int k = 0; k < ends[2]; ++k)
            if (list[k] == tags[j])
                return weights.shell[(k >= ends[0]) + (k >= ends[1])];
        return 1;
    }
    __device__ tile::Contribution pair(force_t r2, Param a, Param b) const {
        const force_t s = scale(a.row, b.row);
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
                              force_t(1) - scale(a.row, b.row));
    }
};
} // namespace ATV::cuda::internal
