#pragma once
#include <limits>

namespace ATV::cpu::semiempirical::internal {
// Cartesian sign changes about the bounding-box center include mirrors,
// half turns and inversion. Each bit in the group denotes one operation.
// Unlike project_rhf_reflection, each site can be checked independently.
struct Gfn1Symmetry {
    static constexpr double noise = 64 * std::numeric_limits<double>::epsilon();
    double center[3];
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        unsigned matches(const double* x, const double* y) const {
        unsigned group = 1;
        for (int k = 0; k < 3; ++k) {
            const double twice = 2 * center[k];
            const bool reverse = x[k] + y[k] == twice && twice - x[k] == y[k]
                                 && twice - y[k] == x[k];
            group = (x[k] == y[k] ? group : 0u)
                    | (reverse ? group << (1 << k) : 0u);
        }
        return group;
    }
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        void project(unsigned group, const double* x, double* gradient) const {
        // Preserve resolved gradients of symmetry-broken electronic states.
        // Same FP64 roundoff scale as core/rhf_reflection.h, here in Eh/Bohr.

        const unsigned fixed = group & matches(x, x);
        for (int k = 0; k < 3; ++k) {
            unsigned reversed = k == 0 ? 0xaa : k == 1 ? 0xcc : 0xf0;
            if ((fixed & reversed) && gradient[k] >= -noise
                && gradient[k] <= noise)
                gradient[k] = 0;
        }
    }
};
} // namespace ATV::cpu::semiempirical::internal
