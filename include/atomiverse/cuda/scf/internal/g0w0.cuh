#pragma once
#include <cmath>
#include <stdexcept>
namespace ATV::cuda::scf::internal {

// roots() flags unstable poles and replaces them with zero. Avoid
// propagating a division by zero while the device completes the solve.
__host__ __device__ inline double transition_scale(double sqrt_gap,
                                                   double pole) {
    return pole > 0 ? sqrt_gap * sqrt(2. / pole) : 0.;
}

inline int screening_size(int n, int o) {
    if (o < 1 || o >= n)
        throw std::invalid_argument("G0W0 needs occupied and virtual orbitals");
    if (n > 1290)
        throw std::length_error("G0W0 exceeds dense GEMM dimensions");
    return o * (n - o);
}

__host__ __device__ inline double spectral_term(double weight, double energy,
                                                double eps, double pole,
                                                bool occupied) {
    const double d = energy + (occupied ? pole : -pole) - eps;
    return weight * d / (d * d + 1e-16);
}

// One state per MO. evaluation 0 and 1 are the two SciPy seeds.
struct Quasiparticle {
    double eps, energy, sigma, a, b, fa, fb;
    bool done, converged, unstable;

    __host__ __device__ void advance(int evaluation) {
        double f = energy - eps - sigma;
        sigma = 0;
        if (evaluation == 0) {
            a = eps;
            fa = f;
            energy = eps * (1 + 1e-4) + (eps >= 0 ? 1e-4 : -1e-4);
            return;
        }
        if (evaluation == 1) {
            b = energy;
            fb = f;
            if (fabs(fb) < fabs(fa)) {
                b = a;
                fb = fa;
                a = energy;
                fa = f;
            }
        } else {
            converged = fabs(energy - b) <= 1e-8 && fabs(f) < 1e-8;
            if (converged || evaluation == 101) {
                done = true;
                return;
            }
            a = b;
            fa = fb;
            b = energy;
            fb = f;
        }
        if (!std::isfinite(fa) || !std::isfinite(fb) || fa == fb) {
            if (evaluation == 1)
                energy = eps;
            done = true;
            return;
        }
        const bool use_b = fabs(fb) > fabs(fa);
        const double r = use_b ? fa / fb : fb / fa;
        energy = ((use_b ? a : b) - r * (use_b ? b : a)) / (1 - r);
    }
};
} // namespace ATV::cuda::scf::internal
