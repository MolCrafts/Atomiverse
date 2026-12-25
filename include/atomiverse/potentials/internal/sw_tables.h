#pragma once

#include <cmath>

namespace ATV::potentials::internal {

// Metal units. Both parameterizations have p=4, q=0 and tol=0.
// LAMMPS stable_22Jul2025 potentials/Si.sw (Stillinger & Weber, PRB 31,
// 5262, 1985) and potentials/GaN.sw (Bere & Serra, Phil Mag 86, 2159,
// 2006). Keep the published exact tetrahedral cosine for the Si API.
struct SWParameters {
    double eps, sigma, a, lambda, gamma, cos_theta0, A, B;
    static constexpr int p = 4, q = 0;
};

struct SWPair {
    double sigma, cutoff, cutoff_sq, gamma_sigma, amplitude, b;
    constexpr SWPair(SWParameters row)
        : sigma(row.sigma), cutoff(row.a * sigma), cutoff_sq(cutoff * cutoff),
          gamma_sigma(row.gamma * sigma), amplitude(row.A * row.eps), b(row.B) {
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        double two_body(double r, double* derivative) const {
        if (r >= cutoff) {
            if (derivative)
                *derivative = 0;
            return 0;
        }
        const double inv = 1 / r, u = sigma * inv, u2 = u * u;
        const double repulsion = b * u2 * u2, bracket = repulsion - 1;
        const double h = 1 / (r - cutoff);
        const double scale = amplitude * std::exp(sigma * h);
        if (derivative)
            *derivative =
                scale * (-4 * repulsion * inv - bracket * sigma * h * h);
        return scale * bracket;
    }
};

struct SWAngle {
    double lambda_eps, cosine;
};

// The two equal-neighbor rows use the corresponding pair epsilon.
// Swapping legs leaves the angle invariant. Unlike legs have their own
// tabulated strength (rounded in GaN.sw), independent of center species.
struct SWTable {
    SWPair pair[2][2];
    SWAngle angle[2][2][2];
    double cutoff;

    consteval SWTable(SWParameters aa, SWParameters ab, SWParameters bb,
                      double mixed_eps)
        : pair{{aa, ab}, {ab, bb}}, angle{}, cutoff(pair[0][0].cutoff) {
        // Reversing two unlike legs must give the same angular energy.
        if (aa.lambda != ab.lambda || bb.lambda != ab.lambda
            || aa.cos_theta0 != ab.cos_theta0 || bb.cos_theta0 != ab.cos_theta0
            || !(mixed_eps > 0))
            throw "inconsistent SW mixed angles";
        const SWParameters rows[2][2] = {{aa, ab}, {ab, bb}};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                if (!(pair[i][j].cutoff > 0 && rows[i][j].eps > 0))
                    throw "missing SW leg";
                if (pair[i][j].cutoff > cutoff)
                    cutoff = pair[i][j].cutoff;
                for (int k = 0; k < 2; ++k)
                    angle[i][j][k] = {
                        rows[i][j].lambda
                            * (j == k ? rows[i][j].eps : mixed_eps),
                        rows[i][j].cos_theta0};
            }
    }
};

inline constexpr SWParameters si{2.1683, 2.0951,   1.8,         21,
                                 1.2,    -1.0 / 3, 7.049556277, 0.6022245584};
inline constexpr SWTable sw_si{si, si, si, si.eps};
inline constexpr SWTable sw_gan{
    {1.2, 2.1, 1.6, 32.5, 1.2, -.333333333333, 7.917, .72},
    {2.17, 1.695, 1.8, 32.5, 1.2, -.333333333333, 7.917, .72},
    {1.2, 1.3, 1.8, 32.5, 1.2, -.333333333333, 7.917, .72},
    1.6136914};
} // namespace ATV::potentials::internal
