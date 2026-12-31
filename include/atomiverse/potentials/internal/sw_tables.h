#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::potentials::internal
{

// Metal units. Both parameterizations have p=4, q=0 and tol=0. Si (Stillinger &
// Weber, PRB 31, 5262, 1985) and GaN (Bere & Serra, Phil Mag 86, 2159, 2006).
// Use Si.sw's rounded cosine even near angular force cancellation.
struct SWParameters
{
    double eps, sigma, a, lambda, gamma, cos_theta0, A, B;
    static constexpr int p = 4, q = 0;
};

struct SWLeg
{
    double inv, g, radial;
};

struct SWPair
{
    double sigma, cutoff, cutoff_sq, gamma_sigma, amplitude, b;
    explicit constexpr SWPair(SWParameters row)
        : sigma(row.sigma), cutoff(row.a * sigma), cutoff_sq(cutoff * cutoff), gamma_sigma(row.gamma * sigma),
          amplitude(row.A * row.eps), b(row.B)
    {
    }

    // Called only inside the leg cutoff. radial = -g'(r)/(r g(r)).
    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        SWLeg leg(double r) const
    {
        const double h = 1 / (r - cutoff);
        return {1 / r, std::exp(gamma_sigma * h), gamma_sigma * h * h / r};
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        double two_body(double r, double* derivative) const
    {
        if (r >= cutoff)
        {
            if (derivative)
                *derivative = 0;
            return 0;
        }
        const double inv = 1 / r;
        const double u = sigma * inv;
        const double u2 = u * u;
        const double repulsion = b * u2 * u2;
        const double bracket = repulsion - 1;
        const double h = 1 / (r - cutoff);
        const double scale = amplitude * std::exp(sigma * h);
        if (derivative)
            *derivative = scale * (-4 * repulsion * inv - bracket * sigma * h * h);
        return scale * bracket;
    }
};

struct SWAngle
{
    double lambda_eps, cosine;

    struct Coefficients
    {
        double left, right, cross;
    };

    // For leg vectors x and y, F_j = left*x - cross*y and
    // F_k = right*y - cross*x. Omit coefficients for energy alone.
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        double three_body(double dot, SWLeg a, SWLeg b, Coefficients* force) const
    {
        const double inv = a.inv * b.inv;
        const double cs = dot * inv;
        const double delta = cs - cosine;
        const double prefactor = lambda_eps * a.g * b.g;
        const double energy = prefactor * delta * delta;
        if (force)
        {
            const double angular = 2 * prefactor * delta;
            *force = {energy * a.radial + cs * angular * a.inv * a.inv,
                      energy * b.radial + cs * angular * b.inv * b.inv, angular * inv};
        }
        return energy;
    }
};

// The two equal-neighbor rows use the corresponding pair epsilon.
// Swapping legs leaves the angle invariant. Unlike legs have their own
// tabulated strength (rounded in GaN.sw), independent of center species.
struct SWTable
{
    // NOLINTNEXTLINE(cppcoreguidelines-use-default-member-init,modernize-use-default-member-init): the value comes from the constructor arguments
    SWPair pair[2][2];
    SWAngle angle[2][2][2]{};
    double cutoff;

    consteval SWTable(SWParameters aa, SWParameters ab, SWParameters bb, double mixed_eps)
        : pair{{SWPair(aa), SWPair(ab)}, {SWPair(ab), SWPair(bb)}}, cutoff(pair[0][0].cutoff)
    {
        // Reversing two unlike legs must give the same angular energy.
        if (aa.lambda != ab.lambda || bb.lambda != ab.lambda || aa.cos_theta0 != ab.cos_theta0 ||
            bb.cos_theta0 != ab.cos_theta0 || !(mixed_eps > 0))
            throw std::invalid_argument("inconsistent SW mixed angles");
        const SWParameters rows[2][2] = {{aa, ab}, {ab, bb}};
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                if (!(pair[i][j].cutoff > 0 && rows[i][j].eps > 0))
                    throw std::invalid_argument("missing SW leg");
                cutoff = std::max(pair[i][j].cutoff, cutoff);
                for (int k = 0; k < 2; ++k)
                    angle[i][j][k] = {rows[i][j].lambda * (j == k ? rows[i][j].eps : mixed_eps), rows[i][j].cos_theta0};
            }
        }
    }
};

inline constexpr SWParameters si{2.1683, 2.0951, 1.8, 21, 1.2, -0.333333333333, 7.049556277, 0.6022245584};
inline constexpr SWTable sw_si{si, si, si, si.eps};
inline constexpr SWTable sw_gan{{1.2, 2.1, 1.6, 32.5, 1.2, -.333333333333, 7.917, .72},
                                {2.17, 1.695, 1.8, 32.5, 1.2, -.333333333333, 7.917, .72},
                                {1.2, 1.3, 1.8, 32.5, 1.2, -.333333333333, 7.917, .72},
                                1.6136914};
} // namespace ATV::potentials::internal
