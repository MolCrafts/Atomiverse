/// @file core/lj_pme.h
/// @brief Dispersion split: real-space 1/r⁶ screening, reciprocal influence
///        function and coefficient mixing.
#pragma once
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/core/respa.h"

#include <array>
#include <span>

namespace ATV::longrange
{
/// @brief Mixing for diagonal LJ rows. Explicit cross rows take precedence.
enum class LJMix
{
    geometric,
    arithmetic
};
/// @brief Contribution to energy, forces and virial. Reciprocal includes self and zero modes.
enum class LJPart
{
    full,
    real,
    reciprocal
};

namespace internal
{
inline md::RespaTerm lj_respa_term(LJPart part)
{
    return part == LJPart::reciprocal ? md::RespaTerm::kspace : md::RespaTerm::pair;
}

inline std::vector<int> lj_type_counts(const LJTypeTable& table, std::span<const int> types)
{
    if (types.empty())
        throw std::invalid_argument("PairLJPME: empty Frame");
    std::vector<int> counts(table.n_types());
    for (int t : types)
    {
        if (t < 0 || t >= table.n_types() || (table(t, t).cut_lj == 0.0))
            throw std::invalid_argument("PairLJPME: supply a diagonal LJ row for each Frame type");
        ++counts[t];
    }
    return counts;
}

// Validate both backends against the same split and resolve the real and
// reciprocal coefficients together. Return whether any cross row was supplied.
inline bool resolve_lj_table(LJTypeTable& table, const std::vector<LJTypeCoeff>& rows, double cutoff, double alpha,
                             std::array<int, 3> mesh, int order, LJMix mix, std::array<double, 3> special)
{
    bool cross = false;
    if (!(alpha > 0) || !std::isfinite(alpha) || order < 3 || order > 7)
        throw std::invalid_argument("PairLJPME: require finite alpha > 0 and order 3..7");
    int size = 1;
    for (int n : mesh)
    {
        if (n < order || n > std::numeric_limits<int>::max() / size)
            throw std::invalid_argument("PairLJPME: mesh must cover the stencil and fit int indexing");
        size *= n;
    }
    for (double w : special)
    {
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument("PairLJPME: special weights must be in [0,1]");
    }
    for (const auto& r : rows)
    {
        if (r.cutoff && *r.cutoff != cutoff)
            throw std::invalid_argument("PairLJPME: use a common cutoff");
        cross |= r.type_i != r.type_j;
    }
    table.build(0, false);
    if (mix == longrange::LJMix::geometric)
    {
        for (int i = 0; i < table.n_types(); ++i)
        {
            for (int j = 0; j < i; ++j)
            {
                const auto& a = table(i, i);
                const auto& b = table(j, j);
                if ((a.cut_lj != 0.0) && (b.cut_lj != 0.0))
                    table.set_coeff({i, j, std::sqrt(a.epsilon * b.epsilon), std::sqrt(a.sigma * b.sigma)});
            }
        }
        for (const auto& r : rows)
        {
            if (r.type_i != r.type_j)
                table.set_coeff(r);
        }
        table.build(0, false);
    }
    return cross;
}

struct LJScreened
{
    double fpair, energy;
};

// Gaussian times the truncated exponential for r^-6 and the additional
// cubic term for its derivative. Both depend only on x = alpha^2 r^2.
template <class T>
struct LJDamping
{
    T quadratic, cubic;
};

template <class T>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline LJDamping<T> lj_damping(T x)
{
    using ::exp;
    const T e = exp(-x);
    return {e * (1 + x * (1 + .5 * x)), e * x * x * x / 6};
}

template <class Coeff>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline LJScreened lj_screened(double r2, LJDamping<double> damping, double scale, const Coeff& c)
{
    const double inv = 1 / r2;
    const double r6 = inv * inv * inv;
    // Subtract the unscaled bare attraction already present in the mesh.
    const double d2 = damping.quadratic - (1 - scale);
    const double d3 = d2 + damping.cubic;
    const double rep = scale * c.lj3 * r6 * r6;
    const double att = c.lj4 * r6;
    return {(12 * rep - 6 * att * d3) * inv, rep - att * d2};
}

template <class Coeff>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline LJScreened lj_screened(double r2, double alpha, double scale, const Coeff& c)
{
    return lj_screened(r2, lj_damping(alpha * alpha * r2), scale, c);
}

inline double lj_binomial_weight(const LJPairCoeff& diagonal, int a)
{
    constexpr int choose[] = {1, 6, 15, 20, 15, 6, 1};
    return std::sqrt(diagonal.epsilon * choose[a]) * std::pow(diagonal.sigma, a) / 4;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double lj_zero_prefactor(double alpha)
{
    return -units::pi * ::sqrt(units::pi) * alpha * alpha * alpha / 6;
}
inline double lj_self(double alpha, double sum)
{
    const double a3 = alpha * alpha * alpha;
    return a3 * a3 * sum / 12;
}

// Complementary channels couple a to n-1-a. Otherwise each occupied type
// supplies a density, contracted with the full (possibly indefinite) B.
struct LJChannels
{
    std::vector<double> weights, coupling;
    int channels = 0;
    double self = 0, zero = 0;
    void resolve(const LJTypeTable& table, const std::vector<int>& counts, LJMix mix, bool cross, double alpha)
    {
        const int nt = table.n_types();
        std::vector<int> types;
        for (int t = 0; t < nt; ++t)
        {
            if (counts[t])
                types.push_back(t);
        }
        coupling.clear();
        const bool geometric = !cross && mix == longrange::LJMix::geometric;
        const bool binomial = !cross && !geometric && types.size() >= 7;
        const int n = geometric ? 1 : binomial ? 7 : static_cast<int>(types.size());
        channels = n;
        weights.resize(static_cast<std::size_t>(nt) * n);

        double S = 0;
        double T = 0;
        for (int t : types)
        {
            const auto& diag = table(t, t);
            S += counts[t] * diag.lj4;
            for (int u : types)
                T += counts[t] * table(t, u).lj4 * counts[u];
            for (int a = 0; a < n; ++a)
            {
                weights[static_cast<std::size_t>(t) * n + a] = geometric  ? std::sqrt(diag.lj4)
                                                               : binomial ? lj_binomial_weight(diag, a)
                                                                          : static_cast<double>(t == types[a]);
            }
        }
        if (!geometric && !binomial)
        {
            coupling.resize(static_cast<std::size_t>(n) * n);
            for (int a = 0; a < n; ++a)
            {
                for (int b = 0; b < n; ++b)
                    coupling[static_cast<std::size_t>(a) * n + b] = table(types[a], types[b]).lj4;
            }
        }
        self = lj_self(alpha, S);
        zero = lj_zero_prefactor(alpha) * T;
    }
};

// Gaussian r^-6 split (Isele-Holder, Mitchell and Ismail, JCP 137, 174107).
// At fixed fractional positions only 1/V and k = 2π H^-T h vary with strain.
// For R(b) = exp(-b²) + n, b R'(b) = 3n. Form the tensor directly so a
// vanishing radial factor never enters a denominator.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PppmHalfMode lj_cartesian_mode(const double k[3], double alpha, double window, double denom)
{
    PppmHalfMode mode;
    const double sq = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
    if (sq == 0)
        return mode;
    const double b = ::sqrt(sq) / (2 * alpha);
    const double e = ::exp(-b * b);
    const double n = 2 * b * b * (b * ::sqrt(units::pi) * ::erfc(b) - e);
    const double prefactor = 2 * lj_zero_prefactor(alpha);
    mode.green = prefactor * (n + e) * window / denom;
    const double v = prefactor * window / denom * (3 * n / sq);
    for (int d = 0; d < 3; ++d)
    {
        mode.ik[d] = k[d] * mode.green;
        mode.virial[d] = mode.green + v * k[d] * k[d];
    }
    mode.virial[3] = v * k[0] * k[1];
    mode.virial[4] = v * k[0] * k[2];
    mode.virial[5] = v * k[1] * k[2];
    return mode;
}

// Geometry is the three lengths for a diagonal cell, otherwise row-major H^-1.
// The spline multiplier is even in each index and shared by modular partners.
template <bool Tilted = false>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PppmHalfMode lj_half_mode(const int m[3], const int mesh[3], const double* geometry, double alpha, int order,
                                     const double* gf)
{
    double k[3];
    double s[3];
    double window = 1;
    int h[3];
    bool ny[3];
    for (int d = 0; d < 3; ++d)
    {
        h[d] = pppm_signed_mode(m[d], mesh[d]);
        const double u = units::pi * h[d] / mesh[d];
        ny[d] = 2 * h[d] == -mesh[d];
        s[d] = ::sin(u);
        s[d] *= s[d];
        window *= pppm_powsinxx(u, 2 * order);
    }
    if constexpr (Tilted)
    {
        pppm_wavevector(h[0], h[1], h[2], geometry, k);
    }
    else
    {
        for (int d = 0; d < 3; ++d)
            k[d] = 2 * units::pi * h[d] / geometry[d];
    }
    const double denom = pppm_gf_denom_scalar(gf, order, s[0], s[1], s[2]);
    auto mode = lj_cartesian_mode(k, alpha, window, denom);
    if (!ny[0] && !ny[1] && !ny[2])
        return mode;

    // Project ik onto the Hermitian part on every plane. Only interior z
    // modes represent both partners in the energy and virial sums.
    if constexpr (Tilted)
    {
        double kp[3];
        pppm_wavevector(ny[0] ? h[0] : -h[0], ny[1] ? h[1] : -h[1], ny[2] ? h[2] : -h[2], geometry, kp);
        const auto partner = lj_cartesian_mode(kp, alpha, window, denom);
        for (int d = 0; d < 3; ++d)
            mode.ik[d] = .5 * (mode.ik[d] - partner.ik[d]);
        if (m[2] != 0 && !ny[2])
        {
            mode.green = .5 * (mode.green + partner.green);
            for (int d = 0; d < 6; ++d)
                mode.virial[d] = .5 * (mode.virial[d] + partner.virial[d]);
        }
    }
    else
    {
        // Axis reflection preserves G only for diagonal cells.
        for (int d = 0; d < 3; ++d)
        {
            if (ny[d])
                mode.ik[d] = 0;
        }
        if (ny[0] != ny[1])
            mode.virial[3] = 0;
        if (ny[0] != ny[2])
            mode.virial[4] = 0;
        if (ny[1] != ny[2])
            mode.virial[5] = 0;
    }
    return mode;
}
} // namespace internal
} // namespace ATV::longrange
