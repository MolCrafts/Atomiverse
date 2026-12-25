/// @file core/lj_pme.h
/// @brief Dispersion split from LAMMPS src/KSPACE/pair_lj_long_coul_long.cpp
/// (compute) and pppm_disp.cpp (init_coeffs, setup, compute_gf_6, compute),
/// c7ae612a9497437412cb787b78769570f48653dd.
/// LAMMPS: Copyright (2003) Sandia Corporation. GPL-2.0-only.
#pragma once
#include "atomiverse/core/lj_type_table.h"
#include "atomiverse/core/pppm_ik.h"
#include "atomiverse/core/respa.h"

#include <array>
#include <span>

namespace ATV::longrange {
/// @brief Mixing for diagonal LJ rows. Explicit cross rows take precedence.
enum class LJMix { geometric, arithmetic };
/// @brief Contribution to energy, forces and virial. Reciprocal includes self and zero modes.
enum class LJPart { full, real, reciprocal };

namespace internal {
inline md::RespaTerm lj_respa_term(LJPart part) {
    return part == LJPart::reciprocal ? md::RespaTerm::kspace
                                      : md::RespaTerm::pair;
}

inline std::vector<int> lj_type_counts(const LJTypeTable& table,
                                       std::span<const int> types) {
    if (types.empty())
        throw std::invalid_argument("PairLJPME: empty Frame");
    std::vector<int> counts(table.n_types());
    for (int t : types) {
        if (t < 0 || t >= table.n_types() || !table(t, t).cut_lj)
            throw std::invalid_argument(
                "PairLJPME: supply a diagonal LJ row for each Frame type");
        ++counts[t];
    }
    return counts;
}

// Validate both backends against the same split and resolve the real and
// reciprocal coefficients together. Return whether any cross row was supplied.
inline bool resolve_lj_table(LJTypeTable& table,
                             const std::vector<LJTypeCoeff>& rows,
                             double cutoff, double alpha,
                             std::array<int, 3> mesh, int order, LJMix mix,
                             std::array<double, 3> special) {
    bool cross = false;
    if (!(alpha > 0) || !std::isfinite(alpha) || order < 3 || order > 7)
        throw std::invalid_argument(
            "PairLJPME: require finite alpha > 0 and order 3..7");
    int size = 1;
    for (int n : mesh) {
        if (n < order || n > std::numeric_limits<int>::max() / size)
            throw std::invalid_argument(
                "PairLJPME: mesh must cover the stencil and fit int indexing");
        size *= n;
    }
    for (double w : special)
        if (!(w >= 0 && w <= 1))
            throw std::invalid_argument(
                "PairLJPME: special weights must be in [0,1]");
    for (const auto& r : rows) {
        if (r.cutoff && *r.cutoff != cutoff)
            throw std::invalid_argument("PairLJPME: use a common cutoff");
        cross |= r.type_i != r.type_j;
    }
    table.build(0, false);
    if (mix == longrange::LJMix::geometric) {
        for (int i = 0; i < table.n_types(); ++i)
            for (int j = 0; j < i; ++j) {
                const auto& a = table(i, i);
                const auto& b = table(j, j);
                if (a.cut_lj && b.cut_lj)
                    table.set_coeff({i, j, std::sqrt(a.epsilon * b.epsilon),
                                     std::sqrt(a.sigma * b.sigma)});
            }
        for (const auto& r : rows)
            if (r.type_i != r.type_j)
                table.set_coeff(r);
        table.build(0, false);
    }
    return cross;
}

struct LJScreened {
    double fpair, energy;
};

template <class Coeff>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline LJScreened lj_screened(double r2, double alpha, double scale,
                                  const Coeff& c) {
    const double inv = 1 / r2, r6 = inv * inv * inv, x = alpha * alpha * r2;
    const double e = ::exp(-x);
    // Subtract the unscaled bare attraction already present in the mesh.
    const double d2 = e * (1 + x * (1 + .5 * x)) - (1 - scale);
    const double d3 = d2 + e * x * x * x / 6;
    const double rep = scale * c.lj3 * r6 * r6, att = c.lj4 * r6;
    return {(12 * rep - 6 * att * d3) * inv, rep - att * d2};
}

inline double lj_binomial_weight(const LJPairCoeff& diagonal, int a) {
    constexpr int choose[] = {1, 6, 15, 20, 15, 6, 1};
    return std::sqrt(diagonal.epsilon * choose[a]) * std::pow(diagonal.sigma, a)
           / 4;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double lj_zero_prefactor(double alpha) {
    return -units::pi * ::sqrt(units::pi) * alpha * alpha * alpha / 6;
}
inline double lj_self(double alpha, double sum) {
    const double a3 = alpha * alpha * alpha;
    return a3 * a3 * sum / 12;
}

// Complementary channels couple a to n-1-a. Otherwise each occupied type
// supplies a density, contracted with the full (possibly indefinite) B.
struct LJChannels {
    std::vector<double> weights, coupling;
    int channels = 0;
    double self = 0, zero = 0;
    void resolve(const LJTypeTable& table, const std::vector<int>& counts,
                 LJMix mix, bool cross, double alpha) {
        const int nt = table.n_types();
        std::vector<int> types;
        for (int t = 0; t < nt; ++t)
            if (counts[t])
                types.push_back(t);
        coupling.clear();
        const bool geometric = !cross && mix == longrange::LJMix::geometric;
        const bool binomial = !cross && !geometric && types.size() >= 7;
        const int n = geometric  ? 1
                      : binomial ? 7
                                 : static_cast<int>(types.size());
        channels = n;
        weights.resize(std::size_t(nt) * n);

        double S = 0, T = 0;
        for (int t : types) {
            const auto& diag = table(t, t);
            S += counts[t] * diag.lj4;
            for (int u : types)
                T += counts[t] * table(t, u).lj4 * counts[u];
            for (int a = 0; a < n; ++a)
                weights[std::size_t(t) * n + a] =
                    geometric  ? std::sqrt(diag.lj4)
                    : binomial ? lj_binomial_weight(diag, a)
                               : double(t == types[a]);
        }
        if (!geometric && !binomial) {
            coupling.resize(std::size_t(n) * n);
            for (int a = 0; a < n; ++a)
                for (int b = 0; b < n; ++b)
                    coupling[std::size_t(a) * n + b] =
                        table(types[a], types[b]).lj4;
        }
        self = lj_self(alpha, S);
        zero = lj_zero_prefactor(alpha) * T;
    }
};

// Orthogonal cells make G invariant under each axis reflection. At Nyquist
// the conjugate keeps that axis: odd derivatives and mixed products with
// exactly one such axis cancel. Both Nyquist indices survive in a shear.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline PppmHalfMode lj_half_mode(const int m[3], const int mesh[3],
                                     const double lengths[3], double alpha,
                                     int order, const double* gf) {
    double k[3], s[3], sq = 0, window = 1;
    bool ny[3];
    for (int d = 0; d < 3; ++d) {
        const int h = pppm_signed_mode(m[d], mesh[d]);
        const double u = units::pi * h / mesh[d];
        k[d] = 2 * units::pi * h / lengths[d];
        sq += k[d] * k[d];
        ny[d] = 2 * h == -mesh[d];
        s[d] = ::sin(u);
        s[d] *= s[d];
        window *= pppm_powsinxx(u, 2 * order);
    }
    PppmHalfMode mode;
    if (sq == 0)
        return mode;
    const double b = ::sqrt(sq) / (2 * alpha), e = ::exp(-b * b);
    const double nom = 2 * b * b * (b * ::sqrt(units::pi) * ::erfc(b) - e);
    const double H = nom + e;
    const double D = pppm_gf_denom_scalar(gf, order, s[0], s[1], s[2]);
    mode.green = 2 * lj_zero_prefactor(alpha) * H * window / D;
    const double v = 3 / sq * (H == 0 ? 1 : nom / H);
    for (int d = 0; d < 3; ++d) {
        mode.ik[d] = ny[d] ? 0 : k[d] * mode.green;
        mode.virial[d] = mode.green * (1 + v * k[d] * k[d]);
    }
    int c = 3;
    for (int i = 0; i < 2; ++i)
        for (int j = i + 1; j < 3; ++j)
            mode.virial[c++] =
                ny[i] == ny[j] ? mode.green * v * k[i] * k[j] : 0;
    return mode;
}
} // namespace internal
} // namespace ATV::longrange
