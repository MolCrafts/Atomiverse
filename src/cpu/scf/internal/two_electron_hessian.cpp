/// @file cpu/scf/internal/two_electron_hessian.cpp
/// @brief Direct contraction of second ERI derivatives for the nuclear Hessian.

#include "atomiverse/core/gto.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

#include "derivative_basis.h"
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::scf
{

// ── Two-electron second-derivative direct contraction ────────────────

namespace
{

constexpr int kSuper = 12; // four centers, three axes each

// McMurchie-Davidson coefficients and their center derivatives depend only
// on a primitive pair. Keep the pair exponential in the quartet prefactor,
// but include its derivatives via the Gaussian raising/lowering identity.
class HermitePair
{
  public:
    struct Term
    {
        double value, a, b, aa, ab, bb;
    };

    HermitePair(const native::ShellBlock& a, const native::ShellBlock& b)
        : na_(a.l + 1), nb_(b.l + 1), width_(a.l + b.l + 3),
          rows_(static_cast<std::size_t>(a.n_prim) * b.n_prim * 3 * na_ * nb_ * width_)
    {
        for (int i = 0; i < a.n_prim; ++i)
        {
            for (int j = 0; j < b.n_prim; ++j)
            {
                const double gamma = a.alpha[i] + b.alpha[j];
                for (int d = 0; d < 3; ++d)
                {
                    const double center = (a.alpha[i] * a.center[d] + b.alpha[j] * b.center[d]) / gamma;
                    tabulate(center - a.center[d], center - b.center[d], gamma, 2 * a.alpha[i],
                             rows_.data() + offset(i * b.n_prim + j, d, 0, 0));
                }
            }
        }
    }

    const Term* operator()(int primitive, int axis, int i, int j) const
    {
        return rows_.data() + offset(primitive, axis, i, j);
    }

  private:
    void tabulate(double pa, double pb, double gamma, double twice_alpha, Term* base) const
    {
        // Raise A by at most two. One extra t slot supplies the recurrence's zero boundary.
        double e[kMaxLOrbital + 3][kMaxLOrbital + 1][2 * kMaxLOrbital + 4] = {};
        e[0][0][0] = 1.;
        for (int i = 0; i < na_ + 2; ++i)
        {
            for (int j = 0; j < nb_; ++j)
            {
                if (i == 0 && j == 0)
                    continue;
                const auto* prev = j ? e[i][j - 1] : e[i - 1][j];
                for (int t = 0; t <= i + j; ++t)
                    e[i][j][t] = (t ? 0.5 / gamma * prev[t - 1] : 0.) + (j ? pb : pa) * prev[t] + (t + 1) * prev[t + 1];
            }
        }
        for (int i = 0; i < na_; ++i)
        {
            for (int j = 0; j < nb_; ++j)
            {
                auto* row = base + (i * nb_ + j) * static_cast<std::ptrdiff_t>(width_);
                for (int t = 0; t <= i + j + 2; ++t)
                {
                    auto& x = row[t];
                    x.value = e[i][j][t];
                    x.a = twice_alpha * e[i + 1][j][t] - (i ? i * e[i - 1][j][t] : 0.);
                    x.aa = twice_alpha * (twice_alpha * e[i + 2][j][t] - (2 * i + 1) * x.value) +
                           (i > 1 ? i * (i - 1) * e[i - 2][j][t] : 0.);
                    // Translating both centers differentiates the Hermite Gaussian,
                    // so (dA + dB) shifts its coefficient by one order.
                    x.b = (t ? row[t - 1].value : 0.) - x.a;
                    x.ab = (t ? row[t - 1].a : 0.) - x.aa;
                    x.bb = (t ? row[t - 1].b : 0.) - x.ab;
                }
            }
        }
    }

    [[nodiscard]] std::size_t offset(int primitive, int axis, int i, int j) const
    {
        return (((static_cast<std::size_t>(primitive) * 3 + axis) * na_ + i) * nb_ + j) * width_;
    }
    int na_, nb_, width_;
    std::vector<Term> rows_;
};

// Along each axis R depends on the sum of the bra and ket orders. Convolve
// F[n] = sum_{t+u=n} (-1)^u Eab[t] Ecd[u] before touching the Coulomb table.
// The ten channels are the value, A/B/C gradients and upper triangle of
// the same-axis Hessian. Only the last six can reach order L_axis + 2.
struct AxisTerm
{
    double value;
    double first[3];
    double second[6];
};

void convolve_axis(AxisTerm* out, const HermitePair::Term* bra, int left, const HermitePair::Term* ket, int right)
{
    const int last = left + right + 2;
    std::fill_n(out, last + 1, AxisTerm{});
    for (int u = 0; u <= right + 2; ++u)
    {
        const double sign = (u & 1) ? -1. : 1.;
        const double k = sign * ket[u].value;
        const double c = sign * ket[u].a;
        const double cc = sign * ket[u].aa;
        for (int t = 0; t <= std::min(left + 2, last - u); ++t)
        {
            const auto& b = bra[t];
            auto& f = out[t + u];
            f.value += b.value * k;
            f.first[0] += b.a * k;
            f.first[1] += b.b * k;
            f.first[2] += b.value * c;
            f.second[0] += b.aa * k;
            f.second[1] += b.ab * k;
            f.second[2] += b.a * c;
            f.second[3] += b.bb * k;
            f.second[4] += b.b * c;
            f.second[5] += b.value * cc;
        }
    }
}

// Cycle (x,y,z), (y,z,x), (z,x,y). Each pass contracts the undifferentiated
// last axis once for six same-axis and nine mixed-axis entries. The work
// in R is O((Lx+3)(Ly+3)(Lz+3)) per Cartesian tuple, with no six-index sum.
class QuartetCurvature
{
  public:
    void add(const std::array<const AxisTerm*, 3>& f, const int* orders, const double* coulomb, int dim, double weight)
    {
        const std::ptrdiff_t stride[3] = {static_cast<std::ptrdiff_t>(dim) * dim, dim, 1};
        for (int x = 0; x < 3; ++x)
        {
            const int y = (x + 1) % 3;
            const int z = (x + 2) % 3;
            for (int t = 0; t <= orders[x] + 2; ++t)
            {
                double plain = 0.;
                double first[3] = {};
                // At the last t only the same-axis term survives. Never read
                // a Coulomb coefficient beyond the total order L + 2.
                const int last = orders[y] + (t < orders[x] + 2 ? 1 : 0);
                for (int u = 0; u <= last; ++u)
                {
                    const auto* r = coulomb + t * stride[x] + u * stride[y];
                    double reduced = 0.;
                    for (int v = 0; v <= orders[z]; ++v)
                        reduced += f[z][v].value * r[v * stride[z]];
                    plain += f[y][u].value * reduced;
                    for (int j = 0; j < 3; ++j)
                        first[j] += f[y][u].first[j] * reduced;
                }
                for (int k = 0; k < 6; ++k)
                    same_[x][k] += weight * plain * f[x][t].second[k];
                for (int i = 0; i < 3; ++i)
                {
                    for (int j = 0; j < 3; ++j)
                        mixed_[x][i][j] += weight * f[x][t].first[i] * first[j];
                }
            }
        }
    }

    void write_upper(double* matrix) const
    {
        for (int x = 0; x < 3; ++x)
        {
            int k = 0;
            for (int i = 0; i < 3; ++i)
            {
                const int row = 3 * i + x;
                for (int j = i; j < 3; ++j)
                    matrix[row * kSuper + 3 * j + x] = same_[x][k++];
                for (int j = 0; j < 3; ++j)
                {
                    const int col = 3 * j + (x + 1) % 3;
                    matrix[std::min(row, col) * kSuper + std::max(row, col)] = mixed_[x][i][j];
                }
            }
        }
    }

  private:
    double same_[3][6] = {};
    double mixed_[3][3][3] = {};
};

/// @brief Density-weighted second derivatives of one shell quartet.
/// Weight each AO tuple once and contract into the 45 independent A/B/C
/// entries before completing D by translation. Linearity reduces storage
/// from 144 doubles per tuple to one weight per tuple and one 12 × 12 block.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the primitives, Cartesian components and Hermite indices of one quartet
void quartet_second_derivatives(const native::ShellBlock& A, const native::ShellBlock& B, const native::ShellBlock& C,
                                const native::ShellBlock& D, const HermitePair& bra, const HermitePair& ket,
                                const std::vector<double>& weights, double* M, std::vector<double>& R_scratch,
                                std::vector<AxisTerm>& axis_scratch)
{
    QuartetCurvature curvature;
    const int na = A.n_cart;
    const int nb = B.n_cart;
    const int nc = C.n_cart;
    const int nd = D.n_cart;
    int compsA[kMaxNCart][3] = {};
    int compsB[kMaxNCart][3] = {};
    int compsC[kMaxNCart][3] = {};
    int compsD[kMaxNCart][3] = {};
    fill_cart_comps(A.l, compsA);
    fill_cart_comps(B.l, compsB);
    fill_cart_comps(C.l, compsC);
    fill_cart_comps(D.l, compsD);

    const int Ltot = A.l + B.l + C.l + D.l;
    const int Lmax2 = Ltot + 2; // deepest Boys order / R index sum
    const int Ldim = Ltot + 3;  // per-axis + m dimension of the R table
    const std::size_t Rsz = static_cast<std::size_t>(Ldim) * Ldim * Ldim * Ldim;
    R_scratch.resize(Rsz);
    // F only depends on the four powers along its own axis. Per primitive
    // quartet, convolve at most 3 ∏(l+1) rows instead of 3 ∏ n_cart(l).
    // Each row needs at most Ltot + 3 terms including the two raises.
    const std::size_t rows = std::size_t{3} * (A.l + 1) * (B.l + 1) * (C.l + 1) * (D.l + 1);
    if (axis_scratch.size() < rows * Ldim)
        axis_scratch.resize(rows * Ldim);
    std::vector<const AxisTerm*> cache(rows);
    const auto Rat = [&](int m, int t, int u, int v) -> double& {
        return R_scratch[((static_cast<std::size_t>(m) * Ldim + t) * Ldim + u) * Ldim + v];
    };

    for (int p = 0; p < A.n_prim; ++p)
    {
        for (int q = 0; q < B.n_prim; ++q)
        {
            for (int r = 0; r < C.n_prim; ++r)
            {
                for (int s = 0; s < D.n_prim; ++s)
                {
                    const double aa = A.alpha[p];
                    const double ab = B.alpha[q];
                    const double ac = C.alpha[r];
                    const double ad = D.alpha[s];
                    const double coeff = A.coeff[p] * B.coeff[q] * C.coeff[r] * D.coeff[s];
                    const double g1 = aa + ab;
                    const double g2 = ac + ad;
                    const double delta = g1 + g2;
                    const double rho = g1 * g2 / delta;
                    double P[3];
                    double Q[3];
                    double PQ[3];
                    double R2_AB = 0.0;
                    double R2_CD = 0.0;
                    double PQ2 = 0.0;
                    for (int d = 0; d < 3; ++d)
                    {
                        P[d] = (aa * A.center[d] + ab * B.center[d]) / g1;
                        Q[d] = (ac * C.center[d] + ad * D.center[d]) / g2;
                        PQ[d] = P[d] - Q[d];
                        const double dAB = A.center[d] - B.center[d];
                        const double dCD = C.center[d] - D.center[d];
                        R2_AB += dAB * dAB;
                        R2_CD += dCD * dCD;
                        PQ2 += PQ[d] * PQ[d];
                    }
                    const double K_AB = std::exp(-aa * ab / g1 * R2_AB);
                    const double K_CD = std::exp(-ac * ad / g2 * R2_CD);
                    const double T = rho * PQ2;
                    const double pref =
                        2.0 * std::pow(units::pi, 2.5) / (g1 * g2 * std::sqrt(delta)) * K_AB * K_CD * coeff;

                    // Shared R-table to order Ltot + 2.

                    {
                        double neg2rho = -2.0 * rho;
                        double pw = 1.0;
                        for (int m = 0; m <= Lmax2; ++m)
                        {
                            Rat(m, 0, 0, 0) = pw * native::boys_fn(m, T);
                            pw *= neg2rho;
                        }
                        for (int m = Lmax2 - 1; m >= 0; --m)
                        {
                            const int max_tuv = Lmax2 - m;
                            for (int t = 1; t <= max_tuv; ++t)
                            {
                                double v0 = PQ[0] * Rat(m + 1, t - 1, 0, 0);
                                if (t >= 2)
                                    v0 += (t - 1) * Rat(m + 1, t - 2, 0, 0);
                                Rat(m, t, 0, 0) = v0;
                            }
                            for (int t = 0; t <= max_tuv; ++t)
                            {
                                for (int u = 1; t + u <= max_tuv; ++u)
                                {
                                    double v0 = PQ[1] * Rat(m + 1, t, u - 1, 0);
                                    if (u >= 2)
                                        v0 += (u - 1) * Rat(m + 1, t, u - 2, 0);
                                    Rat(m, t, u, 0) = v0;
                                }
                            }
                            for (int t = 0; t <= max_tuv; ++t)
                            {
                                for (int u = 0; t + u <= max_tuv; ++u)
                                {
                                    for (int v = 1; t + u + v <= max_tuv; ++v)
                                    {
                                        double v0 = PQ[2] * Rat(m + 1, t, u, v - 1);
                                        if (v >= 2)
                                            v0 += (v - 1) * Rat(m + 1, t, u, v - 2);
                                        Rat(m, t, u, v) = v0;
                                    }
                                }
                            }
                        }
                    }

                    std::ranges::fill(cache, nullptr);
                    for (int ia = 0; ia < na; ++ia)
                    {
                        for (int ib = 0; ib < nb; ++ib)
                        {
                            for (int ic = 0; ic < nc; ++ic)
                            {
                                for (int id = 0; id < nd; ++id)
                                {
                                    const int combo = ((ia * nb + ib) * nc + ic) * nd + id;
                                    const double weight = weights[combo] * pref;
                                    if (weight == 0.)
                                        continue;

                                    std::array<const AxisTerm*, 3> f;
                                    int orders[3];
                                    for (int d = 0; d < 3; ++d)
                                    {
                                        const int a = compsA[ia][d];
                                        const int b = compsB[ib][d];
                                        const int c = compsC[ic][d];
                                        const int e = compsD[id][d];
                                        orders[d] = a + b + c + e;
                                        const int bra_index = a * (B.l + 1) + b;
                                        const int row = 3 * ((bra_index * (C.l + 1) + c) * (D.l + 1) + e) + d;
                                        if (!cache[row])
                                        {
                                            auto* terms = axis_scratch.data() + static_cast<std::ptrdiff_t>(row) * Ldim;
                                            convolve_axis(terms, bra(p * B.n_prim + q, d, a, b), a + b,
                                                          ket(r * D.n_prim + s, d, c, e), c + e);
                                            cache[row] = terms;
                                        }
                                        f[d] = cache[row];
                                    }
                                    curvature.add(f, orders, R_scratch.data(), Ldim, weight);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    curvature.write_upper(M);
    // Translational-invariance completion: center-D rows and columns.
    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < i; ++j)
            M[i * kSuper + j] = M[j * kSuper + i];
    }
    {
        for (int i = 0; i < 3; ++i)
        {
            for (int sv = 0; sv < 9; ++sv)
            {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + sv];
                M[(9 + i) * kSuper + sv] = -acc;
                M[sv * kSuper + (9 + i)] = -acc;
            }
        }
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                double acc = 0.0;
                for (int cX = 0; cX < 3; ++cX)
                    acc += M[(cX * 3 + i) * kSuper + (9 + j)];
                M[(9 + i) * kSuper + (9 + j)] = -acc;
            }
        }
    }
}

/// Adds Σ pair_factor(mult, i, j, k, l) ∂²(ij|kl) over the unique shell quartets.
/// @param density_bound Largest density element, for the Schwarz screen.
template <class PairFactor>
void accumulate_quartets(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals, double density_bound,
                         const PairFactor& pair_factor)
{
    const auto t_total = LogClock::now();
    const int natm = static_cast<int>(integrals.atoms.size());
    const ShellBlockPairList bpl{integrals, /*thr=*/1e-12};
    const int n_bpairs = static_cast<int>(bpl.pairs.size());
    const auto atom_of_block = [&](int block) { return integrals.shell_atom[bpl.blocks[block].ao_start]; };
    const double schwarz_tol = 1e-14;
    std::vector<HermitePair> hermite;
    hermite.reserve(bpl.pairs.size());
    for (const auto& pair : bpl.pairs)
        hermite.emplace_back(bpl.blocks[pair.si], bpl.blocks[pair.sj]);
    std::vector<xt::xtensor<double, 2>> hess_local(omp_get_max_threads(), xt::zeros<double>({3 * natm, 3 * natm}));

    // Scatter once per contracted shell quartet.
    const auto scatter = [](xt::xtensor<double, 2>& H, const std::array<int, 4>& atoms, const double* M) {
        for (int su = 0; su < kSuper; ++su)
        {
            const int row = 3 * atoms[su / 3] + su % 3;
            for (int sv = 0; sv < kSuper; ++sv)
                H(row, 3 * atoms[sv / 3] + sv % 3) += M[su * kSuper + sv];
        }
    };

#pragma omp parallel for schedule(dynamic)
    for (int left = 0; left < n_bpairs; ++left)
    {
        auto& Hl = hess_local[omp_get_thread_num()];
        std::vector<double> weights;
        std::vector<double> R_scratch;
        std::vector<AxisTerm> axis_scratch;
        const auto& bra = bpl.pairs[left];
        const auto& BA = bpl.blocks[bra.si];
        const auto& BB = bpl.blocks[bra.sj];
        for (int right = 0; right <= left; ++right)
        {
            const auto& ket = bpl.pairs[right];
            if (bra.schwarz * ket.schwarz * density_bound < schwarz_tol)
                continue;
            const auto& BC = bpl.blocks[ket.si];
            const auto& BD = bpl.blocks[ket.sj];
            const int mult = (bra.si == bra.sj ? 1 : 2) * (ket.si == ket.sj ? 1 : 2) * (left == right ? 1 : 2);
            const std::array atoms{atom_of_block(bra.si), atom_of_block(bra.sj), atom_of_block(ket.si),
                                   atom_of_block(ket.sj)};
            if (atoms[0] == atoms[1] && atoms[0] == atoms[2] && atoms[0] == atoms[3])
                continue;
            weights.clear();
            for (int i = BA.ao_start; i < BA.ao_start + BA.n_cart; ++i)
            {
                for (int j = BB.ao_start; j < BB.ao_start + BB.n_cart; ++j)
                {
                    for (int k = BC.ao_start; k < BC.ao_start + BC.n_cart; ++k)
                    {
                        for (int l = BD.ao_start; l < BD.ao_start + BD.n_cart; ++l)
                            weights.push_back(pair_factor(mult, i, j, k, l));
                    }
                }
            }
            if (std::ranges::all_of(weights, [](double w) { return w == 0.; }))
                continue;
            double block[kSuper * kSuper] = {};
            quartet_second_derivatives(BA, BB, BC, BD, hermite[left], hermite[right], weights, block, R_scratch,
                                       axis_scratch);
            scatter(Hl, atoms, block);
        }
    }

    for (const auto& Hl : hess_local)
        hess += Hl;

    ATV_DEBUG("[hessian] two_e second-derivative done blocks={} block_pairs={} ms={:.1f}", bpl.blocks.size(), n_bpairs,
              elapsed_ms(t_total));
}

double largest_element(const xt::xtensor<double, 2>& P, double bound)
{
    for (const double x : P)
        bound = std::max(bound, std::abs(x));
    return bound;
}

} // namespace

void accumulate_two_electron_hessian(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals,
                                     const xt::xtensor<double, 2>& P_total, double alpha_hf)
{
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
    {
        throw std::invalid_argument("accumulate_two_electron_hessian: alpha_hf = " + std::to_string(alpha_hf) +
                                    " outside [0, 1]");
    }
    xt::xtensor<double, 2> storage;
    const auto& total = internal::cartesian_density(integrals, P_total, storage);
    accumulate_quartets(hess, integrals, largest_element(total, 1.0), [&](int mult, int i, int j, int k, int l) {
        const double factor_J = 0.5 * mult * total(i, j) * total(k, l);
        const double factor_K =
            alpha_hf == 0.0 ? 0.0
                            : -0.25 * mult * 0.5 * alpha_hf * (total(i, k) * total(j, l) + total(j, k) * total(i, l));
        return factor_J + factor_K;
    });
}

void accumulate_two_electron_hessian_uhf(xt::xtensor<double, 2>& hess, const internal::IntegralView& integrals,
                                         const xt::xtensor<double, 2>& Pa, const xt::xtensor<double, 2>& Pb)
{
    xt::xtensor<double, 2> ca;
    xt::xtensor<double, 2> cb;
    const auto& a_cart = internal::cartesian_density(integrals, Pa, ca);
    const auto& b_cart = internal::cartesian_density(integrals, Pb, cb);
    const xt::xtensor<double, 2> total = a_cart + b_cart;
    const double bound = largest_element(b_cart, largest_element(a_cart, largest_element(total, 1.0)));
    accumulate_quartets(hess, integrals, bound, [&](int mult, int i, int j, int k, int l) {
        // ½ Σ P P ĵ − ½ Σ_σ P^σ P^σ k̂ (factor-1 spins).
        const double factor_J = 0.5 * mult * total(i, j) * total(k, l);
        const double factor_K = -0.5 * mult * 0.5 *
                                (a_cart(i, k) * a_cart(j, l) + a_cart(j, k) * a_cart(i, l) +
                                 b_cart(i, k) * b_cart(j, l) + b_cart(j, k) * b_cart(i, l));
        return factor_J + factor_K;
    });
}

} // namespace ATV::cpu::scf
