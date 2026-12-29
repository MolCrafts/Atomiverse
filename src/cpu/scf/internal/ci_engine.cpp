/// @file cpu/scf/internal/ci_engine.cpp
/// @brief Implementation of the shared determinant-basis CI engine
///        (see internal/ci_engine.h): bitstring enumeration, canonical (fci)
///        Slater–Condon matrix elements with Jordan–Wigner phases, the dense
///        CI eigensolve, and the spin-summed active-space 1-/2-RDM build.
///
/// The Slater–Condon evaluators are the canonical `fci.cpp` implementations
/// (`h(p,q)` / `g(p,q,..)` ordering, excitation level by
/// `popcount(a_i & ~a_j)`); `CiSolution` / `dense_ci_solve` / `make_rdm12` are
/// the `casscf.cpp` superset. On real-symmetric MO integrals the two forks are
/// numerically equal.

#include "atomiverse/cpu/scf/internal/ci_engine.h"

#include "atomiverse/cpu/linalg/internal/lapack.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{

long long choose(int n, int k)
{
    if (k < 0 || k > n)
        return 0;
    k = std::min(k, n - k);
    long long r = 1;
    for (int i = 0; i < k; ++i)
    {
        r = r * (n - i) / (i + 1);
    }
    return r;
}

std::vector<std::uint64_t> enumerate_strings(int n_mo, int n_elec)
{
    std::vector<std::uint64_t> out;
    const std::uint64_t limit = static_cast<std::uint64_t>(1) << n_mo;
    for (std::uint64_t s = 0; s < limit; ++s)
    {
        if (__builtin_popcountll(s) == n_elec)
            out.push_back(s);
    }
    return out;
}

xt::svector<int, 64> occ_list(std::uint64_t s)
{
    xt::svector<int, 64> v;
    while (s)
    {
        v.push_back(__builtin_ctzll(s));
        s &= s - 1;
    }
    return v;
}

int jw_single_sign(std::uint64_t s, int p, int q)
{
    const int lo = std::min(p, q);
    const int hi = std::max(p, q);
    // Bits with index in the open interval (lo, hi).
    const std::uint64_t mask =
        ((static_cast<std::uint64_t>(1) << hi) - 1) & ~((static_cast<std::uint64_t>(1) << (lo + 1)) - 1);
    return (__builtin_popcountll(s & mask) & 1) ? -1 : 1;
}

double diagonal_element(std::uint64_t a, std::uint64_t b, const xt::xtensor<double, 2>& h,
                        const xt::xtensor<double, 4>& g, double v_nuc)
{
    const auto occ_a = occ_list(a);
    const auto occ_b = occ_list(b);

    double e = v_nuc;
    for (int i : occ_a)
        e += h(i, i);
    for (int i : occ_b)
        e += h(i, i);

    // Same-spin alpha pairs: Coulomb minus exchange.
    for (std::size_t x = 0; x < occ_a.size(); ++x)
    {
        for (std::size_t y = x + 1; y < occ_a.size(); ++y)
        {
            const int i = occ_a[x];
            const int j = occ_a[y];
            e += g(i, i, j, j) - g(i, j, j, i);
        }
    }
    // Same-spin beta pairs: Coulomb minus exchange.
    for (std::size_t x = 0; x < occ_b.size(); ++x)
    {
        for (std::size_t y = x + 1; y < occ_b.size(); ++y)
        {
            const int i = occ_b[x];
            const int j = occ_b[y];
            e += g(i, i, j, j) - g(i, j, j, i);
        }
    }
    // Opposite-spin pairs (alpha,beta): Coulomb only (no exchange).
    for (int i : occ_a)
    {
        for (int j : occ_b)
            e += g(i, i, j, j);
    }

    return e;
}

double single_element(std::uint64_t same_i, std::uint64_t same_j, std::uint64_t other, const xt::xtensor<double, 2>& h,
                      const xt::xtensor<double, 4>& g)
{
    const int p = __builtin_ctzll(same_i & ~same_j); // occupied in I, not J
    const int q = __builtin_ctzll(same_j & ~same_i); // occupied in J, not I
    const int sign = jw_single_sign(same_i, p, q);

    double v = h(p, q);
    // Same-spin spectators (shared occupation in this channel): Coulomb - exchange.
    for (int j : occ_list(same_i & same_j))
        v += g(p, q, j, j) - g(p, j, j, q);
    // Opposite-spin spectators: Coulomb only.
    for (int j : occ_list(other))
        v += g(p, q, j, j);

    return sign * v;
}

double same_spin_double_element(std::uint64_t s_from, std::uint64_t hole_mask, std::uint64_t part_mask,
                                const xt::xtensor<double, 4>& g)
{
    const auto holes = occ_list(hole_mask); // [p, q], p < q
    const auto parts = occ_list(part_mask); // [r, t], r < t
    const int p = holes[0];
    const int q = holes[1];
    const int r = parts[0];
    const int t = parts[1];

    const int sign1 = jw_single_sign(s_from, p, r);
    const std::uint64_t s_mid = (s_from & ~(static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << r);
    const int sign2 = jw_single_sign(s_mid, q, t);
    const int sign = sign1 * sign2;

    return sign * (g(p, r, q, t) - g(p, t, q, r));
}

double opposite_spin_double_element(std::uint64_t a_i, std::uint64_t a_j, std::uint64_t b_i, std::uint64_t b_j,
                                    const xt::xtensor<double, 4>& g)
{
    const int pa = __builtin_ctzll(a_i & ~a_j); // alpha hole
    const int ra = __builtin_ctzll(a_j & ~a_i); // alpha particle
    const int qb = __builtin_ctzll(b_i & ~b_j); // beta hole
    const int sb = __builtin_ctzll(b_j & ~b_i); // beta particle

    const int sign = jw_single_sign(a_i, pa, ra) * jw_single_sign(b_i, qb, sb);
    return sign * g(pa, ra, qb, sb);
}

double ci_element(std::uint64_t a_i, std::uint64_t b_i, std::uint64_t a_j, std::uint64_t b_j,
                  const xt::xtensor<double, 2>& h, const xt::xtensor<double, 4>& g, double v_nuc)
{
    const int da = __builtin_popcountll(a_i & ~a_j); // alpha excitation level
    const int db = __builtin_popcountll(b_i & ~b_j); // beta excitation level
    const int level = da + db;

    if (level == 0)
        return diagonal_element(a_i, b_i, h, g, v_nuc); // Case A
    if (level == 1)
    { // Case B
        if (da == 1)
            return single_element(a_i, a_j, b_i, h, g);
        return single_element(b_i, b_j, a_i, h, g);
    }
    if (level == 2)
    { // Case C
        if (da == 2)
            return same_spin_double_element(a_i, a_i & ~a_j, a_j & ~a_i, g);
        if (db == 2)
            return same_spin_double_element(b_i, b_i & ~b_j, b_j & ~b_i, g);
        return opposite_spin_double_element(a_i, a_j, b_i, b_j, g);
    }
    return 0.0; // Case D (differ by >= 3 spin-orbitals)
}

long long ci_dimension(int n_mo, int n_alpha, int n_beta)
{
    if (n_mo <= 0 || n_alpha < 0 || n_alpha > n_mo || n_beta < 0 || n_beta > n_mo)
        throw std::invalid_argument("CI: invalid orbital or spin population count");
    if (n_mo > 14)
    {
        throw std::invalid_argument("dense_ci_solve: ncas=" + std::to_string(n_mo) +
                                    " exceeds the TINY cap (ncas <= 14)");
    }
    const long long n_det = choose(n_mo, n_alpha) * choose(n_mo, n_beta);
    if (n_det > 2000)
    {
        throw std::invalid_argument("dense_ci_solve: N_det=" + std::to_string(n_det) +
                                    " exceeds the TINY cap (N_det <= 2000)");
    }
    return n_det;
}

namespace
{
void fill_ci_matrix(xt::xtensor<double, 2>& matrix, const std::vector<std::uint64_t>& alphas,
                    const std::vector<std::uint64_t>& betas, const xt::xtensor<double, 2>& h,
                    const xt::xtensor<double, 4>& g, double v_shift)
{
    const auto nb = betas.size();
    const auto nd = alphas.size() * nb;
    for (std::size_t i = 0; i < nd; ++i)
    {
        for (std::size_t j = i; j < nd; ++j)
        {
            const double value =
                ci_element(alphas[i / nb], betas[i % nb], alphas[j / nb], betas[j % nb], h, g, v_shift);
            matrix(i, j) = matrix(j, i) = value;
        }
    }
}

} // namespace

xt::xtensor<double, 2> ci_matrix(const std::vector<std::uint64_t>& alphas, const std::vector<std::uint64_t>& betas,
                                 const xt::xtensor<double, 2>& h, const xt::xtensor<double, 4>& g, double v_shift)
{
    const auto nd = alphas.size() * betas.size();
    auto matrix = xt::xtensor<double, 2>::from_shape({nd, nd});
    fill_ci_matrix(matrix, alphas, betas, h, g, v_shift);
    return matrix;
}

void internal::DenseCiWorkspace::prepare(int n_mo, int n_alpha, int n_beta)
{
    const auto expected = ci_dimension(n_mo, n_alpha, n_beta);
    auto& sol = ground;
    sol.alphas = enumerate_strings(n_mo, n_alpha);
    sol.betas = n_alpha == n_beta ? sol.alphas : enumerate_strings(n_mo, n_beta);
    const std::size_t n_a = sol.alphas.size();
    const std::size_t n_b = sol.betas.size();
    const std::size_t nd = n_a * n_b;
    if (nd != static_cast<std::size_t>(expected))
        throw std::logic_error("CI: incomplete determinant sector");
    sol.c.resize({nd});
    matrix.resize({nd, nd});
    eigenvalues.resize(nd);
    // DSYEVR needs a copy of H, the selected vectors, 26N doubles,
    // 10N integers and 2N support indices. This also covers DSYEVD.
    work.resize(2 * nd * nd + 26 * nd);
    iwork.resize(12 * nd);
}

void internal::DenseCiWorkspace::assemble(const xt::xtensor<double, 2>& h, const xt::xtensor<double, 4>& g,
                                          double shift)
{
    fill_ci_matrix(matrix, ground.alphas, ground.betas, h, g, shift);
}

bool internal::DenseCiWorkspace::tied(std::size_t first, std::size_t other) const
{
    const double gap = 64 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(eigenvalues[first]));
    return eigenvalues[other] - eigenvalues[first] <= gap;
}

void internal::DenseCiWorkspace::diagonalize(std::size_t roots)
{
    const int n = static_cast<int>(ground.c.size());
    if (roots == 0 || roots > ground.c.size())
        throw std::invalid_argument("CI: requested root count outside the determinant space");
    if (n == 1)
    {
        ground.energy = matrix(0, 0);
        ground.c(0) = 1;
        return;
    }
    int info = 0;
    bool full = roots + 1 >= ground.c.size();
    if (!full)
    {
        // The dense reduction remains cubic. Back-transform only R+1 vectors
        // in O(N²(R+1)), including a guard root for state following.
        const int first = 1;
        const int last = static_cast<int>(roots) + 1;
        const double zero = 0;
        int found = 0;
        auto* vectors = std::copy_n(matrix.data(), matrix.size(), work.data());
        const auto vector_size = ground.c.size() * (roots + 1);
        auto* scratch = vectors + vector_size;
        const int lw = static_cast<int>(work.size() - matrix.size() - vector_size);
        const int liw = 10 * n;
        dsyevr_("V", "I", "L", &n, work.data(), &n, &zero, &zero, &first, &last, &zero, &found, eigenvalues.data(),
                vectors, &n, iwork.data() + liw, scratch, &lw, iwork.data(), &liw, &info);
        if (info != 0 || found != last)
            throw std::runtime_error("CI: incomplete dsyevr eigensolve, info=" + std::to_string(info));
        // Preserve the initial basis for unequal weights on tied states and
        // the complete subspace for alignment at a degenerate boundary.
        for (std::size_t i = 0; i < roots && !full; ++i)
            full = tied(i, i + 1);
        if (!full)
            std::copy_n(vectors, vector_size, matrix.data());
    }
    if (full)
    {
        const int lw = static_cast<int>(work.size());
        const int liw = static_cast<int>(iwork.size());
        dsyevd_("V", "L", &n, matrix.data(), &n, eigenvalues.data(), work.data(), &lw, iwork.data(), &liw, &info);
        if (info != 0)
            throw std::runtime_error("CI: dsyevd failed, info=" + std::to_string(info));
    }
    ground.energy = eigenvalues.front();
    std::copy_n(matrix.data(), n, ground.c.data());
}

CiSolution dense_ci_solve(const xt::xtensor<double, 2>& h, const xt::xtensor<double, 4>& g, double v_shift, int n_alpha,
                          int n_beta, CiDiagnostics* diagnostics)
{
    const int n_mo = static_cast<int>(h.shape(0));
    internal::DenseCiWorkspace workspace;
    workspace.prepare(n_mo, n_alpha, n_beta);
    workspace.assemble(h, g, v_shift);
    // DSYEVD destroys H. Retain it only for the single-shot FCI residual.
    xt::xtensor<double, 2> hci;
    if (diagnostics)
        hci = workspace.matrix;
    workspace.diagonalize(workspace.ground.c.size());
    auto& sol = workspace.ground;
    if (diagnostics)
    {
        const auto nd = sol.c.size();
        const auto n_b = sol.betas.size();
        const auto hc = xt::linalg::dot(hci, sol.c);
        double norm2 = 0;
        double residual2 = 0;
        double alpha = 0;
        double beta = 0;
        for (std::size_t i = 0; i < nd; ++i)
        {
            const int a = __builtin_popcountll(sol.alphas[i / n_b]);
            const int b = __builtin_popcountll(sol.betas[i % n_b]);
            if (a != n_alpha || b != n_beta)
                throw std::logic_error("CI: invalid determinant population");
            const double weight = sol.c(i) * sol.c(i);
            const double r = hc(i) - sol.energy * sol.c(i);
            norm2 += weight;
            residual2 += r * r;
            alpha += weight * a;
            beta += weight * b;
        }
        if (!(std::abs(norm2 - 1) <= 1e-10))
            throw std::runtime_error("CI: ground state is not normalized");
        *diagnostics = {std::sqrt(residual2 / norm2), alpha / norm2, beta / norm2};
    }
    return std::move(workspace.ground);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the occupied and empty orbitals of each determinant pair
void make_rdm12(const CiSolution& sol, int ncas, xt::xtensor<double, 2>& rdm1, xt::xtensor<double, 4>& rdm2)
{
    const auto na = static_cast<std::size_t>(ncas);
    rdm1.resize({na, na});
    rdm2.resize({na, na, na, na});
    rdm1.fill(0.0);
    rdm2.fill(0.0);
    const std::size_t n_a = sol.alphas.size();
    const std::size_t n_b = sol.betas.size();

    // Dense CI caps the orbital count at 14 and the determinant count
    // at 2000. Index each spin string once for all single and double
    // excitations, initializing only the masks reachable in this space.
    std::int16_t alpha_index[1 << 14];
    std::int16_t beta_index[1 << 14];
    std::fill_n(alpha_index, 1 << ncas, -1);
    std::fill_n(beta_index, 1 << ncas, -1);
    for (std::size_t i = 0; i < n_a; ++i)
        alpha_index[sol.alphas[i]] = static_cast<std::int16_t>(i);
    for (std::size_t i = 0; i < n_b; ++i)
        beta_index[sol.betas[i]] = static_cast<std::int16_t>(i);

    for (std::size_t ia = 0; ia < n_a; ++ia)
    {
        for (std::size_t ib = 0; ib < n_b; ++ib)
        {
            const std::size_t idx_i = ia * n_b + ib;
            const double ci = sol.c(idx_i);
            if (std::abs(ci) < 1e-16)
                continue;
            const std::uint64_t Aa = sol.alphas[ia];
            const std::uint64_t Bb = sol.betas[ib];
            const auto oa = occ_list(Aa);
            const auto ob = occ_list(Bb);

            // Diagonal 1-RDM contributions.
            for (int p : oa)
                rdm1(p, p) += ci * ci;
            for (int p : ob)
                rdm1(p, p) += ci * ci;

            // α singles p→q: contributes to γ_qp (a†_q a_p).
            for (int p : oa)
            {
                for (int q = 0; q < ncas; ++q)
                {
                    if (Aa & (static_cast<std::uint64_t>(1) << q))
                        continue;
                    const std::uint64_t Aj =
                        (Aa ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                    const int ja = alpha_index[Aj];
                    if (ja < 0)
                        continue;
                    const int sgn = jw_single_sign(Aa, p, q);
                    const double cj = sol.c(static_cast<std::size_t>(ja) * n_b + ib);
                    const double val = sgn * ci * cj;
                    rdm1(q, p) += val;
                }
            }
            // β singles.
            for (int p : ob)
            {
                for (int q = 0; q < ncas; ++q)
                {
                    if (Bb & (static_cast<std::uint64_t>(1) << q))
                        continue;
                    const std::uint64_t Bj =
                        (Bb ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                    const int jb = beta_index[Bj];
                    if (jb < 0)
                        continue;
                    const int sgn = jw_single_sign(Bb, p, q);
                    const double cj = sol.c(ia * n_b + static_cast<std::size_t>(jb));
                    const double val = sgn * ci * cj;
                    rdm1(q, p) += val;
                }
            }

            // 2-RDM: loop determinant pairs with ≤2 differences per spin.
            // Direct accumulation Γ_pqrs = Σ_στ ⟨a†_pσ a†_rτ a_sτ a_qσ⟩.
            // Diagonal (I=I) same-spin and opposite-spin pairs.
            for (std::size_t x = 0; x < oa.size(); ++x)
            {
                for (std::size_t y = 0; y < oa.size(); ++y)
                {
                    if (x == y)
                        continue;
                    const int p = oa[x];
                    const int r = oa[y];
                    // ⟨a†_pα a†_rα a_rα a_pα⟩ = 1 on |I⟩ → Γ_pprr contrib...
                    // For identical det: Γ_pqrs with q=p, s=r: a†_p a†_r a_r a_p = 1
                    rdm2(p, p, r, r) += ci * ci;
                    // exchange-like: a†_p a†_r a_p a_r = −1 for same spin
                    rdm2(p, r, r, p) -= ci * ci;
                }
            }
            for (std::size_t x = 0; x < ob.size(); ++x)
            {
                for (std::size_t y = 0; y < ob.size(); ++y)
                {
                    if (x == y)
                        continue;
                    const int p = ob[x];
                    const int r = ob[y];
                    rdm2(p, p, r, r) += ci * ci;
                    rdm2(p, r, r, p) -= ci * ci;
                }
            }
            for (int p : oa)
            {
                for (int r : ob)
                {
                    // opposite spin: a†_pα a†_rβ a_rβ a_pα = 1
                    rdm2(p, p, r, r) += ci * ci;
                    // a†_pα a†_rβ a_pβ a_rα = 0 (different spins on last two if p≠r
                    // — only when p and r indices allow; for spatial Γ, the
                    // mixed-spin exchange term is zero when operators don't match)
                    // a†_rβ a†_pα a_pα a_rβ = 1 → also adds to Γ_rrpp
                    rdm2(r, r, p, p) += ci * ci;
                }
            }
        }
    }

    // Same-spin pairs are antisymmetric in both creation and annihilation
    // indices. For a single excitation the spectator has s == r.
    const auto add_same_spin = [&](int q, int p, int s, int r, double w) {
        rdm2(q, p, s, r) += w;
        rdm2(q, r, s, p) -= w;
        rdm2(s, p, q, r) -= w;
        rdm2(s, r, q, p) += w;
    };

    // Off-diagonal 2-RDM: for each I, apply two-electron operators to reach J.
    // Compact route: for every pair of dets differing by 0–2 spin-orbitals per
    // channel, add the corresponding Γ contributions. Already handled I=I above
    // for diagonal. For I≠J use ci*cj * matrix elements of a†a†aa.
    for (std::size_t ia = 0; ia < n_a; ++ia)
    {
        for (std::size_t ib = 0; ib < n_b; ++ib)
        {
            const std::size_t idx_i = ia * n_b + ib;
            const double ci = sol.c(idx_i);
            if (std::abs(ci) < 1e-16)
                continue;
            const std::uint64_t Aa = sol.alphas[ia];
            const std::uint64_t Bb = sol.betas[ib];

            const auto oa = occ_list(Aa);
            const auto ob = occ_list(Bb);

            // αα double: p,r occupied → q,s virtual (p < r, q < s for unique).
            {
                xt::svector<int, 64> va;
                for (int q = 0; q < ncas; ++q)
                {
                    if (!(Aa & (static_cast<std::uint64_t>(1) << q)))
                        va.push_back(q);
                }
                for (std::size_t ip = 0; ip < oa.size(); ++ip)
                {
                    for (std::size_t ir = ip + 1; ir < oa.size(); ++ir)
                    {
                        const int p = oa[ip];
                        const int r = oa[ir];
                        for (std::size_t iq = 0; iq < va.size(); ++iq)
                        {
                            for (std::size_t is = iq + 1; is < va.size(); ++is)
                            {
                                const int q = va[iq];
                                const int s = va[is];
                                // phase p→q then r→s
                                const int s1 = jw_single_sign(Aa, p, q);
                                const std::uint64_t mid =
                                    (Aa ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                                // Skip if s is already occupied or r is not.
                                if (mid & (static_cast<std::uint64_t>(1) << s))
                                    continue;
                                if (!(mid & (static_cast<std::uint64_t>(1) << r)))
                                    continue;
                                const int s2 = jw_single_sign(mid, r, s);
                                const std::uint64_t Aj =
                                    (mid ^ (static_cast<std::uint64_t>(1) << r)) | (static_cast<std::uint64_t>(1) << s);
                                const int ja = alpha_index[Aj];
                                if (ja < 0)
                                    continue;
                                const double cj = sol.c(static_cast<std::size_t>(ja) * n_b + ib);
                                const double w = static_cast<double>(s1 * s2) * ci * cj;
                                // a†_q a†_s a_r a_p |I⟩ ~ |J⟩  (order: annihilate
                                // p,r create q,s). Operator a†_qα a†_sα a_rα a_pα
                                // contributes to Γ_q p s r.
                                add_same_spin(q, p, s, r, w);
                            }
                        }
                    }
                }
            }
            // ββ double (same structure).
            {
                xt::svector<int, 64> vb;
                for (int q = 0; q < ncas; ++q)
                {
                    if (!(Bb & (static_cast<std::uint64_t>(1) << q)))
                        vb.push_back(q);
                }
                for (std::size_t ip = 0; ip < ob.size(); ++ip)
                {
                    for (std::size_t ir = ip + 1; ir < ob.size(); ++ir)
                    {
                        const int p = ob[ip];
                        const int r = ob[ir];
                        for (std::size_t iq = 0; iq < vb.size(); ++iq)
                        {
                            for (std::size_t is = iq + 1; is < vb.size(); ++is)
                            {
                                const int q = vb[iq];
                                const int s = vb[is];
                                const int s1 = jw_single_sign(Bb, p, q);
                                const std::uint64_t mid =
                                    (Bb ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                                if (mid & (static_cast<std::uint64_t>(1) << s))
                                    continue;
                                if (!(mid & (static_cast<std::uint64_t>(1) << r)))
                                    continue;
                                const int s2 = jw_single_sign(mid, r, s);
                                const std::uint64_t Bj =
                                    (mid ^ (static_cast<std::uint64_t>(1) << r)) | (static_cast<std::uint64_t>(1) << s);
                                const int jb = beta_index[Bj];
                                if (jb < 0)
                                    continue;
                                const double cj = sol.c(ia * n_b + static_cast<std::size_t>(jb));
                                const double w = static_cast<double>(s1 * s2) * ci * cj;
                                add_same_spin(q, p, s, r, w);
                            }
                        }
                    }
                }
            }
            // αβ double: p→q (α) and r→s (β).
            {
                for (int p : oa)
                {
                    for (int q = 0; q < ncas; ++q)
                    {
                        if (Aa & (static_cast<std::uint64_t>(1) << q))
                            continue;
                        const int sa = jw_single_sign(Aa, p, q);
                        const std::uint64_t Aj =
                            (Aa ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                        const int ja = alpha_index[Aj];
                        if (ja < 0)
                            continue;
                        for (int r : ob)
                        {
                            for (int s = 0; s < ncas; ++s)
                            {
                                if (Bb & (static_cast<std::uint64_t>(1) << s))
                                    continue;
                                const int sb = jw_single_sign(Bb, r, s);
                                const std::uint64_t Bj =
                                    (Bb ^ (static_cast<std::uint64_t>(1) << r)) | (static_cast<std::uint64_t>(1) << s);
                                const int jb = beta_index[Bj];
                                if (jb < 0)
                                    continue;
                                const double cj =
                                    sol.c(static_cast<std::size_t>(ja) * n_b + static_cast<std::size_t>(jb));
                                const double w = static_cast<double>(sa * sb) * ci * cj;
                                // a†_qα a†_sβ a_rβ a_pα → Γ_q p s r
                                rdm2(q, p, s, r) += w;
                                // a†_sβ a†_qα a_pα a_rβ → Γ_s r q p
                                rdm2(s, r, q, p) += w;
                            }
                        }
                    }
                }
            }

            // A single excitation couples to each spectator in both
            // electron orders. Only same-spin spectators contribute exchange.
            const auto add_single = [&](int p, int q, double w, const auto& same, const auto& opposite) {
                for (int r : same)
                {
                    if (r == p)
                        continue;
                    add_same_spin(q, p, r, r, w);
                }
                for (int r : opposite)
                {
                    rdm2(q, p, r, r) += w;
                    rdm2(r, r, q, p) += w;
                }
            };
            for (int p : oa)
            {
                for (int q = 0; q < ncas; ++q)
                {
                    if (Aa & (static_cast<std::uint64_t>(1) << q))
                        continue;
                    const int sgn = jw_single_sign(Aa, p, q);
                    const std::uint64_t Aj =
                        (Aa ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                    const int ja = alpha_index[Aj];
                    if (ja < 0)
                        continue;
                    const double cj = sol.c(static_cast<std::size_t>(ja) * n_b + ib);
                    add_single(p, q, sgn * ci * cj, oa, ob);
                }
            }
            for (int p : ob)
            {
                for (int q = 0; q < ncas; ++q)
                {
                    if (Bb & (static_cast<std::uint64_t>(1) << q))
                        continue;
                    const int sgn = jw_single_sign(Bb, p, q);
                    const std::uint64_t Bj =
                        (Bb ^ (static_cast<std::uint64_t>(1) << p)) | (static_cast<std::uint64_t>(1) << q);
                    const int jb = beta_index[Bj];
                    if (jb < 0)
                        continue;
                    const double cj = sol.c(ia * n_b + static_cast<std::size_t>(jb));
                    add_single(p, q, sgn * ci * cj, ob, oa);
                }
            }
        }
    }

    // Hermitize 1-RDM (real wavefunction).
    for (int p = 0; p < ncas; ++p)
    {
        for (int q = p + 1; q < ncas; ++q)
        {
            const double avg = 0.5 * (rdm1(p, q) + rdm1(q, p));
            rdm1(p, q) = avg;
            rdm1(q, p) = avg;
        }
    }
}

} // namespace ATV::cpu::scf
