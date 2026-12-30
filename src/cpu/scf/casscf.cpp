/// @file cpu/scf/casscf.cpp
/// @brief Restricted CASSCF: dense active-space CI + quasi-Newton orbital steps.
///
/// Spin-summed RDM convention (matches the Slater–Condon energy used by FCI /
/// CASCI in `fci.cpp`):
///   E = V_shift + Σ_pq h_pq γ_pq + ½ Σ_pqrs (pq|rs) Γ_pqrs
/// with γ_pq = Σ_σ ⟨a†_{pσ} a_{qσ}⟩ and
/// Γ_pqrs = Σ_{στ} ⟨a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}⟩.
/// Generalized Fock: F_pq = Σ_r h_pr γ_rq + Σ_rst (pr|st) Γ_rqst;
/// orbital gradient g_pq = 2 (F_pq − F_qp) for non-redundant pairs.
///
/// One macro step solves the active-space CI, forms the orbital gradient
/// (antisymmetric generalized Fock) and applies the stored rotation.
/// The generator uses inverse BFGS and local symmetric rank-one updates. The product iteration is `CASSCF` (`Driver<mc::Phase>`).

#include "atomiverse/cpu/scf/internal/casscf_cycle.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/casscf_pack.h"

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/stability.h"
#include "internal/exact_jk_contraction.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{

namespace
{

/// @brief Embed active RDMs into full MO space with closed-shell frozen core.
void embed_rdms(int ncore, int ncas, const xt::xtensor<double, 2>& act1, const xt::xtensor<double, 4>& act2,
                xt::xtensor<double, 2>& g1, xt::xtensor<double, 4>& g2)
{
    g1.fill(0);
    g2.fill(0);

    // Core: γ_ii = 2.
    for (int i = 0; i < ncore; ++i)
        g1(i, i) = 2.0;
    // Active block of 1-RDM.
    for (int u = 0; u < ncas; ++u)
    {
        for (int v = 0; v < ncas; ++v)
            g1(ncore + u, ncore + v) = act1(u, v);
    }

    // Core–core 2-RDM (closed shell):
    // Γ_iijj = 4, Γ_ijji = −2 for all core i,j (including i=j: Γ_iiii = 2).
    for (int i = 0; i < ncore; ++i)
    {
        for (int j = 0; j < ncore; ++j)
        {
            g2(i, i, j, j) += 4.0;
            g2(i, j, j, i) -= 2.0;
        }
    }
    // Core–active: Γ_iiuv = 2 γ_uv, Γ_iuv i = −γ_uv  (and symmetric slots).
    for (int i = 0; i < ncore; ++i)
    {
        for (int u = 0; u < ncas; ++u)
        {
            for (int v = 0; v < ncas; ++v)
            {
                const int U = ncore + u;
                const int V = ncore + v;
                const double d = act1(u, v);
                g2(i, i, U, V) += 2.0 * d;
                g2(U, V, i, i) += 2.0 * d;
                g2(i, V, U, i) -= d;
                g2(U, i, i, V) -= d;
            }
        }
    }
    // Active–active 2-RDM.
    for (int u = 0; u < ncas; ++u)
    {
        for (int v = 0; v < ncas; ++v)
        {
            for (int x = 0; x < ncas; ++x)
            {
                for (int y = 0; y < ncas; ++y)
                    g2(ncore + u, ncore + v, ncore + x, ncore + y) += act2(u, v, x, y);
            }
        }
    }
}

void generalized_fock(const xt::xtensor<double, 2>& h, const xt::xtensor<double, 4>& ijkp,
                      const xt::xtensor<double, 2>& rdm1, const xt::xtensor<double, 4>& rdm2, xt::xtensor<double, 2>& F)
{
    const int n = static_cast<int>(h.shape(0));
    F.fill(0);
    const int m = static_cast<int>(rdm2.shape(0));
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < m; ++q)
        {
            double f = 0.0;
            for (int r = 0; r < m; ++r)
                f += h(p, r) * rdm1(r, q);
            F(p, q) = f;
        }
    }
    // (pr|st) is contiguous in p. Each nonzero density element
    // contributes a whole column without transposing the ERI tensor.
    for (int r = 0; r < m; ++r)
    {
        for (int q = 0; q < m; ++q)
        {
            for (int s = 0; s < m; ++s)
            {
                for (int t = 0; t < m; ++t)
                {
                    const double weight = rdm2(r, q, s, t);
                    if (weight == 0.0)
                        continue;
                    for (int p = 0; p < n; ++p)
                        F(p, q) += ijkp(s, t, r, p) * weight;
                }
            }
        }
    }
}

/// Largest rotation [radians] of the local model with signed curvature.
constexpr double local_limit = 0.02;

} // namespace

internal::CasscfIntegrals::CasscfIntegrals(const xt::xtensor<double, 4>& ao, int orbitals, int active,
                                           const ExactJK* cache, std::size_t nao)
{
    const auto n = cache ? nao : ao.shape(0);
    const auto m = static_cast<std::size_t>(orbitals);
    const auto a = static_cast<std::size_t>(active);
    if (!n || (!cache && ao.shape() != std::array{n, n, n, n}) || !m || m > n || !a || a > m || a > 14)
        throw std::invalid_argument("CASSCF: inconsistent integral dimensions");
    if (n > std::numeric_limits<int>::max() / a / a)
        throw std::overflow_error("CASSCF: integral blocks exceed BLAS dimensions");
    inactive_.resize({m, m});
    projected.resize({n, m});
    density.resize({n, n});
    potential.resize({n, n});
    j.resize({n, n, a, a});
    k.resize({n, n, a, a});
    half.resize({m, n, a, a});
    coulomb_.resize({m, m, a, a});
    exchange_.resize({m, m, a, a});
    // Expand each canonical pair once, before any rotations. Both orders
    // share its storage. Discard only rows that are identically zero.
    if (cache)
    {
        const auto pairs = n * (n + 1) / 2;
        if (cache->cache_bytes() != pairs * (pairs + 1) / 2 * sizeof(double))
            throw std::invalid_argument("CASSCF: cache dimension mismatch");
        rows.resize(pairs);
#pragma omp parallel
        {
            std::vector<double> scratch(n * n);
#pragma omp for schedule(static)
            for (std::size_t pair = 0; pair < pairs; ++pair)
            {
                cache->unpack_coulomb_cache_row(pair, scratch.data());
                if (std::ranges::any_of(scratch, [](double x) { return x != 0; }))
                    rows[pair] = scratch;
            }
        }
    }
    partners.resize(n);
#pragma omp parallel for schedule(static)
    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            if (cache)
            {
                const auto& row = rows[exact_jk_detail::pair_index(mu, nu)];
                if (!row.empty())
                    partners[mu].emplace_back(nu, row.data());
            }
            else
            {
                const double* row = &ao(mu, nu, 0, 0);
                if (std::any_of(row, row + n * n, [](double x) { return x != 0; }))
                    partners[mu].emplace_back(nu, row);
            }
        }
    }
}

void internal::CasscfIntegrals::transform(const xt::xtensor<double, 2>& h, const xt::xtensor<double, 2>& C, int core)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(density.shape(0));
    const int m = static_cast<int>(coulomb_.shape(0));
    const int a = static_cast<int>(coulomb_.shape(2));
    if (C.shape(0) != density.shape(0) || C.shape(1) != coulomb_.shape(0) || h.shape() != density.shape() || core < 0 ||
        core > m - a)
        throw std::invalid_argument("CASSCF: inconsistent coefficient or core dimensions");
    // D = C_core C_core^T. BLAS views row-major buffers as transposes.
    if (core)
    {
        gemm('T', 'N', n, n, core, 1, C.data(), m, C.data(), m, 0, density.data(), n);
    }
    else
    {
        density.fill(0);
    }
    std::copy_n(h.data(), h.size(), potential.data());
    j.fill(0);
    k.fill(0);
    // Share the sigma -> v projection between Coulomb and exchange.
    // Each worker owns complete output rows for one leading AO.
#pragma omp parallel for schedule(static)
    for (int mu = 0; mu < n; ++mu)
    {
        for (const auto& [nu, block] : partners[mu])
        {
            double direct = 0;
            for (int r = 0; r < n; ++r)
            {
                std::array<double, 14> active_row{}; // ci_dimension active-space cap
                double exch = 0;
                const double* row = block + static_cast<std::ptrdiff_t>(r) * n;
                for (int s = 0; s < n; ++s)
                {
                    const double x = row[s];
                    if (x == 0)
                        continue;
                    direct += x * density(r, s);
                    exch += x * density(nu, s);
                    for (int v = 0; v < a; ++v)
                        active_row[v] += x * C(s, core + v);
                }
                potential(mu, r) -= exch;
                for (int u = 0; u < a; ++u)
                {
                    const double cr = C(r, core + u);
                    const double cn = C(nu, core + u);
                    for (int v = 0; v < a; ++v)
                    {
                        j(mu, nu, u, v) += cr * active_row[v];
                        k(mu, r, u, v) += cn * active_row[v];
                    }
                }
            }
            potential(mu, nu) += 2 * direct;
        }
    }
    // C^T potential C, then reuse the rectangular intermediate for h C_core.
    gemm('N', 'N', m, n, n, 1, C.data(), m, potential.data(), n, 0, projected.data(), m);
    gemm('N', 'T', m, m, n, 1, projected.data(), m, C.data(), m, 0, inactive_.data(), m);
    bare_core_trace_ = 0;
    if (core)
    {
        gemm('N', 'N', core, n, n, 1, C.data(), m, h.data(), n, 0, projected.data(), m);
        for (int i = 0; i < core; ++i)
        {
            for (int mu = 0; mu < n; ++mu)
                bare_core_trace_ += C(mu, i) * projected(mu, i);
        }
    }
    // Leave the active pair contiguous through both remaining rotations.
    auto rotate = [&](const auto& block, auto& result) {
        gemm('N', 'T', n * a * a, m, n, 1, block.data(), n * a * a, C.data(), m, 0, half.data(), n * a * a);
        for (int p = 0; p < m; ++p)
            gemm('N', 'T', a * a, m, n, 1, &half(p, 0, 0, 0), a * a, C.data(), m, 0, &result(p, 0, 0, 0), a * a);
    };
    rotate(j, coulomb_);
    rotate(k, exchange_);
}

void internal::casscf_fock(const CasscfIntegrals& mo, const xt::xtensor<double, 2>& one,
                           const xt::xtensor<double, 4>& two, int core, std::span<double> integrals,
                           std::span<double> density, xt::xtensor<double, 2>& F, bool complete)
{
    const int n = static_cast<int>(mo.inactive().shape(0));
    const int a = static_cast<int>(one.shape(0));
    F.fill(0.0);

    // External columns vanish. Core columns need only Coulomb and exchange.
    for (int p = 0; p < n; ++p)
    {
        for (int i = 0; i < core; ++i)
        {
            if (!complete && p < core && p != i)
                continue;
            double f = 2 * mo.inactive()(p, i);
            for (int u = 0; u < a; ++u)
            {
                for (int v = 0; v < a; ++v)
                    f += one(u, v) * (2 * mo.coulomb()(p, i, u, v) - mo.exchange()(p, i, u, v));
            }
            F(p, i) = f;
        }
    }

    // Pack [h_eff(p,u), (pu|xy)] and [gamma(u,v), Gamma(u,v,x,y)]
    // into rows indexed by p and v. The CI solver bounds a by 14.
    const int width = casscf_row_width(a);
    for (int v = 0; v < a; ++v)
    {
        auto* d = density.data() + static_cast<std::ptrdiff_t>(v) * width;
        for (int u = 0; u < a; ++u)
        {
            d[u] = one(u, v);
            std::copy_n(&two(u, v, 0, 0), a * a, d + a + static_cast<std::ptrdiff_t>(u) * a * a);
        }
    }
    for (int p = 0; p < n; ++p)
    {
        auto* row = integrals.data() + static_cast<std::ptrdiff_t>(p) * width;
        for (int u = 0; u < a; ++u)
        {
            const int U = core + u;
            row[u] = mo.inactive()(p, U);
            std::copy_n(&mo.coulomb()(p, U, 0, 0), a * a, row + a + static_cast<std::ptrdiff_t>(u) * a * a);
        }
    }

    // BLAS sees row-major F as F^T. Write only core-active and
    // external-active blocks. Within the active block only F_vv is used.
    auto block = [&](int start, int rows) {
        if (rows > 0)
        {
            linalg::internal::gemm('T', 'N', a, rows, width, 1.0, density.data(), width,
                                   integrals.data() + static_cast<std::ptrdiff_t>(start) * width, width, 0.0,
                                   &F(start, core), n);
        }
    };
    if (complete)
    {
        block(0, n);
        return;
    }
    block(0, core);
    block(core + a, n - core - a);
    for (int v = 0; v < a; ++v)
    {
        const int V = core + v;
        const double* d = density.data() + static_cast<std::ptrdiff_t>(v) * width;
        F(V, V) = std::inner_product(d, d + width, integrals.data() + static_cast<std::ptrdiff_t>(V) * width, 0.0);
    }
}

void internal::casscf_core_active_curvature(const CasscfIntegrals& mo, const xt::xtensor<double, 2>& act1,
                                            const xt::xtensor<double, 4>& act2, const xt::xtensor<double, 2>& F,
                                            int ncore, xt::xtensor<double, 2>& curvature)
{
    const int ncas = static_cast<int>(act1.shape(0));
    for (int i = 0; i < ncore; ++i)
    {
        const double bii = mo.inactive()(i, i);
        for (int t = 0; t < ncas; ++t)
        {
            const int q = ncore + t;
            // Half the fixed-CI second derivative of the energy under
            // C_i' = C_q, C_q' = -C_i, from differentiating F_qi-F_iq.
            double d = -F(i, i) - F(q, q) + 2 * mo.inactive()(q, q) + act1(t, t) * bii +
                       2 * (3 * mo.exchange()(i, i, t, t) - mo.coulomb()(i, i, t, t));
            for (int u = 0; u < ncas; ++u)
            {
                d -= 2 * act1(t, u) * (3 * mo.exchange()(i, i, t, u) - mo.coulomb()(i, i, t, u));
                for (int v = 0; v < ncas; ++v)
                {
                    d += act1(u, v) * (2 * mo.coulomb()(q, q, u, v) - mo.exchange()(q, q, u, v)) +
                         act2(t, t, u, v) * mo.coulomb()(i, i, u, v) +
                         (act2(t, u, t, v) + act2(t, u, v, t)) * mo.exchange()(i, i, u, v);
                }
            }
            curvature(i, t) = 2 * d;
        }
    }
}

std::pair<int, int> CasscfCycle::active_populations(int orbitals, int electrons, int alpha, int beta)
{
    if (orbitals <= 0 || electrons < 0 || beta < 0 || alpha < beta)
        throw std::invalid_argument("CASSCF: invalid ncas, nelecas or reference populations");
    // Each inactive orbital removes one electron of each spin, preserving 2 M_S.
    const int excess = alpha - beta;
    if (electrons < excess || (electrons - excess) % 2 != 0)
        throw std::invalid_argument("CASSCF: nelecas is incompatible with the reference spin projection");
    const int down = (electrons - excess) / 2;
    const int up = electrons - down;
    if (down > beta || up > orbitals)
        throw std::invalid_argument("CASSCF: nelecas exceeds the reference population or active orbital capacity");
    return {up, down};
}

CasscfCycle::CasscfCycle(const internal::IntegralView& view, const SlaterDeterminant& det, double e_scf_ha, int ncas_in,
                         int nelecas_in, CasscfCycle::Source source, std::span<const double> fractions)
    : ints(view), e_scf(e_scf_ha), ncas(ncas_in), nelecas(nelecas_in)
{
    using Spin = SlaterDeterminant::Spin;
    const auto* cache = std::get_if<const internal::ExactJK*>(&source);
    const auto* fixed = std::get_if<FixedOrbitals>(&source);
    if (fixed)
        cache = &fixed->cache;
    if (!cache)
        packed_eri = std::get<Nevpt2Reference>(source).packed;
    if ((!cache || !*cache) && packed_eri.empty() && ints.ERI.size() == 0)
    {
        throw std::invalid_argument("casscf_energy: ERI is not materialized; "
                                    "call with compute_eri=true.");
    }
    const int beta = det.n_electrons(Spin::beta);
    const auto [up, down] = active_populations(ncas, nelecas, det.n_electrons(Spin::alpha), beta);
    if (up != down && (!cache || !fractions.empty()))
        throw std::invalid_argument("CASSCF: state averaging and NEVPT2 require a closed shell");
    packed_residual = up != down || !fractions.empty();
    const auto& coefficients = det.coefficients(Spin::alpha);
    n_mo = static_cast<int>(coefficients.shape(1));
    ncore = beta - down;
    if (ncas > n_mo - ncore)
    {
        throw std::invalid_argument("casscf_energy: ncas=" + std::to_string(ncas) +
                                    " exceeds n_mo - ncore=" + std::to_string(n_mo - ncore));
    }
    ci.prepare(ncas, up, down);
    weights = fractions;
    if (weights.size() > ci.ground.c.size())
        throw std::invalid_argument("CASSCF: more weights than active determinants");
    root_energies.resize(weights.empty() ? 1 : weights.size());
    C = coefficients;
    const int nvirt = n_mo - ncore - ncas;
    const auto a = static_cast<std::size_t>(ncas);
    const auto core = static_cast<std::size_t>(ncore);

    h_eff.resize({a, a});
    g_act.resize({a, a, a, a});
    if (fixed)
    {
        // No rotation pairs or BFGS storage. ao_density builds both RDMs.
        mo.emplace(ints.ERI, n_mo, ncas, fixed->cache, ints.n_basis);
        return;
    }
    // Non-redundant orbital pairs: core–active, active–virtual, core–virtual.
    pairs.reserve(core * a + (a + core) * nvirt);
    for (int i = 0; i < ncore; ++i)
    {
        for (int u = 0; u < ncas; ++u)
            pairs.emplace_back(i, ncore + u);
    }
    for (int u = 0; u < ncas; ++u)
    {
        for (int v = 0; v < nvirt; ++v)
            pairs.emplace_back(ncore + u, ncore + ncas + v);
    }
    for (int i = 0; i < ncore; ++i)
    {
        for (int v = 0; v < nvirt; ++v)
            pairs.emplace_back(i, ncore + ncas + v);
    }

    const auto n = static_cast<std::size_t>(n_mo);
    K = xt::zeros<double>({n, n});

    h_mo.resize({n, n});
    grad.resize(pairs.size());
    if (!weights.empty())
    {
        if (!pairs.empty() && ci.ground.c.size() > 1)
            accepted_ci.resize(weights.size() * ci.ground.c.size());
        accepted_density.resize({a, a});
        if (weights.size() > 1)
        {
            root = ci.ground;
            root_density.resize({a, a});
            root_pair_density.resize({a, a, a, a});
        }
    }
    if (!pairs.empty() || !weights.empty())
    {
        active_density.resize({a, a});
        active_pair_density.resize({a, a, a, a});
        fock.resize({n, n});
    }
    if (cache)
    {
        mo.emplace(ints.ERI, n_mo, ncas, *cache, ints.n_basis);
        if (pairs.empty())
            return;
        first.resize(C.size());
        second.resize(C.size());
        const auto m = pairs.size();
        const auto width = internal::casscf_row_width(ncas);
        curvature.resize({core, a});
        integrals.resize(n * width);
        packed_density.resize(a * width);
        accepted_C.resize(C.shape());
        inverse_hessian = xt::zeros<double>({m, m});
        previous_gradient.resize(m);
        step.resize(m);
        y.resize(m);
        by.resize(m);
        return;
    }
    bfgs.emplace(pairs.size(), ncas, std::get<Nevpt2Reference>(source).energy_tol);
    if (!weights.empty())
    {
        // Start from canonical RHF gaps, which include the screening
        // of the nuclei by the other electrons. The first CI solve
        // supplies the fractional occupations for the curvature.
        const auto& eps = det.orbital_energies(Spin::alpha);
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto [p, q] = pairs[i];
            bfgs->inverse(i, i) = eps(q) - eps(p);
        }
    }
    const auto packed = packed_eri;
    const auto m = static_cast<std::size_t>(ncore) + ncas;
    const auto ao = C.shape(0);
    if (ao == 0 || ao > std::numeric_limits<int>::max() / ao / ao)
        throw std::overflow_error("CASSCF: AO dimensions exceed BLAS range");
    const auto width = packed.empty() ? ao * ao : ao * (ao + 1) / 2;
    if ((packed.empty() ? ints.ERI.shape() != std::array{ao, ao, ao, ao} : packed.size() != ao * ao * width) ||
        n > ao || ints.Hcore.shape() != std::array{ao, ao})
        throw std::invalid_argument("CASSCF: inconsistent AO dimensions");
    first.resize(m * ao * width);
    second.resize(m * ao * ao + (packed.empty() ? 0 : m * width));
    third.resize(m * m * m * ao);
    ijkp.resize({m, m, m, n});
    if (!pairs.empty())
    {
        density.resize({n, n});
        pair_density.resize({m, m, m, m});
    }
}

void CasscfCycle::rotate()
{
    if (!have_step)
        return;
    // Scaled Taylor series for exp(K). CASCI overwrites these buffers
    // next. Both ERI intermediates fit at least ao x n_mo (ao >= n_mo).
    using linalg::internal::gemm;
    const int n = n_mo;
    const int ao = static_cast<int>(C.shape(0));
    const auto size = K.size();
    double norm2 = 0;
    for (double x : K)
        norm2 += x * x;
    rotation_norm = std::sqrt(norm2);
    int scale = 0;
    double norm = rotation_norm;
    while (norm > 0.25 && scale < 60)
    {
        norm *= 0.5;
        ++scale;
    }
    double* term = first.data();
    double* next = second.data();
    double* rotation = h_mo.data();
    h_mo.fill(0);
    for (int i = 0; i < n; ++i)
        h_mo(i, i) = 1;
    std::copy_n(rotation, size, term);
    for (int k = 1; k <= 30; ++k)
    {
        gemm('N', 'N', n, n, n, std::ldexp(1.0, -scale), K.data(), n, term, n, 0, next, n);
        double largest = 0;
        for (std::size_t i = 0; i < size; ++i)
        {
            next[i] /= k;
            rotation[i] += next[i];
            largest = std::max(largest, std::abs(next[i]));
        }
        std::swap(term, next);
        if (largest < 1e-17)
            break;
    }
    for (int k = 0; k < scale; ++k)
    {
        gemm('N', 'N', n, n, n, 1, rotation, n, rotation, n, 0, next, n);
        std::swap(rotation, next);
    }
    gemm('N', 'N', n, ao, n, 1, rotation, n, have_accepted ? accepted_C.data() : C.data(), n, 0, term, n);
    std::copy_n(term, C.size(), C.data());
    have_step = false;
}

void CasscfCycle::unpack_pairs(const double* source, double* dest, std::size_t rows, std::size_t n)
{
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t c = 0; c < n; ++c)
        {
            for (std::size_t d = 0; d <= c; ++d)
                dest[c * n + d] = dest[d * n + c] = *source++;
        }
        dest += n * n;
    }
}

double CasscfCycle::active_hamiltonian(internal::CasscfIntegrals& exact)
{
    double e_core = ints.V_nuc;
    exact.transform(ints.Hcore, C, ncore);
    e_core += exact.bare_core_trace();
    for (int i = 0; i < ncore; ++i)
        e_core += exact.inactive()(i, i);

    // Effective active Hamiltonian.
    const auto na = static_cast<std::size_t>(ncas);

    for (int u = 0; u < ncas; ++u)
    {
        const int U = ncore + u;
        for (int v = 0; v < ncas; ++v)
        {
            const int V = ncore + v;
            h_eff(u, v) = exact.inactive()(U, V);
            std::copy_n(&exact.coulomb()(U, V, 0, 0), na * na, &g_act(u, v, 0, 0));
        }
    }
    return e_core;
}

double CasscfCycle::transformed_active_hamiltonian()
{
    // The CI and generalized Fock use (pk|ij) with only p unrestricted.
    // Contract three leading AO indices into the core + active block,
    // then leave the full MO index contiguous for the last product.
    using linalg::internal::gemm;
    const int n = static_cast<int>(C.shape(0));
    const int m = ncore + ncas;
    const int width = packed_eri.empty() ? n * n : n * (n + 1) / 2;
    const int cube = n * width;
    // Row-major C and Hcore appear transposed to column-major BLAS.
    // The first ERI buffer also fits the n x n_mo one-body intermediate.
    gemm('N', 'N', n_mo, n, n, 1, C.data(), n_mo, ints.Hcore.data(), n, 0, first.data(), n_mo);
    gemm('N', 'T', n_mo, n_mo, n, 1, first.data(), n_mo, C.data(), n_mo, 0, h_mo.data(), n_mo);
    gemm('N', 'T', cube, m, n, 1, packed_eri.empty() ? ints.ERI.data() : packed_eri.data(), cube, C.data(), n_mo, 0,
         first.data(), cube);
    for (int i = 0; i < m; ++i)
    {
        auto* half = second.data() + (packed_eri.empty() ? 0 : m * n * n);
        gemm('N', 'T', width, m, n, 1, first.data() + static_cast<std::size_t>(i) * cube, width, C.data(), n_mo, 0,
             half, width);
        if (!packed_eri.empty())
            unpack_pairs(half, second.data(), m, n);
        for (int j = 0; j < m; ++j)
        {
            gemm('N', 'T', n, m, n, 1, second.data() + static_cast<std::ptrdiff_t>(j) * n * n, n, C.data(), n_mo, 0,
                 third.data() + (static_cast<std::size_t>(i) * m + j) * m * n, n);
        }
    }
    gemm('N', 'N', n_mo, m * m * m, n, 1, C.data(), n_mo, third.data(), n, 0, ijkp.data(), n_mo);
    const auto g_mo = xt::transpose(ijkp, {3, 2, 0, 1});

    // Frozen-core energy (closed-shell).
    double e_core = ints.V_nuc;
    for (int i = 0; i < ncore; ++i)
    {
        e_core += 2.0 * h_mo(i, i);
        for (int j = 0; j < ncore; ++j)
            e_core += 2.0 * g_mo(i, i, j, j) - g_mo(i, j, j, i);
    }

    // Effective active Hamiltonian.
    for (int u = 0; u < ncas; ++u)
    {
        const int U = ncore + u;
        for (int v = 0; v < ncas; ++v)
        {
            const int V = ncore + v;
            double he = h_mo(U, V);
            for (int i = 0; i < ncore; ++i)
                he += 2.0 * g_mo(U, V, i, i) - g_mo(U, i, i, V);
            h_eff(u, v) = he;
            for (int r = 0; r < ncas; ++r)
            {
                const int R = ncore + r;
                for (int s = 0; s < ncas; ++s)
                {
                    const int S = ncore + s;
                    g_act(u, v, r, s) = g_mo(U, V, R, S);
                }
            }
        }
    }
    return e_core;
}

void CasscfCycle::follow_accepted_roots()
{
    // At a degenerate boundary LAPACK can rotate a selected state into
    // an unselected one on every solve. Align each tied column with its
    // last accepted coefficients by orthogonal rotations in the remaining
    // eigenspace. Never permute distinct energies or mix their densities.
    const auto dim = ci.ground.c.size();
    for (std::size_t r = 0; r < weights.size(); ++r)
    {
        auto* v = ci.matrix.data() + r * dim;
        const auto* prev = accepted_ci.data() + r * dim;
        for (std::size_t j = r + 1; j < dim; ++j)
        {
            if (!ci.tied(r, j))
                break;
            auto* u = ci.matrix.data() + j * dim;
            const double a = std::inner_product(v, v + dim, prev, 0.0);
            const double b = std::inner_product(u, u + dim, prev, 0.0);
            const double norm = std::hypot(a, b);
            if (norm == 0)
                continue;
            for (std::size_t i = 0; i < dim; ++i)
            {
                const double x = v[i];
                v[i] = (a * x + b * u[i]) / norm;
                u[i] = (a * u[i] - b * x) / norm;
            }
        }
    }
    std::copy_n(ci.matrix.data(), dim, ci.ground.c.data());
}

void CasscfCycle::casci()
{
    ci.assemble(h_eff, g_act, mo ? active_hamiltonian(*mo) : transformed_active_hamiltonian());
    ci.diagonalize(weights.empty() ? ci.ground.c.size() : weights.size());
    root_energies[0] = e_cas = ci.ground.energy;
    if (weights.empty())
        return;

    const auto dim = ci.ground.c.size();
    if (have_accepted && !accepted_ci.empty())
        follow_accepted_roots();
    // Each eigenvector is contiguous. Contract each independently
    // so that the ensemble contains no transition density terms.
    make_rdm12(ci.ground, ncas, active_density, active_pair_density);
    e_cas *= weights[0];
    active_density *= weights[0];
    active_pair_density *= weights[0];
    for (std::size_t r = 1; r < weights.size(); ++r)
    {
        root_energies[r] = ci.eigenvalues[r];
        if (weights[r] == 0.0)
            continue;
        e_cas += weights[r] * root_energies[r];
        std::copy_n(ci.matrix.data() + r * dim, dim, root.c.data());
        make_rdm12(root, ncas, root_density, root_pair_density);
        for (std::size_t i = 0; i < root_density.size(); ++i)
            active_density.data()[i] += weights[r] * root_density.data()[i];
        for (std::size_t i = 0; i < root_pair_density.size(); ++i)
            active_pair_density.data()[i] += weights[r] * root_pair_density.data()[i];
    }
}

xt::xtensor<double, 2> CasscfCycle::ao_density()
{
    // Full active spaces and fixed orbitals skip the orbital gradient and its RDM construction.
    if (pairs.empty() && weights.empty())
        make_rdm12(ci.ground, ncas, active_density, active_pair_density);
    using linalg::internal::gemm;
    const int ao = static_cast<int>(C.shape(0));
    auto result = xt::xtensor<double, 2>::from_shape({C.shape(0), C.shape(0)});
    // BLAS sees the row-major coefficients as C^T. Reuse the rotation
    // workspace for gamma C_active^T after the final macroiteration.
    first.resize(C.size());
    const double* active = C.data() + ncore;
    gemm('N', 'N', ncas, ao, ncas, 1, active_density.data(), ncas, active, n_mo, 0, first.data(), ncas);
    gemm('T', 'N', ao, ao, ncas, 1, active, n_mo, first.data(), ncas, 0, result.data(), ao);
    if (ncore)
        gemm('T', 'N', ao, ao, ncore, 2, C.data(), n_mo, C.data(), n_mo, 1, result.data(), ao);
    return result;
}

std::size_t CasscfCycle::seed_instability()
{
    // Compare the strongest first-order coupling in the augmented
    // Hessian with negative core-active curvature at the RHF seed.
    // Symmetry can make the derivative of a downhill rotation zero.
    if (!mo)
        throw std::logic_error("CASSCF: the seed curvature needs exact integrals");
    std::size_t unstable = pairs.size();
    double lowest = -gmax;
    internal::casscf_core_active_curvature(*mo, active_density, active_pair_density, fock, ncore, curvature);
    for (std::size_t k = 0; k < curvature.size(); ++k)
    {
        if (curvature.data()[k] < lowest)
        {
            lowest = curvature.data()[k];
            unstable = k;
        }
    }
    return unstable;
}

void CasscfCycle::update_inverse_hessian()
{
    const auto m = pairs.size();
    // Inverse BFGS in the moving MO basis. Positive secant curvature
    // preserves a descent direction even for nearly filled active MOs.
    for (std::size_t k = 0; k < m; ++k)
    {
        const auto [p, q] = pairs[k];
        step[k] = K(q, p);
        y[k] = previous_gradient[k] - grad[k];
    }
    const double sy = std::inner_product(step.begin(), step.end(), y.begin(), 0.0);
    const double ss = std::inner_product(step.begin(), step.end(), step.begin(), 0.0);
    const double yy = std::inner_product(y.begin(), y.end(), y.begin(), 0.0);
    // A small step can resolve a negative mode of the relaxed CI
    // surface even with positive fixed-CI diagonal curvatures. Follow
    // that stationary point with symmetric rank-one secants. Exclude
    // large symmetry-breaking rotations from this local model.
    const double eps = std::numeric_limits<double>::epsilon();
    const double noise = std::sqrt(eps * ss * yy);
    if (weights.empty() && ss <= local_limit * local_limit && sy < -noise)
        signed_model = true;
    if (signed_model || sy > noise)
    {
        for (std::size_t k = 0; k < m; ++k)
            by[k] = std::inner_product(y.begin(), y.end(), &inverse_hessian(k, 0), 0.0);
    }
    if (signed_model)
    {
        // r = s - B y. SR1 enforces B' y = s even for uphill steps.
        for (std::size_t k = 0; k < m; ++k)
            by[k] = step[k] - by[k];
        const double ry = std::inner_product(by.begin(), by.end(), y.begin(), 0.0);
        const double rr = std::inner_product(by.begin(), by.end(), by.begin(), 0.0);
        if (std::abs(ry) > std::sqrt(eps * rr * yy))
        {
            for (std::size_t i = 0; i < m; ++i)
            {
                for (std::size_t j = 0; j < m; ++j)
                    inverse_hessian(i, j) += by[i] * by[j] / ry;
            }
        }
    }
    else if (sy > noise)
    {
        const double scale = 1 + std::inner_product(y.begin(), y.end(), by.begin(), 0.0) / sy;
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j < m; ++j)
                inverse_hessian(i, j) += (scale * step[i] * step[j] - by[i] * step[j] - step[i] * by[j]) / sy;
        }
    }
}

void CasscfCycle::orbital_gradient()
{
    if (weights.empty())
        make_rdm12(ci.ground, ncas, active_density, active_pair_density);
    if (mo)
    {
        internal::casscf_fock(*mo, active_density, active_pair_density, ncore, integrals, packed_density, fock);
    }
    else
    {
        embed_rdms(ncore, ncas, active_density, active_pair_density, density, pair_density);
        generalized_fock(h_mo, ijkp, density, pair_density, fock);
    }

    gmax = 0.0;
    for (std::size_t k = 0; k < pairs.size(); ++k)
    {
        const int p = pairs[k].first;
        const int q = pairs[k].second;
        // grad = 2(F_pq − F_qp). dE/dκ = −grad for κ = K_qp.
        grad[k] = 2.0 * (fock(p, q) - fock(q, p));
        if (!std::isfinite(grad[k]))
            throw std::runtime_error("CASSCF: nonfinite orbital gradient");
        gmax = std::max(gmax, std::abs(grad[k]));
    }

    // F - F^T is half of the rotation derivative used here.
    orbital_gradient_norm = 0.5 * std::sqrt(std::inner_product(grad.begin(), grad.end(), grad.begin(), 0.0));
}

double CasscfCycle::diagonal_curvature(std::size_t k) const
{
    const auto occupation = [&](int p) {
        if (p < ncore)
            return 2.0;
        return p < ncore + ncas ? active_density(p - ncore, p - ncore) : 0.0;
    };
    const auto [p, q] = pairs[k];
    return 2 * (fock(q, q) - fock(p, p)) * (occupation(p) - occupation(q));
}

std::optional<double> CasscfCycle::lowest_curvature()
{
    if (pairs.empty())
        return std::nullopt;
    const auto m = pairs.size();
    // Rotate every trial from the converged orbitals.
    std::copy_n(C.data(), C.size(), accepted_C.data());
    have_accepted = true;
    const auto gradient_at = [&](const RealVector& direction, double scale) {
        K.fill(0);
        for (std::size_t k = 0; k < m; ++k)
        {
            const auto [p, q] = pairs[k];
            K(q, p) = scale * direction(k);
            K(p, q) = -K(q, p);
        }
        have_step = true;
        rotate();
        casci();
        orbital_gradient();
    };
    RealVector diagonal = xt::zeros<double>({m});
    for (std::size_t k = 0; k < m; ++k)
        diagonal(k) = std::max(0.1, std::abs(diagonal_curvature(k)));
    // Truncation is of order step^2, and the noise of the gradient 1e-13 / step.
    constexpr double step_size = 1e-3;
    const auto product = [&](const RealVector& direction) {
        RealVector result = xt::zeros<double>({m});
        for (const double sign : {1.0, -1.0})
        {
            gradient_at(direction, sign * step_size);
            // `grad` is the negative derivative.
            for (std::size_t k = 0; k < m; ++k)
                result(k) -= sign * grad[k] / (2 * step_size);
        }
        return result;
    };
    const double lowest = internal::StabilityAnalysis::lowest_root(diagonal, product, 1e-4).value;
    gradient_at(RealVector(xt::zeros<double>({m})), 0);
    return lowest;
}

void CasscfCycle::gradient()
{
    // No non-redundant rotations ⇒ the orbital gradient is identically zero
    // and CASSCF ≡ CASCI. Do not invent a step.
    if (pairs.empty())
    {
        gmax = 0.0;
        have_step = false;
        return;
    }

    orbital_gradient();
    if (bfgs)
    {
        bfgs->update(*this);
        have_step = true;
        return;
    }

    // K(q,p) is the displacement and grad is the negative derivative.
    // Retry uphill steps from the last accepted orbitals. Keep each trial
    // visible to the driver's macroiteration budget. Ignore energy changes
    // at roundoff, where only the gradient resolves progress.
    const auto m = pairs.size();
    rejected = false;
    if (have_accepted && !signed_model &&
        e_cas >
            accepted_energy + 64 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(accepted_energy)))
    {
        rejected = true;
        K *= 0.5;
        have_step = true;
        return;
    }
    if (!weights.empty())
    {
        if (have_accepted)
        {
            energy_change = std::abs(e_cas - accepted_energy);
            double delta2 = 0;
            for (std::size_t i = 0; i < active_density.size(); ++i)
            {
                const double d = active_density.data()[i] - accepted_density.data()[i];
                delta2 += d * d;
            }
            // Bound the full density movement in the orthonormal MO basis.
            // Occupations lie in [0,2], so ||[K,D]||_F <= 2 ||K||_F.
            density_change = std::sqrt(delta2) + 2 * rotation_norm;
        }
        if (!accepted_ci.empty())
            std::copy_n(ci.matrix.data(), accepted_ci.size(), accepted_ci.data());
        std::copy_n(active_density.data(), active_density.size(), accepted_density.data());
    }
    std::size_t unstable = m; // The pair to break, or m.
    if (!have_accepted)
    {
        unstable = seed_instability();
        for (std::size_t k = 0; k < m; ++k)
            inverse_hessian(k, k) = 1 / std::max(0.1, std::abs(diagonal_curvature(k)));
    }
    else
    {
        update_inverse_hessian();
    }
    double largest = 0;
    for (std::size_t k = 0; k < m; ++k)
    {
        const auto [p, q] = pairs[k];
        const double kap = std::inner_product(grad.begin(), grad.end(), &inverse_hessian(k, 0), 0.0);
        largest = std::max(largest, std::abs(kap));
        K(q, p) = kap;
        K(p, q) = -kap;
    }
    if (unstable != m)
    {
        const auto [i, q] = pairs[unstable];
        K.fill(0);
        K(q, i) = std::copysign(0.5, grad[unstable]);
        K(i, q) = -K(q, i);
    }
    else
    {
        const double limit = signed_model ? local_limit : 0.5;
        if (largest > limit)
            K *= limit / largest;
    }
    std::copy_n(C.data(), C.size(), accepted_C.data());
    accepted_energy = e_cas;
    previous_gradient.swap(grad);
    have_accepted = true;
    have_step = true;
}

void internal::CasscfBfgs::update(CasscfCycle& cycle)
{
    const auto m = cycle.pairs.size();
    double norm2 = 0;
    for (double x : cycle.grad)
        norm2 += x * x;
    gradient_norm = std::sqrt(norm2);
    if (have_previous)
    {
        energy_change = std::abs(cycle.e_cas - last_energy);
        double delta2 = 0;
        for (std::size_t i = 0; i < last_density.size(); ++i)
        {
            const double delta = cycle.active_density.data()[i] - last_density.data()[i];
            delta2 += delta * delta;
        }
        density_change = std::sqrt(delta2);
    }
    last_energy = cycle.e_cas;
    std::copy_n(cycle.active_density.data(), last_density.size(), last_density.data());
    if (!have_previous)
    {
        have_previous = true;
        for (std::size_t i = 0; i < m; ++i)
        {
            auto [p, q] = cycle.pairs[i];
            if (cycle.weights.empty())
            {
                const double gap = cycle.h_mo(q, q) - cycle.h_mo(p, p);
                inverse(i, i) = 1.0 / std::max(0.5, 4 * std::abs(gap));
            }
            else
            {
                // d²E/dκ² ≈ 2 (n_p - n_q) (ε_q - ε_p) at the reference.
                const double curvature = 2 * (cycle.density(p, p) - cycle.density(q, q)) * inverse(i, i);
                inverse(i, i) = 1 / std::max(0.1, std::abs(curvature));
            }
        }
    }
    else
    {
        double sy = 0;
        double yhy = 0;
        for (std::size_t i = 0; i < m; ++i)
        {
            y[i] = previous[i] - cycle.grad[i];
            sy += step[i] * y[i];
        }
        if (sy > 0)
        {
            for (std::size_t i = 0; i < m; ++i)
            {
                hy[i] = 0;
                for (std::size_t j = 0; j < m; ++j)
                    hy[i] += inverse(i, j) * y[j];
                yhy += y[i] * hy[i];
            }
            for (std::size_t i = 0; i < m; ++i)
            {
                for (std::size_t j = 0; j < m; ++j)
                    inverse(i, j) += ((1 + yhy / sy) * step[i] * step[j] - hy[i] * step[j] - step[i] * hy[j]) / sy;
            }
        }
    }
    previous = cycle.grad;
    double largest = 0;
    for (std::size_t i = 0; i < m; ++i)
    {
        step[i] = 0;
        for (std::size_t j = 0; j < m; ++j)
            step[i] += inverse(i, j) * previous[j];
        largest = std::max(largest, std::abs(step[i]));
    }
    for (std::size_t i = 0; i < m; ++i)
    {
        auto [p, q] = cycle.pairs[i];
        step[i] /= std::max(1.0, largest / 0.2);
        cycle.K(q, p) = step[i];
        cycle.K(p, q) = -step[i];
    }
}

} // namespace ATV::cpu::scf
