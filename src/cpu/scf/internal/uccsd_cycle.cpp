/// @brief Canonical UHF CCSD. Gauss & Stanton, JCP 103, 3561 (1995), Table III.
/// Increments are packed without redundant amplitudes.
#include "atomiverse/cpu/scf/internal/uccsd_cycle.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_integrals.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <numeric>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
/// Fill only blocks with occupied indices. The fitted route never constructs a virtual quartet.
template <class Integrals>
void occupied_blocks(const Integrals& g, CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    auto& oooo = solution.oooo;
    oooo = xt::zeros<double>({No, No, No, No});
    auto& ooov = solution.ooov;
    ooov = xt::zeros<double>({No, No, No, Nv});
    auto& oovv = solution.oovv;
    oovv = xt::zeros<double>({No, No, Nv, Nv});
    auto& ovov = solution.ovov;
    ovov = xt::zeros<double>({No, Nv, No, Nv});
    auto& ovvv = solution.ovvv;
    ovvv = xt::zeros<double>({No, Nv, Nv, Nv});

    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < no; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < no; ++s)
                    oooo(p, q, r, s) = g(p, q, r, s);
                for (int s = 0; s < nv; ++s)
                    ooov(p, q, r, s) = g(p, q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    oovv(p, q, r, s) = g(p, q, no + r, no + s);
            }
        }
    }
    for (int p = 0; p < no; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < no; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovov(p, q, r, s) = g(p, no + q, r, no + s);
            }
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    ovvv(p, q, r, s) = g(p, no + q, no + r, no + s);
            }
        }
    }
}

void virtual_block(const SpinOrbitalIntegrals& g, CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto Nv = static_cast<std::size_t>(nv);
    auto& vvvv = solution.vvvv;
    vvvv.resize({Nv, Nv, Nv, Nv});
    for (int p = 0; p < nv; ++p)
    {
        for (int q = 0; q < nv; ++q)
        {
            for (int r = 0; r < nv; ++r)
            {
                for (int s = 0; s < nv; ++s)
                    vvvv(p, q, r, s) = g(no + p, no + q, no + r, no + s);
            }
        }
    }
}

/// @brief Physical Fock matrix of the accepted density.
/// @param ha Bare Hamiltonian in the alpha orbitals [Ha], `hb` in the beta ones.
template <class Integrals>
void build_fock(const Integrals& g, const xt::xtensor<double, 2>& ha, const xt::xtensor<double, 2>& hb,
                CCSDSolution& solution)
{
    const int no = solution.no;
    const int nv = solution.nv;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);
    auto fock = [&](int p, int q) {
        const auto& P = g.orbital(p);
        const auto& Q = g.orbital(q);
        if (P.spin != Q.spin)
            return 0.;
        double value = (P.spin ? hb : ha)(P.spat, Q.spat);
        for (int i = 0; i < no; ++i)
            value += g(p, i, q, i);
        return value;
    };
    solution.eps_so.resize(no + nv);
    solution.foo.resize({No, No});
    solution.fvv.resize({Nv, Nv});
    solution.fov.resize({No, Nv});
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
            solution.foo(i, j) = fock(i, j);
        for (int a = 0; a < nv; ++a)
            solution.fov(i, a) = fock(i, no + a);
        solution.eps_so[i] = solution.foo(i, i);
    }
    for (int a = 0; a < nv; ++a)
    {
        for (int b = 0; b < nv; ++b)
            solution.fvv(a, b) = fock(no + a, no + b);
        solution.eps_so[no + a] = solution.fvv(a, a);
    }
}

/// @brief Every independent single and double that conserves the spin, with its denominator.
std::vector<UccsdCycle::Excitation> spin_conserving_excitations(const CCSDSolution& s,
                                                                std::array<UccsdCycle::Ladder, 3>& ladders)
{
    const int no = s.no;
    const int na = s.n_alpha;
    const int nb = s.n_beta;
    const int nva = s.n_vir_a;
    const int nvb = s.n_vir_b;
    std::vector<UccsdCycle::Excitation> list;
    auto gap = [&](int i, int a) {
        const double d = s.eps_so[i] - s.eps_so[no + a];
        if (!std::isfinite(d) || d >= 0)
            throw std::invalid_argument("UCCSD: invalid spin-conserving denominator");
        return d;
    };
    const int occ[] = {0, na, na + nb};
    const int vir[] = {0, nva, nva + nvb};
    for (int sector = 0; sector < 3; ++sector)
    {
        const int first = sector == 2 ? 0 : sector;
        const int second = sector == 2 ? 1 : sector;
        if (first == second)
        {
            for (int i = occ[first]; i < occ[first + 1]; ++i)
            {
                for (int a = vir[first]; a < vir[first + 1]; ++a)
                    list.push_back({i, -1, a, -1, gap(i, a)});
            }
        }
        auto& block = ladders[sector];
        auto pairs = [&](auto& indices, const int* starts) {
            for (int i = starts[first]; i < starts[first + 1]; ++i)
            {
                const int end = first == second ? i : starts[second + 1];
                for (int j = starts[second]; j < end; ++j)
                    indices.emplace_back(i, j);
            }
        };
        pairs(block.holes, occ);
        pairs(block.particles, vir);
        block.offset = list.size();
        const auto o = block.holes.size();
        const auto v = block.particles.size();
        if (o == 0 || v == 0)
            continue;
        if (s.vvvv.size() != 0)
        {
            block.Wmnij.resize({o, o});
            block.Wabef.resize({v, v});
            block.tau.resize({o, v});
            block.integrals.resize({o, v});
        }
        for (const auto& [i, j] : block.holes)
        {
            for (const auto& [a, b] : block.particles)
            {
                if (block.integrals.size() != 0)
                    block.integrals.data()[list.size() - block.offset] = s.oovv(i, j, a, b);
                list.push_back({i, j, a, b, gap(i, a) + gap(j, b)});
            }
        }
    }
    return list;
}
} // namespace

UccsdCycle::UccsdCycle(const IntegralView& ints, const SlaterDeterminant& det, double reference, int diis_history,
                       const RealMatrix* fit)
    : e_scf(reference), history(std::max(diis_history, 1))
{
    using Spin = SlaterDeterminant::Spin;
    if (!fit && ints.ERI.size() == 0)
    {
        throw std::invalid_argument("UCCSD: ERI is not materialized; need compute_eri=true.");
    }
    if (det.restricted())
    {
        throw std::invalid_argument("UCCSD: requires an unrestricted (UHF) determinant — use "
                                    "CCSD with an RHF reference for a closed shell.");
    }
    if (det.generalized())
    {
        throw std::invalid_argument("UCCSD: GHF (spinor) reference is not supported.");
    }
    const auto& Ca = det.coefficients(Spin::alpha);
    const auto& Cb = det.coefficients(Spin::beta);
    const xt::xtensor<double, 1>& eps_a = det.orbital_energies(Spin::alpha);
    const xt::xtensor<double, 1>& eps_b = det.orbital_energies(Spin::beta);
    const int n_mo = static_cast<int>(Ca.shape(1));
    if (static_cast<int>(Cb.shape(1)) != n_mo)
    {
        throw std::invalid_argument("UCCSD: α and β MO counts differ — unsupported.");
    }
    const int na = det.n_electrons(Spin::alpha);
    const int nb = det.n_electrons(Spin::beta);
    const int nva = n_mo - na;
    const int nvb = n_mo - nb;
    if (nva < 0 || nvb < 0)
    {
        throw std::invalid_argument("UCCSD: occupation exceeds MO count.");
    }

    auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
    };
    if (!std::isfinite(reference) || !finite(eps_a) || !finite(eps_b) || !finite(Ca) || !finite(Cb) ||
        !(fit ? finite(*fit) : finite(ints.ERI)) || !finite(ints.Hcore))
        throw std::invalid_argument("UCCSD: nonfinite reference");
    solution.n_alpha = solution.n_occ_sp = na;
    solution.n_beta = nb;
    solution.n_vir_a = solution.n_vir_sp = nva;
    solution.n_vir_b = nvb;
    solution.no = na + nb;
    solution.nv = nva + nvb;
    for (auto spin : {Spin::alpha, Spin::beta})
    {
        for (int i = 0; i < n_mo; ++i)
        {
            if (det.occupations(spin)(i) != (i < det.n_electrons(spin) ? 1. : 0.))
                throw std::invalid_argument("UCCSD: expected integer occupied-first orbitals");
        }
    }
    // A fully polarized determinant can still have spin-flip excitations.
    // EOM needs its Fock and ERI blocks even when T1 and T2 vanish.
    trivial = (na == 0 || nva == 0) && (nb == 0 || nvb == 0);
    if (solution.no == 0 || solution.nv == 0)
    {
        return;
    }
    const int no = na + nb;
    const int nv = nva + nvb;
    const auto No = static_cast<std::size_t>(no);
    const auto Nv = static_cast<std::size_t>(nv);

    // Use the physical Fock at the accepted density. A converged DIIS
    // extrapolate can have different eigenvalues even for the identical
    // occupied projector.
    const auto ha = mo_hcore(ints.Hcore, Ca, n_mo);
    const auto hb = mo_hcore(ints.Hcore, Cb, n_mo);
    if (fit)
    {
        const auto transform = [&](const RealMatrix& c) {
            if (ints.spherical())
                return fitted_mo(xt::linalg::dot(ints.c2s, c), *fit);
            return fitted_mo(c, *fit);
        };
        const std::array factors{transform(Ca), transform(Cb)};
        const FittedIntegrals g(factors, na, nb, n_mo);
        build_fock(g, ha, hb, solution);
        occupied_blocks(g, solution);
        fitted_.emplace(factors, solution);
    }
    else
    {
        const SpinOrbitalIntegrals g(ints.ERI, Ca, Cb, na, nb);
        build_fock(g, ha, hb, solution);
        occupied_blocks(g, solution);
        virtual_block(g, solution);
    }
    excitations = spin_conserving_excitations(solution, ladders);
    for (int k = 0; k < history; ++k)
    {
        amplitudes[k].resize(excitations.size());
        errors[k].resize(excitations.size());
    }
    solution.t1 = solution.fov;
    solution.t2 = xt::zeros<double>({No, No, Nv, Nv});
    Fvv.resize(solution.fvv.shape());
    Foo.resize(solution.foo.shape());
    Fme.resize(solution.fov.shape());
    Fvv_doubles.resize(solution.fvv.shape());
    Foo_doubles.resize(solution.foo.shape());
    tau.resize(solution.t2.shape());
    tau_h.resize(solution.t2.shape());
    ladder.resize(excitations.size());
    ring.resize(solution.ovov.shape());
    hole_term.resize({Nv, No * Nv});
    particle_term.resize({Nv * Nv, No});
    for (int m = 0; m < no; ++m)
    {
        for (int e = 0; e < nv; ++e)
            sectors[1 + static_cast<int>(m >= na) - static_cast<int>(e >= nva)].pairs.emplace_back(m, e);
    }
    singles_in.resize(sectors[1].pairs.size());
    singles_out.resize(singles_in.size());
    for (int d = 0; d < 3; ++d)
    {
        auto& block = sectors[d];
        const auto& opposite = sectors[2 - d].pairs;
        const auto rows = block.pairs.size();
        const auto cols = opposite.size();
        if (rows == 0 || cols == 0)
            continue;
        block.bare.resize({rows, rows});
        block.dressed.resize({rows, rows});
        block.interaction.resize({rows, cols});
        block.doubles.resize({cols, rows});
        block.singles.resize({cols, rows});
        block.product.resize({cols, rows});
        for (size_t p = 0; p < rows; ++p)
        {
            const auto [m, e] = block.pairs[p];
            for (size_t q = 0; q < rows; ++q)
            {
                const auto [j, b] = block.pairs[q];
                block.bare(p, q) = solution.ovov(m, b, j, e);
            }
            for (size_t q = 0; q < cols; ++q)
            {
                const auto [n, f] = opposite[q];
                block.interaction(p, q) = solution.oovv(m, n, e, f);
            }
        }
    }
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        if (!std::isfinite(d))
            throw std::invalid_argument("UCCSD: nonfinite denominator");
        amplitudes[0][k] = (j < 0 ? solution.fov(i, a) : solution.oovv(i, j, a, b)) / d;
    }

    // Unpack the perturbative guess without storing its zero placeholder error.
    // The first Jacobi update already supplies a valid (T_new, R/D) pair for DIIS.
    mix();
    count = 0;
    energy();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the nesting is the tensor indices of the working equations
void UccsdCycle::update()
{
    if (trivial)
        return;
    const int no = solution.no;
    const int nv = solution.nv;
    const auto& t1 = solution.t1;
    const auto& t2 = solution.t2;
    const auto& oooo = solution.oooo;
    const auto& ooov = solution.ooov;
    const auto& oovv = solution.oovv;
    const auto& ovov = solution.ovov;
    const auto& ovvv = solution.ovvv;
    const auto& vvvv = solution.vvvv;
    const auto& foo = solution.foo;
    const auto& fvv = solution.fvv;
    const auto& fov = solution.fov;
    const auto& eps_so = solution.eps_so;

    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            for (int a = 0; a < nv; ++a)
            {
                for (int b = 0; b < nv; ++b)
                {
                    double v = t1(i, a) * t1(j, b) - t1(i, b) * t1(j, a);
                    tau(i, j, a, b) = t2(i, j, a, b) + v;
                    tau_h(i, j, a, b) = t2(i, j, a, b) + 0.5 * v;
                }
            }
        }
    }
    // ── F intermediates ──────────────────────────────────────────

    for (int a = 0; a < nv; ++a)
    {
        for (int e = 0; e < nv; ++e)
        {
            double s = fvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= 0.5 * fov(m, e) * t1(m, a);
            // Fae += einsum('mf,amef->ae', t1, ovvv.T(1,0,3,2))
            // amef = ovvv(m,a,f,e)
            for (int m = 0; m < no; ++m)
            {
                for (int f = 0; f < nv; ++f)
                    s += t1(m, f) * ovvv(m, a, f, e);
            }
            Fvv(a, e) = s;
        }
    }

    for (int m = 0; m < no; ++m)
    {
        for (int i = 0; i < no; ++i)
        {
            double s = foo(m, i);
            for (int e = 0; e < nv; ++e)
                s += 0.5 * fov(m, e) * t1(i, e);
            for (int n = 0; n < no; ++n)
            {
                for (int e = 0; e < nv; ++e)
                    s += t1(n, e) * ooov(m, n, i, e);
            }
            Foo(m, i) = s;
        }
    }

    // In Fvv, reversing the virtual pair of both antisymmetric tensors
    // cancels the two signs and makes (mnf,a) and (mnf,e) contiguous.
    // Foo contracts their existing (m,nef) and (i,nef) rows.
    const int ov = no * nv;
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, nv, no * ov, -0.5, tau_h.data(), nv, oovv.data(), nv, 1.,
                Fvv.data(), nv);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, no, nv * ov, 0.5, oovv.data(), nv * ov, tau_h.data(),
                nv * ov, 1., Foo.data(), no);
    // Only spin-preserving singles enter Fme.
    const auto& neutral = sectors[1];
    const auto nph = static_cast<int>(neutral.pairs.size());
    for (int p = 0; p < nph; ++p)
    {
        const auto [i, a] = neutral.pairs[p];
        singles_in[p] = t1(i, a);
        singles_out[p] = fov(i, a);
    }
    cblas_dgemv(CblasRowMajor, CblasNoTrans, nph, nph, 1., neutral.interaction.data(), nph, singles_in.data(), 1, 1.,
                singles_out.data(), 1);
    Fme.fill(0.);
    for (int p = 0; p < nph; ++p)
    {
        const auto [i, a] = neutral.pairs[p];
        Fme(i, a) = singles_out[p];
    }

    // ── W intermediates ──────────────────────────────────────────

    if (fitted_)
    {
        // The half-dressed tau is dead after the Fock contractions.
        // Gather the independent entries before the residual reuses its storage.
        fitted_->ladders(solution, tau, tau_h);
        for (size_t k = 0; k < excitations.size(); ++k)
        {
            const auto& x = excitations[k];
            if (x.j >= 0)
                ladder[k] = tau_h(x.i, x.j, x.a, x.b);
        }
    }
    // Both ladders conserve pair spin. Summing one orientation cancels
    // each 1/2 from a contracted antisymmetric pair. For O hole and V
    // particle pairs this costs O(OV(O+V)) for the matrix products.
    for (auto& block : ladders)
    {
        const int o = static_cast<int>(block.holes.size());
        const int v = static_cast<int>(block.particles.size());
        if (fitted_ || o == 0 || v == 0)
            continue;
        auto& packed = block.tau;
        auto& Wmnij = block.Wmnij;
        auto& Wabef = block.Wabef;
        for (int x = 0; x < o; ++x)
        {
            const auto [m, n] = block.holes[x];
            for (int y = 0; y < v; ++y)
            {
                const auto [a, b] = block.particles[y];
                packed(x, y) = tau(m, n, a, b);
            }
            for (int y = 0; y < o; ++y)
            {
                const auto [i, j] = block.holes[y];
                double s = oooo(m, n, i, j);
                for (int e = 0; e < nv; ++e)
                {
                    s += t1(j, e) * ooov(m, n, i, e);
                    s -= t1(i, e) * ooov(m, n, j, e);
                }
                Wmnij(x, y) = s;
            }
        }
        for (int x = 0; x < v; ++x)
        {
            const auto [a, b] = block.particles[x];
            for (int y = 0; y < v; ++y)
            {
                const auto [e, f] = block.particles[y];
                double s = vvvv(a, b, e, f);
                for (int m = 0; m < no; ++m)
                {
                    s -= t1(m, b) * ovvv(m, a, f, e);
                    s += t1(m, a) * ovvv(m, b, f, e);
                }
                Wabef(x, y) = s;
            }
        }

        // Each ladder contributes half of tau * <oo||vv>^T * tau.
        // Add it once through the smaller square intermediate.
        const auto* g = block.integrals.data();
        if (o < v)
        {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, o, v, 1., g, v, packed.data(), v, 1., Wmnij.data(),
                        o);
        }
        else
        {
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, v, v, o, 1., packed.data(), v, g, v, 1., Wabef.data(),
                        v);
        }
        auto* result = ladder.data() + block.offset;
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, o, v, o, 1., Wmnij.data(), o, packed.data(), v, 0., result,
                    v);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, o, v, v, 1., packed.data(), v, Wabef.data(), v, 1., result,
                    v);
    }

    // W[me,jb] conserves spin transfer. Contract the two terms linear
    // in T1 for a fixed m, then gather only the allowed (e,j,b) entries.
    // The row counters follow the same (m,e) order as the pair lists.
    std::array<size_t, 3> row{};
    for (int m = 0; m < no; ++m)
    {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, ov, no, 1., t1.data(), nv, &ooov(m, 0, 0, 0), ov, 0.,
                    hole_term.data(), ov);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv * nv, no, nv, 1., &ovvv(m, 0, 0, 0), nv, t1.data(), nv,
                    0., particle_term.data(), no);
        for (int d = 0; d < 3; ++d)
        {
            auto& block = sectors[d];
            if (sectors[2 - d].pairs.empty())
                continue;
            auto& p = row[d];
            while (p < block.pairs.size() && block.pairs[p].first == m)
            {
                const int e = block.pairs[p].second;
                for (size_t q = 0; q < block.pairs.size(); ++q)
                {
                    const auto [j, b] = block.pairs[q];
                    block.dressed(p, q) = hole_term(b, j * nv + e) + particle_term(b * nv + e, j) - block.bare(p, q);
                }
                ++p;
            }
        }
    }

    // For r pairs of transfer d and c of -d, G[me,nf] is r x c.
    // T[ia,me] = t_im^ae and S[ia,me] = t_i^e t_m^a are c x r.
    // Pair exchange leaves both unchanged, so W += G (T/2 - S).
    // R = T W + S V costs O(c r^2) per sector, V[me,jb] = <mb||je>.
    for (int d = 0; d < 3; ++d)
    {
        auto& block = sectors[d];
        const auto& opposite = sectors[2 - d].pairs;
        const int r = static_cast<int>(block.pairs.size());
        const int c = static_cast<int>(opposite.size());
        if (r == 0 || c == 0)
            continue;
        for (int p = 0; p < c; ++p)
        {
            const auto [i, a] = opposite[p];
            for (int q = 0; q < r; ++q)
            {
                const auto [m, e] = block.pairs[q];
                const double t = t2(i, m, a, e);
                const double s = t1(i, e) * t1(m, a);
                block.doubles(p, q) = t;
                block.singles(p, q) = s;
                block.product(p, q) = 0.5 * t - s;
            }
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, r, c, 1., block.interaction.data(), c,
                    block.product.data(), r, 1., block.dressed.data(), r);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c, r, r, 1., block.doubles.data(), r,
                    block.dressed.data(), r, 0., block.product.data(), r);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, c, r, r, 1., block.singles.data(), r, block.bare.data(),
                    r, 1., block.product.data(), r);
        for (int p = 0; p < c; ++p)
        {
            const auto [i, a] = opposite[p];
            for (int q = 0; q < r; ++q)
            {
                const auto [j, b] = block.pairs[q];
                ring(i, a, j, b) = block.product(p, q);
            }
        }
    }
    for (int a = 0; a < nv; ++a)
        Fvv(a, a) -= eps_so[no + a];
    for (int i = 0; i < no; ++i)
        Foo(i, i) -= eps_so[static_cast<std::size_t>(i)];

    // Singles use F unchanged. Dress it once for all doubles, reducing
    // the extra contractions from O(no^3 nv^3) to O(no nv (no + nv)).
    std::copy_n(Fvv.data(), Fvv.size(), Fvv_doubles.data());
    std::copy_n(Foo.data(), Foo.size(), Foo_doubles.data());
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, nv, no, -0.5, t1.data(), nv, Fme.data(), nv, 1.,
                Fvv_doubles.data(), nv);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, no, no, nv, 0.5, Fme.data(), nv, t1.data(), nv, 1.,
                Foo_doubles.data(), no);

    // Gauss–Stanton Table III: batch the fifth-order residual terms by
    // spectator hole. Reuse the half-dressed tau and ring scratch. Exchanging
    // the holes of t2 changes the sign of the ovvv term in the singles.
    const int vv = nv * nv;
    auto& singles = particle_term; // first nv rows, indexed (a,i)
    auto& doubles = tau_h;
    std::fill_n(singles.data(), ov, 0.);
    for (int m = 0; m < no; ++m)
    {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv, no, vv, 0.5, &ovvv(m, 0, 0, 0), vv, &t2(m, 0, 0, 0),
                    vv, 1., singles.data(), no);

        // P(ij) [ t_j^e <me||ab> - F_nj t_mn^ab ] with m = i.
        auto* slice = &doubles(m, 0, 0, 0);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, no, vv, nv, 1., t1.data(), nv, &ovvv(m, 0, 0, 0), vv, 0.,
                    slice, vv);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, no, vv, no, -1., Foo_doubles.data(), no, &t2(m, 0, 0, 0),
                    vv, 1., slice, vv);
    }
    for (const auto& block : ladders)
    {
        if (block.particles.empty())
        {
            continue;
        }
        for (const auto& [m, n] : block.holes)
        {
            // The two orientations of mn cancel the 1/2 in the singles.
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv, no, nv, -1., &t2(m, n, 0, 0), nv,
                        &ooov(m, n, 0, 0), nv, 1., singles.data(), no);

            // P(ab) [ t_mn^ae F_be + <mn||ia> t_i^b ]. Add it to just
            // the stored orientation so the final P(mn) counts it once.
            auto* pair = hole_term.data();
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, nv, nv, nv, 1., &t2(m, n, 0, 0), nv,
                        Fvv_doubles.data(), nv, 0., pair, nv);
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, nv, nv, no, 1., &ooov(m, n, 0, 0), nv, t1.data(), nv,
                        1., pair, nv);
            for (const auto& [a, b] : block.particles)
            {
                doubles(m, n, a, b) += pair[a * nv + b] - pair[b * nv + a];
            }
        }
    }

    maximum = l2 = 0;
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        double s = 0;
        if (j < 0)
        {
            s = fov(i, a);
            for (int e = 0; e < nv; ++e)
                s += t1(i, e) * Fvv(a, e);
            for (int m = 0; m < no; ++m)
                s -= t1(m, a) * Foo(m, i);
            for (int m = 0; m < no; ++m)
            {
                for (int e = 0; e < nv; ++e)
                    s += t2(i, m, a, e) * Fme(m, e);
            }
            for (int n = 0; n < no; ++n)
            {
                for (int f = 0; f < nv; ++f)
                    s -= t1(n, f) * ovov(n, a, i, f);
            }
            s += singles(a, i);
        }
        else
        {
            s = oovv(i, j, a, b) + ladder[k] + doubles(i, j, a, b) - doubles(j, i, a, b);
            // P(ij)P(ab) ring
            s += ring(i, a, j, b) - ring(j, a, i, b) - ring(i, b, j, a) + ring(j, b, i, a);
        }
        double next = s / d;
        double delta = next - (j < 0 ? t1(i, a) : t2(i, j, a, b));
        amplitudes[count][k] = next;
        errors[count][k] = delta;
        l2 += delta * delta;
        maximum = std::max(maximum, std::abs(delta));
    }
    if (!std::isfinite(l2))
        throw std::runtime_error("UCCSD: nonfinite increment");
    l2 = std::sqrt(l2);
}

void UccsdCycle::mix()
{
    if (trivial)
        return;
    // The singles Jacobian at zero amplitudes is D - V, with positive
    // orbital gaps D and V[ia,me] = <ie||ma>. Two extra Jacobi sweeps
    // give (I + B + B^2) delta, B = D^-1 V, for the proposal only.
    // This accelerates soft singles modes at O((no nv)^2) cost without
    // changing the error vectors used for Pulay weights or convergence.
    if (history > 1)
    {
        const auto& neutral = sectors[1];
        const int nph = static_cast<int>(neutral.pairs.size());
        // Alpha doubles separate the two singles ranges in the history.
        const auto alpha_doubles = ladders[1].offset - neutral.pairs.size();
        const auto index = [&](size_t p) { return p < ladders[0].offset ? p : p + alpha_doubles; };
        for (int p = 0; p < nph; ++p)
            singles_in[p] = errors[count][index(p)];
        for (int sweep = 0; sweep < 2; ++sweep)
        {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, nph, nph, 1., neutral.bare.data(), nph, singles_in.data(), 1, 0.,
                        singles_out.data(), 1);
            for (int p = 0; p < nph; ++p)
            {
                const auto k = index(p);
                singles_in[p] = -singles_out[p] / excitations[k].denominator;
                amplitudes[count][k] += singles_in[p];
            }
        }
    }

    auto drop = [&] {
        std::rotate(amplitudes.begin(), amplitudes.begin() + 1, amplitudes.begin() + count);
        std::rotate(errors.begin(), errors.begin() + 1, errors.begin() + count);
        --count;
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < count; ++j)
                gram[i][j] = gram[i + 1][j + 1];
        }
    };
    for (int i = 0; i <= count; ++i)
    {
        gram[i][count] = gram[count][i] =
            std::inner_product(errors[i].begin(), errors[i].end(), errors[count].begin(), 0.);
    }
    ++count;
    // Same bordered equations as linalg::pulay_coefficients. Call its LAPACK
    // primitive directly with bounded column-major scratch and pivot storage.
    double rhs[depth + 1]{};
    while (count > 1)
    {
        int n = count + 1;
        double matrix[(depth + 1) * (depth + 1)]{};
        int piv[depth + 1];
        for (int i = 0; i < count; ++i)
        {
            for (int j = 0; j < count; ++j)
                matrix[i * n + j] = gram[i][j];
            matrix[i * n + count] = matrix[count * n + i] = -1;
            rhs[i] = 0;
        }
        rhs[count] = -1;
        if (cxxlapack::gesv<int>(n, 1, matrix, n, piv, rhs, n) == 0 &&
            std::all_of(rhs, rhs + count, [](double x) { return std::isfinite(x); }))
            break;
        drop();
    }
    if (count == 1)
        rhs[0] = 1;
    auto& t2 = solution.t2;
    for (size_t k = 0; k < excitations.size(); ++k)
    {
        auto [i, j, a, b, d] = excitations[k];
        double value = 0;
        for (int h = 0; h < count; ++h)
            value += rhs[h] * amplitudes[h][k];
        if (j < 0)
        {
            solution.t1(i, a) = value;
        }
        else
        {
            t2(i, j, a, b) = t2(j, i, b, a) = value;
            t2(j, i, a, b) = t2(i, j, b, a) = -value;
        }
    }
    if (history == 1)
    {
        count = 0;
    }
    else if (count == history)
    {
        drop();
    }
}

void UccsdCycle::energy()
{
    double e = 0;
    const auto& t1 = solution.t1;
    for (auto [i, j, a, b, d] : excitations)
    {
        if (j < 0)
        {
            e += solution.fov(i, a) * t1(i, a);
        }
        else
        {
            e += solution.oovv(i, j, a, b) * (solution.t2(i, j, a, b) + t1(i, a) * t1(j, b) - t1(i, b) * t1(j, a));
        }
    }
    if (!std::isfinite(e))
        throw std::runtime_error("UCCSD: nonfinite energy");
    energy_change = std::abs(e - e_corr);
    e_corr = e;
}
} // namespace ATV::cpu::scf::internal
