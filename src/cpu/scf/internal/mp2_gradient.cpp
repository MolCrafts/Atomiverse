/// @file cpu/scf/internal/mp2_gradient.cpp
/// @brief Closed-shell RMP2 analytic nuclear gradient.
///
/// Algorithm (no frozen orbitals):
///   T₂ → unrelaxed 1-RDM (doo,dvv) + non-separable 2-RDM
///   I-matrix + L_vo Lagrangian → Z-vector on ¹(A+B)
///   contract relaxed densities with skeleton integral derivatives.

#include "atomiverse/cpu/scf/internal/mp2_gradient.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/orbital_hessian.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/internal/spin_orbital_eri.h"
#include "atomiverse/cpu/scf/rys_eri.h"

namespace ATV::cpu::scf::internal
{

namespace
{

/// Closed-shell G[X]_{μν} = Σ_{λσ} X_{λσ} [(μν|λσ) − ½(μλ|νσ)].
RealMatrix g_contraction(const xt::xtensor<double, 4>& eri, const RealMatrix& X)
{
    const int n = static_cast<int>(X.shape()[0]);
    RealMatrix G = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            double acc = 0.0;
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                    acc += X(k, l) * (eri(i, j, k, l) - 0.5 * eri(i, k, j, l));
            }
            G(i, j) = acc;
        }
    }
    return G;
}

} // namespace

xt::xtensor<double, 4> mp2_pair_density(const xt::xtensor<double, 4>& t2, const RealMatrix& Co, const RealMatrix& Cv)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(Co.shape(0));
    const int no = static_cast<int>(Co.shape(1));
    const int nv = static_cast<int>(Cv.shape(1));
    xt::xtensor<double, 4> part = xt::empty<double>({no, n, n, no});
    RealMatrix tmp = xt::empty<double>({n, nv});
    RealMatrix pair = xt::empty<double>({n, n});
    for (int i = 0; i < no; ++i)
    {
        for (int j = 0; j < no; ++j)
        {
            // Cv T_ij Cv^T. BLAS sees the transpose of each row-major T slice.
            gemm('N', 'T', n, nv, nv, 1., Cv.data(), n, &t2(i, j, 0, 0), nv, 0., tmp.data(), n);
            gemm('N', 'T', n, n, nv, 1., tmp.data(), n, Cv.data(), n, 0., pair.data(), n);
            for (int q = 0; q < n; ++q)
            {
                for (int r = 0; r < n; ++r)
                    part(i, q, r, j) = 4 * pair(q, r) - 2 * pair(r, q);
            }
        }
    }
    // Flatten (q,r,j) to transform i, then add the p,q exchange before
    // transforming j. Keep just one full AO tensor.
    xt::xtensor<double, 4> half = xt::empty<double>({n, n, n, no});
    const int width = n * n * no;
    gemm('N', 'T', width, n, no, 1., part.data(), width, Co.data(), n, 0., half.data(), width);
    xt::xtensor<double, 4> gamma = xt::empty<double>({n, n, n, n});
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q <= p; ++q)
        {
            for (int r = 0; r < n; ++r)
            {
                for (int j = 0; j < no; ++j)
                    half(p, q, r, j) += half(q, p, r, j);
            }
            gemm('N', 'N', n, n, no, 1., Co.data(), n, &half(p, q, 0, 0), no, 0., &gamma(p, q, 0, 0), n);
            // A dense contraction counts both orders of the final AO pair.
            for (int r = 0; r < n; ++r)
            {
                for (int s = 0; s <= r; ++s)
                {
                    const double val = 0.5 * (gamma(p, q, r, s) + gamma(p, q, s, r));
                    gamma(p, q, r, s) = gamma(p, q, s, r) = val;
                    gamma(q, p, r, s) = gamma(q, p, s, r) = val;
                }
            }
        }
    }
    return gamma;
}

namespace
{

/// One spin of the reference. Columns [0, nocc) of C are occupied.
struct SpinOrbitals
{
    SpinOrbitals(const SlaterDeterminant& det, SlaterDeterminant::Spin spin)
        : C(det.coefficients(spin)), eps(det.orbital_energies(spin)), nmo(static_cast<int>(C.shape(1))),
          nocc(det.n_electrons(spin)), nvir(nmo - nocc), Co(xt::view(C, xt::all(), xt::range(0, nocc))),
          Cv(xt::view(C, xt::all(), xt::range(nocc, nmo)))
    {
    }

    /// C X Cᵀ
    [[nodiscard]] RealMatrix to_ao(const RealMatrix& X) const
    {
        return xt::linalg::dot(C, xt::linalg::dot(X, xt::transpose(C)));
    }

    RealMatrix C;
    RealVector eps;
    int nmo, nocc, nvir;
    RealMatrix Co, Cv;
};

/// Unrelaxed correlation density factor · (D + Dᵀ) over the MOs.
RealMatrix unrelaxed_density(const RealMatrix& doo, const RealMatrix& dvv, double factor)
{
    const int nocc = static_cast<int>(doo.shape(0));
    const int nvir = static_cast<int>(dvv.shape(0));
    RealMatrix dm1 = xt::zeros<double>({nocc + nvir, nocc + nvir});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
            dm1(i, j) = factor * (doo(i, j) + doo(j, i));
    }
    for (int a = 0; a < nvir; ++a)
    {
        for (int b = 0; b < nvir; ++b)
            dm1(nocc + a, nocc + b) = factor * (dvv(a, b) + dvv(b, a));
    }
    return dm1;
}

/// −Cᵀ I S C
RealMatrix lagrangian_mo(const RealMatrix& Imat, const RealMatrix& S, const RealMatrix& C)
{
    const RealMatrix IS = xt::linalg::dot(Imat, S);
    return -xt::linalg::dot(xt::transpose(C), xt::linalg::dot(IS, C));
}

/// Orbital gradient X_vo = C_vᵀ G C_o + I_ovᵀ − I_vo
RealMatrix rotation_gradient(const SpinOrbitals& o, const RealMatrix& G, const RealMatrix& Imat_mo)
{
    RealMatrix X = xt::linalg::dot(xt::transpose(o.Cv), xt::linalg::dot(G, o.Co));
    for (int a = 0; a < o.nvir; ++a)
    {
        for (int i = 0; i < o.nocc; ++i)
            X(a, i) += Imat_mo(i, o.nocc + a) - Imat_mo(o.nocc + a, i);
    }
    return X;
}

/// Put the Z-vector, from `offset` on, in both occupied–virtual blocks.
void relax_density(const SpinOrbitals& o, const RealVector& z, int offset, RealMatrix& dm1)
{
    for (int a = 0; a < o.nvir; ++a)
    {
        for (int i = 0; i < o.nocc; ++i)
            dm1(o.nocc + a, i) = dm1(i, o.nocc + a) = z(offset + a * o.nocc + i);
    }
}

/// Copy the occupied–virtual block of the Lagrangian to its transpose.
void hermitianize(const SpinOrbitals& o, RealMatrix& Imat_mo)
{
    for (int i = 0; i < o.nocc; ++i)
    {
        for (int a = 0; a < o.nvir; ++a)
            Imat_mo(o.nocc + a, i) = Imat_mo(i, o.nocc + a);
    }
}

/// Energy-weighted correlation density in the AO basis.
RealMatrix weighted_density(const SpinOrbitals& o, const RealMatrix& dm1)
{
    RealMatrix zeta = xt::zeros<double>({o.nmo, o.nmo});
    for (int p = 0; p < o.nmo; ++p)
    {
        for (int q = 0; q < o.nmo; ++q)
        {
            // An occupied–virtual pair takes the occupied energy.
            const bool mixed = (p < o.nocc) != (q < o.nocc);
            const double energy = mixed ? o.eps(std::min(p, q)) : 0.5 * (o.eps(p) + o.eps(q));
            zeta(p, q) = energy * dm1(p, q);
        }
    }
    return o.to_ao(zeta);
}

/// Adds the energy-weighted density of the reference.
void add_reference_weighted(const SpinOrbitals& o, double occupation, RealMatrix& W)
{
    const int n = static_cast<int>(W.shape(0));
    for (int i = 0; i < o.nocc; ++i)
    {
        for (int mu = 0; mu < n; ++mu)
        {
            for (int nu = 0; nu < n; ++nu)
                W(mu, nu) += occupation * o.eps(i) * o.C(mu, i) * o.C(nu, i);
        }
    }
}

/// Adds the one-electron and overlap terms of nuclear coordinate (A, d).
void add_one_electron(const IntegralDerivPack& derivatives, int A, int d, const RealMatrix& im1,
                      const RealMatrix& density, const RealMatrix& zeta, const RealMatrix& vhf_s1occ, double& de)
{
    // dS and dH are full derivatives, bra and ket.
    const RealMatrix dS = xt::view(derivatives.dS, A, d, xt::all(), xt::all());
    const RealMatrix dH =
        xt::view(derivatives.dT, A, d, xt::all(), xt::all()) + xt::view(derivatives.dV, A, d, xt::all(), xt::all());
    de += xt::sum(dS * im1)();
    de += xt::sum(dH * xt::transpose(density))();
    de -= xt::sum(dS * zeta)();
    de -= xt::sum(dS * vhf_s1occ)();
}

/// Unrelaxed 1-RDM blocks of closed-shell amplitudes.
struct CorrelationBlocks
{
    RealMatrix oo, vv;
};

CorrelationBlocks restricted_correlation(const xt::xtensor<double, 4>& t2)
{
    const int nocc = static_cast<int>(t2.shape(0));
    const int nvir = static_cast<int>(t2.shape(2));
    RealMatrix doo = xt::zeros<double>({nocc, nocc});
    RealMatrix dvv = xt::zeros<double>({nvir, nvir});
    for (int i = 0; i < nocc; ++i)
    {
        // dm1occ(p,q) += Σ_ab [2 t[i,p,a,b] t[i,q,a,b] − t[i,p,a,b] t[i,q,b,a]]
        for (int p = 0; p < nocc; ++p)
        {
            for (int q = 0; q < nocc; ++q)
            {
                double s2 = 0.0;
                double sx = 0.0;
                for (int a = 0; a < nvir; ++a)
                {
                    for (int b = 0; b < nvir; ++b)
                    {
                        s2 += t2(i, p, a, b) * t2(i, q, a, b);
                        sx += t2(i, p, a, b) * t2(i, q, b, a);
                    }
                }
                doo(p, q) += 2.0 * s2 - sx;
            }
        }
        // dm1vir: einsum('jca,jcb->ba') → out(b,a) += t[i,j,c,a] t[i,j,c,b]
        for (int a = 0; a < nvir; ++a)
        {
            for (int b = 0; b < nvir; ++b)
            {
                double s2 = 0.0;
                double sx = 0.0;
                for (int j = 0; j < nocc; ++j)
                {
                    for (int c = 0; c < nvir; ++c)
                    {
                        s2 += t2(i, j, c, a) * t2(i, j, c, b);
                        sx += t2(i, j, c, a) * t2(i, j, b, c);
                    }
                }
                dvv(b, a) += 2.0 * s2 - sx;
            }
        }
    }
    doo = -doo;
    return {std::move(doo), std::move(dvv)};
}

/// First-index integral derivatives: adds the non-separable 2-RDM part to `de`
/// and returns the reference Fock skeletons [atom, axis, μ, ν].
xt::xtensor<double, 4> restricted_skeletons(const IntegralView& pack, const xt::xtensor<double, 4>& Gamma,
                                            const RealMatrix& P_hf, xt::xtensor<double, 2>& de)
{
    const int n = static_cast<int>(P_hf.shape(0));
    const int natm = static_cast<int>(de.shape(0));
    xt::xtensor<double, 4> vhf1 = xt::zeros<double>({natm, 3, n, n});
    const ShellBlockPairList bpl{pack, /*thr=*/1e-14};
    // A first-centre derivative needs each orientation of the bra.
    std::vector<std::vector<std::pair<int, int>>> bras(natm);
    for (const auto& pair : bpl.pairs)
    {
        const auto add = [&](int i, int j) {
            const int atom = pack.shell_atom[bpl.blocks[i].ao_start];
            bras[atom].emplace_back(i, j);
        };
        add(pair.si, pair.sj);
        if (pair.si != pair.sj)
            add(pair.sj, pair.si);
    }
    // Each atom owns one independent derivative slice of de and vhf1.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int A = 0; A < natm; ++A)
    {
        std::vector<double> deriv;
        // Derivatives on p preserve r,s symmetry. Evaluate one ket block
        // per pair but contract both orders for unlike blocks.
        auto accumulate = [&](int p, int q, int r, int s, int ao, int stride) {
            for (int ax = 0; ax < 3; ++ax)
            {
                // The integral derivative has the opposite sign to d/dA.
                const double der = -deriv[ax * stride + ao];
                de(A, ax) -= 2 * der * Gamma(p, q, r, s);
                vhf1(A, ax, r, s) += der * P_hf(p, q);
                vhf1(A, ax, r, q) -= 0.5 * der * P_hf(p, s);
                vhf1(A, ax, p, q) += der * P_hf(r, s);
                vhf1(A, ax, p, s) -= 0.5 * der * P_hf(q, r);
            }
        };
        for (const auto& [bi, bj] : bras[A])
        {
            const auto& BA = bpl.blocks[bi];
            const auto& BB = bpl.blocks[bj];
            for (const auto& ket : bpl.pairs)
            {
                const auto& BC = bpl.blocks[ket.si];
                const auto& BD = bpl.blocks[ket.sj];
                const int na = BA.n_cart;
                const int nb = BB.n_cart;
                const int nc = BC.n_cart;
                const int nd = BD.n_cart;
                const int block_n = na * nb * nc * nd;
                deriv.assign(std::size_t{3} * block_n, 0.);
                native::rys_eri_block_deriv(BA, BB, BC, BD,
                                            /*deriv_center=*/0, deriv.data());
                for (int ia = 0; ia < na; ++ia)
                {
                    const int p = BA.ao_start + ia;
                    for (int ib = 0; ib < nb; ++ib)
                    {
                        const int q = BB.ao_start + ib;
                        for (int ic = 0; ic < nc; ++ic)
                        {
                            const int r = BC.ao_start + ic;
                            for (int id = 0; id < nd; ++id)
                            {
                                const int s = BD.ao_start + id;
                                const int ao = ((ia * nb + ib) * nc + ic) * nd + id;
                                accumulate(p, q, r, s, ao, block_n);
                                if (ket.si != ket.sj)
                                    accumulate(p, q, s, r, ao, block_n);
                            }
                        }
                    }
                }
            }
        }
    }
    return vhf1;
}

} // namespace

GradientResult mp2_analytic_forces(const Frame& frame, const internal::IntegralView& pack, const SlaterDeterminant& det,
                                   double e_scf_ha, double e_corr_ha)
{
    if (!det.restricted())
        throw std::invalid_argument("mp2_analytic_forces: closed-shell RHF reference required");
    if (pack.ERI.size() == 0)
        throw std::invalid_argument("mp2_analytic_forces: dense ERI required (compute_eri=true)");
    if (pack.spherical())
    {
        throw std::invalid_argument("mp2_analytic_forces: spherical-convention packs are not "
                                    "supported in this link — use a Cartesian basis (STO-3G / Pople)");
    }

    const SpinOrbitals o(det, SlaterDeterminant::Spin::alpha);
    const auto& eps = o.eps;
    const int n = static_cast<int>(o.C.shape(0));
    const int nocc = o.nocc;
    const int nvir = o.nvir;
    const int natm = frame.nlocal();
    if (nvir <= 0)
        throw std::invalid_argument("mp2_analytic_forces: no virtual orbitals (n_virt=0)");
    if (n != pack.n_basis)
        throw std::invalid_argument("mp2_analytic_forces: AO dimension mismatch between det and pack");

    const xt::xtensor<double, 4>& eri = pack.ERI;

    // t2[i,j,a,b] = (ia|jb) / (ε_i + ε_j − ε_a − ε_b)
    const xt::xtensor<double, 4> ovov = ao2mo_ovov(eri, o.C, nocc, o.nmo);
    xt::xtensor<double, 4> t2 = xt::zeros<double>({nocc, nocc, nvir, nvir});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            for (int a = 0; a < nvir; ++a)
            {
                for (int b = 0; b < nvir; ++b)
                {
                    const double denom = mp_denominator(eps(i), eps(j), eps(nocc + a), eps(nocc + b));
                    t2(i, j, a, b) = ovov(i, a, j, b) / denom;
                }
            }
        }
    }

    const CorrelationBlocks blocks = restricted_correlation(t2);
    const auto Gamma = mp2_pair_density(t2, o.Co, o.Cv);

    // Each row-major (alpha,rs) ERI panel is (rs,alpha) to BLAS.
    RealMatrix Imat = xt::zeros<double>({n, n});
    for (int p = 0; p < n; ++p)
    {
        linalg::internal::gemm('T', 'N', n, n, n * n, 1., &eri(p, 0, 0, 0), n * n, &Gamma(p, 0, 0, 0), n * n, 1.,
                               Imat.data(), n);
    }
    xt::xtensor<double, 2> de = xt::zeros<double>({natm, 3});
    const RealMatrix P_hf = det.density_total();

    const xt::xtensor<double, 4> vhf1 = restricted_skeletons(pack, Gamma, P_hf, de);
    const IntegralDerivPack dpack{pack};

    RealMatrix dm1mo = unrelaxed_density(blocks.oo, blocks.vv, 1.0);
    RealMatrix Imat_mo = lagrangian_mo(Imat, pack.S, o.C);
    const RealMatrix vhf = g_contraction(eri, o.to_ao(dm1mo)) * 2.0;
    const RealMatrix Xvo = rotation_gradient(o, vhf, Imat_mo);

    // Z-vector: ¹(A+B) Z = −Xvo
    const OrbitalHessian oh{det, eri};
    RealVector rhs = xt::zeros<double>({static_cast<std::size_t>(nocc) * nvir});
    for (int a = 0; a < nvir; ++a)
    {
        for (int i = 0; i < nocc; ++i)
            rhs(a * nocc + i) = -Xvo(a, i);
    }
    const RealVector zvec = xt::linalg::solve(oh.dense_plus(Channel::singlet), rhs);
    relax_density(o, zvec, 0, dm1mo);
    hermitianize(o, Imat_mo);
    const RealMatrix im1 = o.to_ao(Imat_mo);
    RealMatrix zeta = weighted_density(o, dm1mo);
    RealMatrix W_hf = xt::zeros<double>({n, n});
    add_reference_weighted(o, 2.0, W_hf);
    zeta += W_hf;

    const RealMatrix dm1_ao = o.to_ao(dm1mo);
    const RealMatrix P_occ = xt::linalg::dot(o.Co, xt::transpose(o.Co));
    const RealMatrix dm1_sym = dm1_ao + xt::transpose(dm1_ao);
    const RealMatrix g_dm1 = g_contraction(eri, dm1_sym);
    const RealMatrix vhf_s1occ = xt::linalg::dot(P_occ, xt::linalg::dot(g_dm1, P_occ));
    const RealMatrix dm1p = P_hf + dm1_ao * 2.0;
    const RealMatrix dm1_tot = P_hf + dm1_ao;

    for (int A = 0; A < natm; ++A)
    {
        for (int d = 0; d < 3; ++d)
        {
            add_one_electron(dpack, A, d, im1, dm1_tot, zeta, vhf_s1occ, de(A, d));
            const RealMatrix v1 = xt::view(vhf1, A, d, xt::all(), xt::all());
            de(A, d) -= xt::sum(v1 * dm1p)();
            de(A, d) += dpack.dV_nuc(A, d);
        }
    }

    return GradientResult{FromHartreeBohr{}, de, e_scf_ha + e_corr_ha};
}

namespace
{

/// Four-index AO→MO transform with independent coefficient blocks (chemist
/// (C0 C1 | C2 C3)). Same pattern as mp2.cpp ao2mo_mixed_.
xt::xtensor<double, 4> ao2mo_mixed(const xt::xtensor<double, 4>& eri_ao, const xt::xtensor<double, 2>& C0,
                                   const xt::xtensor<double, 2>& C1, const xt::xtensor<double, 2>& C2,
                                   const xt::xtensor<double, 2>& C3)
{
    xt::xtensor<double, 4> cur = eri_ao;
    const xt::xtensor<double, 2>* Cs[4] = {&C3, &C2, &C1, &C0};
    for (auto& C : Cs)
    {
        const auto sh = cur.shape();
        auto flat = xt::reshape_view(cur, {sh[0] * sh[1] * sh[2], sh[3]});
        xt::xtensor<double, 2> h = xt::linalg::dot(flat, *C);
        xt::xtensor<double, 4> next = xt::reshape_view(h, {sh[0], sh[1], sh[2], C->shape()[1]});
        cur = xt::transpose(next, {3, 0, 1, 2});
    }
    return cur;
}

void require_negative(double denominator, const char* label)
{
    if (denominator >= 0.0)
    {
        throw std::invalid_argument(std::string("ump2_analytic_forces: non-negative ") + label +
                                    " orbital-energy denominator");
    }
}

/// Unrestricted Coulomb+exchange: G^σ = J[Pα+Pβ] − K[P^σ].
void g_uhf(const xt::xtensor<double, 4>& eri, const RealMatrix& Pa, const RealMatrix& Pb, RealMatrix& Ga,
           RealMatrix& Gb)
{
    const int n = static_cast<int>(Pa.shape()[0]);
    RealMatrix J = xt::zeros<double>({n, n});
    RealMatrix Ka = xt::zeros<double>({n, n});
    RealMatrix Kb = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            double jv = 0.0;
            double ka = 0.0;
            double kb = 0.0;
            for (int k = 0; k < n; ++k)
            {
                for (int l = 0; l < n; ++l)
                {
                    jv += eri(i, j, k, l) * (Pa(k, l) + Pb(k, l));
                    ka += eri(i, k, j, l) * Pa(k, l);
                    kb += eri(i, k, j, l) * Pb(k, l);
                }
            }
            J(i, j) = jv;
            Ka(i, j) = ka;
            Kb(i, j) = kb;
        }
    }
    Ga = J - Ka;
    Gb = J - Kb;
}

/// t2[i,j,a,b] = (ia|jb) − (ib|ja) over the orbital-energy denominator. Empty
/// without electrons of this spin.
xt::xtensor<double, 4> same_spin_amplitudes(const xt::xtensor<double, 4>& eri, const SpinOrbitals& o, const char* label)
{
    xt::xtensor<double, 4> t2 = xt::zeros<double>({o.nocc, o.nocc, o.nvir, o.nvir});
    if (o.nocc == 0)
        return t2;
    const xt::xtensor<double, 4> ovov = ao2mo_mixed(eri, o.Co, o.Cv, o.Co, o.Cv);
    for (int i = 0; i < o.nocc; ++i)
    {
        for (int j = 0; j < o.nocc; ++j)
        {
            for (int a = 0; a < o.nvir; ++a)
            {
                for (int b = 0; b < o.nvir; ++b)
                {
                    const double denom = o.eps(i) + o.eps(j) - o.eps(o.nocc + a) - o.eps(o.nocc + b);
                    require_negative(denom, label);
                    t2(i, j, a, b) = (ovov(i, a, j, b) - ovov(i, b, j, a)) / denom;
                }
            }
        }
    }
    return t2;
}

/// t2[i,j,a,b] = (ia|jb) over the denominator, with i, a of α and j, b of β.
xt::xtensor<double, 4> opposite_spin_amplitudes(const xt::xtensor<double, 4>& eri, const SpinOrbitals& alpha,
                                                const SpinOrbitals& beta)
{
    xt::xtensor<double, 4> t2 = xt::zeros<double>({alpha.nocc, beta.nocc, alpha.nvir, beta.nvir});
    if (alpha.nocc == 0 || beta.nocc == 0)
        return t2;
    const xt::xtensor<double, 4> ovov = ao2mo_mixed(eri, alpha.Co, alpha.Cv, beta.Co, beta.Cv);
    for (int i = 0; i < alpha.nocc; ++i)
    {
        for (int j = 0; j < beta.nocc; ++j)
        {
            for (int a = 0; a < alpha.nvir; ++a)
            {
                for (int b = 0; b < beta.nvir; ++b)
                {
                    const double denom =
                        alpha.eps(i) + beta.eps(j) - alpha.eps(alpha.nocc + a) - beta.eps(beta.nocc + b);
                    require_negative(denom, "αβ");
                    t2(i, j, a, b) = ovov(i, a, j, b) / denom;
                }
            }
        }
    }
    return t2;
}

/// Σ_mef t(i,m,e,f) t(j,m,e,f)
double occupied_overlap(const xt::xtensor<double, 4>& t, int i, int j)
{
    double s = 0.0;
    for (std::size_t m = 0; m < t.shape(1); ++m)
    {
        for (std::size_t e = 0; e < t.shape(2); ++e)
        {
            for (std::size_t f = 0; f < t.shape(3); ++f)
                s += t(i, m, e, f) * t(j, m, e, f);
        }
    }
    return s;
}

/// Σ_mne t(m,n,a,e) t(m,n,b,e)
double virtual_overlap(const xt::xtensor<double, 4>& t, int a, int b)
{
    double s = 0.0;
    for (std::size_t m = 0; m < t.shape(0); ++m)
    {
        for (std::size_t n = 0; n < t.shape(1); ++n)
        {
            for (std::size_t e = 0; e < t.shape(3); ++e)
                s += t(m, n, a, e) * t(m, n, b, e);
        }
    }
    return s;
}

/// Unrelaxed 1-RDM blocks of one spin: D_oo = −½ t_ss t_ss − t_os t_os and
/// D_vv = ½ t_ss t_ss + t_os t_os. `by_occupied` and `by_virtual` are the
/// opposite-spin amplitudes with this spin first in that index pair.
CorrelationBlocks spin_correlation(const xt::xtensor<double, 4>& same, const xt::xtensor<double, 4>& by_occupied,
                                   const xt::xtensor<double, 4>& by_virtual)
{
    const int nocc = static_cast<int>(same.shape(0));
    const int nvir = static_cast<int>(same.shape(2));
    RealMatrix oo = xt::zeros<double>({nocc, nocc});
    RealMatrix vv = xt::zeros<double>({nvir, nvir});
    for (int i = 0; i < nocc; ++i)
    {
        for (int j = 0; j < nocc; ++j)
        {
            oo(i, j) -= 0.5 * occupied_overlap(same, i, j);
            oo(i, j) -= occupied_overlap(by_occupied, i, j);
        }
    }
    for (int a = 0; a < nvir; ++a)
    {
        for (int b = 0; b < nvir; ++b)
        {
            vv(b, a) += 0.5 * virtual_overlap(same, a, b);
            vv(b, a) += virtual_overlap(by_virtual, a, b);
        }
    }
    return {std::move(oo), std::move(vv)};
}

/// part[i,u,v,j] = Σ_ab t2[i,j,a,b] C1[u,a] C2[v,b]
xt::xtensor<double, 4> virtuals_to_ao(const xt::xtensor<double, 4>& t2, const RealMatrix& C1, const RealMatrix& C2)
{
    const int n = static_cast<int>(C1.shape(0));
    const int no1 = static_cast<int>(t2.shape(0));
    const int no2 = static_cast<int>(t2.shape(1));
    xt::xtensor<double, 4> part = xt::zeros<double>({no1, n, n, no2});
    for (int i = 0; i < no1; ++i)
    {
        for (int j = 0; j < no2; ++j)
        {
            for (int u = 0; u < n; ++u)
            {
                for (int v = 0; v < n; ++v)
                {
                    double s = 0.0;
                    for (std::size_t a = 0; a < t2.shape(2); ++a)
                    {
                        for (std::size_t b = 0; b < t2.shape(3); ++b)
                            s += t2(i, j, a, b) * C1(u, a) * C2(v, b);
                    }
                    part(i, u, v, j) = s;
                }
            }
        }
    }
    return part;
}

/// Adds Σ_ij (C1[p,i] part[i,q,r,j] + C1[q,i] part[i,p,r,j]) C2[s,j] to Γ[p,q,r,s].
void add_bra_symmetric(const RealMatrix& C1, const xt::xtensor<double, 4>& part, const RealMatrix& C2,
                       xt::xtensor<double, 4>& Gamma)
{
    const int n = static_cast<int>(C1.shape(0));
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            for (int r = 0; r < n; ++r)
            {
                for (int s = 0; s < n; ++s)
                {
                    double acc = Gamma(p, q, r, s);
                    for (std::size_t i = 0; i < part.shape(0); ++i)
                    {
                        for (std::size_t j = 0; j < part.shape(3); ++j)
                        {
                            acc += C1(p, i) * part(i, q, r, j) * C2(s, j);
                            acc += C1(q, i) * part(i, p, r, j) * C2(s, j);
                        }
                    }
                    Gamma(p, q, r, s) = acc;
                }
            }
        }
    }
}

/// Adds Σ_ij C1[p,i] (part[i,q,r,j] C2[s,j] + part[i,q,s,j] C2[r,j]) to Γ[s,r,p,q].
void add_ket_symmetric(const RealMatrix& C1, const xt::xtensor<double, 4>& part, const RealMatrix& C2,
                       xt::xtensor<double, 4>& Gamma)
{
    const int n = static_cast<int>(C1.shape(0));
    for (int p = 0; p < n; ++p)
    {
        for (int q = 0; q < n; ++q)
        {
            for (int r = 0; r < n; ++r)
            {
                for (int s = 0; s < n; ++s)
                {
                    double acc = 0.0;
                    for (std::size_t i = 0; i < part.shape(0); ++i)
                    {
                        for (std::size_t j = 0; j < part.shape(3); ++j)
                        {
                            acc += C1(p, i) * part(i, q, r, j) * C2(s, j);
                            acc += C1(p, i) * part(i, q, s, j) * C2(r, j);
                        }
                    }
                    Gamma(s, r, p, q) += acc;
                }
            }
        }
    }
}

/// ½ (Γ[p,q,r,s] + Γ[p,q,s,r])
void symmetrize_ket(xt::xtensor<double, 4>& Gamma)
{
    const std::size_t n = Gamma.shape(0);
    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s <= r; ++s)
                    Gamma(p, q, r, s) = Gamma(p, q, s, r) = 0.5 * (Gamma(p, q, r, s) + Gamma(p, q, s, r));
            }
        }
    }
}

/// Non-separable AO 2-RDMs of both spins and their I[μ,ν] = Σ (p μ|r s) Γ[p,ν,r,s].
struct PairDensities
{
    PairDensities(const xt::xtensor<double, 4>& eri, const SpinOrbitals& a, const SpinOrbitals& b,
                  const xt::xtensor<double, 4>& t2aa, const xt::xtensor<double, 4>& t2bb,
                  const xt::xtensor<double, 4>& t2ab);

    xt::xtensor<double, 4> alpha, beta;
    RealMatrix I_alpha, I_beta;
};

PairDensities::PairDensities(const xt::xtensor<double, 4>& eri, const SpinOrbitals& a, const SpinOrbitals& b,
                             const xt::xtensor<double, 4>& t2aa, const xt::xtensor<double, 4>& t2bb,
                             const xt::xtensor<double, 4>& t2ab)
    : alpha(xt::zeros<double>(eri.shape())), beta(alpha), I_alpha(xt::zeros<double>({eri.shape(0), eri.shape(0)})),
      I_beta(I_alpha)
{
    const auto same_spin = [](const xt::xtensor<double, 4>& t2, const SpinOrbitals& o) {
        const xt::xtensor<double, 4> part = virtuals_to_ao(t2, o.Cv, o.Cv);
        return xt::xtensor<double, 4>(0.5 * (part - xt::transpose(part, {0, 2, 1, 3})));
    };
    const xt::xtensor<double, 4> part_ab = virtuals_to_ao(t2ab, a.Cv, b.Cv);
    add_bra_symmetric(a.Co, same_spin(t2aa, a), a.Co, alpha);
    add_bra_symmetric(a.Co, part_ab, b.Co, alpha);
    symmetrize_ket(alpha);
    add_bra_symmetric(b.Co, same_spin(t2bb, b), b.Co, beta);
    add_ket_symmetric(a.Co, part_ab, b.Co, beta);
    symmetrize_ket(beta);

    const std::size_t n = eri.shape(0);
    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t mu = 0; mu < n; ++mu)
        {
            for (std::size_t nu = 0; nu < n; ++nu)
            {
                double aa = 0.0;
                double bb = 0.0;
                for (std::size_t r = 0; r < n; ++r)
                {
                    for (std::size_t s = 0; s < n; ++s)
                    {
                        aa += eri(p, mu, r, s) * alpha(p, nu, r, s);
                        bb += eri(p, mu, r, s) * beta(p, nu, r, s);
                    }
                }
                I_alpha(mu, nu) += aa;
                I_beta(mu, nu) += bb;
            }
        }
    }
}

/// As `restricted_skeletons`, for two spins: [atom, spin, axis, μ, ν].
xt::xtensor<double, 5> unrestricted_skeletons(const IntegralView& pack, const PairDensities& Gamma,
                                              const RealMatrix& P_a, const RealMatrix& P_b, xt::xtensor<double, 2>& de)
{
    const RealMatrix P = P_a + P_b;
    const int n = static_cast<int>(P.shape(0));
    const int natm = static_cast<int>(de.shape(0));
    xt::xtensor<double, 5> vhf1 = xt::zeros<double>({natm, 2, 3, n, n});
    std::vector<double> deriv;
    const auto accumulate = [&](int A, int p, int q, int r, int s, std::size_t ao, std::size_t stride) {
        for (int ax = 0; ax < 3; ++ax)
        {
            // The integral derivative has the opposite sign to d/dA.
            const double der = -deriv[ax * stride + ao];
            de(A, ax) -= 2.0 * der * Gamma.alpha(p, q, r, s);
            de(A, ax) -= 2.0 * der * Gamma.beta(p, q, r, s);
            // J from the total density, −K from the density of the spin.
            vhf1(A, 0, ax, r, s) += der * P(p, q);
            vhf1(A, 1, ax, r, s) += der * P(p, q);
            vhf1(A, 0, ax, r, q) -= der * P_a(p, s);
            vhf1(A, 1, ax, r, q) -= der * P_b(p, s);
            vhf1(A, 0, ax, p, q) += der * P(r, s);
            vhf1(A, 1, ax, p, q) += der * P(r, s);
            vhf1(A, 0, ax, p, s) -= der * P_a(q, r);
            vhf1(A, 1, ax, p, s) -= der * P_b(q, r);
        }
    };
    const ShellBlockPairList bpl{pack, /*thr=*/1e-14};
    const auto contract = [&](const native::ShellBlock& BA, const native::ShellBlock& BB, const native::ShellBlock& BC,
                              const native::ShellBlock& BD) {
        const int A = pack.shell_atom[BA.ao_start];
        const std::size_t block_n = static_cast<std::size_t>(BA.n_cart) * BB.n_cart * BC.n_cart * BD.n_cart;
        deriv.assign(3 * block_n, 0.0);
        native::rys_eri_block_deriv(BA, BB, BC, BD, /*deriv_center=*/0, deriv.data());
        std::size_t ao = 0;
        for (int p = BA.ao_start; p < BA.ao_start + BA.n_cart; ++p)
        {
            for (int q = BB.ao_start; q < BB.ao_start + BB.n_cart; ++q)
            {
                for (int r = BC.ao_start; r < BC.ao_start + BC.n_cart; ++r)
                {
                    for (int s = BD.ao_start; s < BD.ao_start + BD.n_cart; ++s)
                        accumulate(A, p, q, r, s, ao++, block_n);
                }
            }
        }
    };
    for (const auto& BA : bpl.blocks)
    {
        for (const auto& BB : bpl.blocks)
        {
            for (const auto& BC : bpl.blocks)
            {
                for (const auto& BD : bpl.blocks)
                    contract(BA, BB, BC, BD);
            }
        }
    }
    return vhf1;
}

/// Same-spin block of the unrestricted (A+B) with its rotations from `offset` on.
void same_spin_hessian(const xt::xtensor<double, 4>& eri, const SpinOrbitals& o, int offset, RealMatrix& H)
{
    const xt::xtensor<double, 4> ovov = ao2mo_mixed(eri, o.Cv, o.Co, o.Cv, o.Co); // (ai|bj)
    const xt::xtensor<double, 4> oovv = ao2mo_mixed(eri, o.Co, o.Co, o.Cv, o.Cv); // (ij|ab)
    for (int a = 0; a < o.nvir; ++a)
    {
        for (int i = 0; i < o.nocc; ++i)
        {
            const int p = offset + a * o.nocc + i;
            for (int b = 0; b < o.nvir; ++b)
            {
                for (int j = 0; j < o.nocc; ++j)
                {
                    const double gap = a == b && i == j ? o.eps(o.nocc + a) - o.eps(i) : 0.0;
                    H(p, offset + b * o.nocc + j) =
                        gap + (2.0 * ovov(a, i, b, j) - oovv(i, j, a, b) - ovov(a, j, b, i));
                }
            }
        }
    }
}

/// Opposite-spin blocks of the unrestricted (A+B), α rotations first.
void opposite_spin_hessian(const xt::xtensor<double, 4>& eri, const SpinOrbitals& alpha, const SpinOrbitals& beta,
                           RealMatrix& H)
{
    const xt::xtensor<double, 4> ovov = ao2mo_mixed(eri, alpha.Cv, alpha.Co, beta.Cv, beta.Co);
    const int offset = alpha.nvir * alpha.nocc;
    for (int a = 0; a < alpha.nvir; ++a)
    {
        for (int i = 0; i < alpha.nocc; ++i)
        {
            const int p = a * alpha.nocc + i;
            for (int b = 0; b < beta.nvir; ++b)
            {
                for (int j = 0; j < beta.nocc; ++j)
                {
                    const int q = offset + b * beta.nocc + j;
                    H(p, q) = H(q, p) = 2.0 * ovov(a, i, b, j);
                }
            }
        }
    }
}

} // namespace

GradientResult ump2_analytic_forces(const Frame& frame, const internal::IntegralView& pack,
                                    const SlaterDeterminant& det, double e_scf_ha, double e_corr_ha)
{
    if (det.restricted())
        throw std::invalid_argument("ump2_analytic_forces: unrestricted UHF reference required");
    if (det.generalized())
        throw std::invalid_argument("ump2_analytic_forces: GHF reference is not supported");
    if (pack.ERI.size() == 0)
        throw std::invalid_argument("ump2_analytic_forces: dense ERI required (compute_eri=true)");
    if (pack.spherical())
    {
        throw std::invalid_argument("ump2_analytic_forces: spherical-convention packs are not "
                                    "supported — use a Cartesian basis (STO-3G / Pople)");
    }

    using Spin = SlaterDeterminant::Spin;
    const SpinOrbitals alpha(det, Spin::alpha);
    const SpinOrbitals beta(det, Spin::beta);
    const int n = static_cast<int>(alpha.C.shape(0));
    const int natm = frame.nlocal();
    if (alpha.nvir <= 0 || beta.nvir <= 0)
        throw std::invalid_argument("ump2_analytic_forces: each spin needs n_virt > 0");
    if (n != pack.n_basis || static_cast<int>(beta.C.shape(0)) != n)
        throw std::invalid_argument("ump2_analytic_forces: AO dimension mismatch between det and pack");

    const xt::xtensor<double, 4>& eri = pack.ERI;
    const xt::xtensor<double, 4> t2aa = same_spin_amplitudes(eri, alpha, "αα");
    const xt::xtensor<double, 4> t2bb = same_spin_amplitudes(eri, beta, "ββ");
    const xt::xtensor<double, 4> t2ab = opposite_spin_amplitudes(eri, alpha, beta);
    const CorrelationBlocks blocks_a = spin_correlation(t2aa, t2ab, t2ab);
    const CorrelationBlocks blocks_b =
        spin_correlation(t2bb, xt::transpose(t2ab, {1, 0, 2, 3}), xt::transpose(t2ab, {0, 1, 3, 2}));
    const PairDensities Gamma(eri, alpha, beta, t2aa, t2bb, t2ab);

    xt::xtensor<double, 2> de = xt::zeros<double>({natm, 3});
    const RealMatrix P_hf_a = det.density(Spin::alpha);
    const RealMatrix P_hf_b = det.density(Spin::beta);
    const xt::xtensor<double, 5> vhf1 = unrestricted_skeletons(pack, Gamma, P_hf_a, P_hf_b, de);
    const IntegralDerivPack dpack{pack};

    RealMatrix dm1a = unrelaxed_density(blocks_a.oo, blocks_a.vv, 0.5);
    RealMatrix dm1b = unrelaxed_density(blocks_b.oo, blocks_b.vv, 0.5);
    RealMatrix Ia = lagrangian_mo(Gamma.I_alpha, pack.S, alpha.C);
    RealMatrix Ib = lagrangian_mo(Gamma.I_beta, pack.S, beta.C);
    RealMatrix Ga;
    RealMatrix Gb;
    g_uhf(eri, alpha.to_ao(dm1a), beta.to_ao(dm1b), Ga, Gb);
    const RealMatrix Xa = rotation_gradient(alpha, Ga, Ia);
    const RealMatrix Xb = rotation_gradient(beta, Gb, Ib);

    // Z-vector: (A+B) Z = −X
    const int rota = alpha.nvir * alpha.nocc;
    const int nrot = rota + beta.nvir * beta.nocc;
    RealMatrix Aplus = xt::zeros<double>({nrot, nrot});
    same_spin_hessian(eri, alpha, 0, Aplus);
    same_spin_hessian(eri, beta, rota, Aplus);
    opposite_spin_hessian(eri, alpha, beta, Aplus);
    RealVector rhs = xt::zeros<double>({static_cast<std::size_t>(nrot)});
    std::ranges::transform(Xa, rhs.begin(), std::negate{});
    std::ranges::transform(Xb, rhs.begin() + rota, std::negate{});
    // A continuous rotation of degenerate open-shell orbitals can be
    // exactly free. Solve in the range of A+B (minimum-norm response)
    // instead of amplifying roundoff in the null space. Keep signed
    // curvatures and reject an inconsistent right-hand side.
    const auto [curvature, modes] = xt::linalg::eigh(Aplus);
    RealVector weights = xt::linalg::dot(xt::transpose(modes), rhs);
    constexpr double resolution = 1e-10; // Hartree, orbital stationarity
    for (int k = 0; k < nrot; ++k)
    {
        if (std::abs(curvature(k)) > resolution)
            weights(k) /= curvature(k);
        else
        {
            if (std::abs(weights(k)) > resolution)
                throw std::runtime_error("UMP2: singular orbital response with nonzero gradient");
            weights(k) = 0;
        }
    }
    const RealVector zvec = xt::linalg::dot(modes, weights);
    relax_density(alpha, zvec, 0, dm1a);
    relax_density(beta, zvec, rota, dm1b);
    hermitianize(alpha, Ia);
    hermitianize(beta, Ib);
    const RealMatrix im1 = alpha.to_ao(Ia) + beta.to_ao(Ib);
    RealMatrix W_hf = xt::zeros<double>({n, n});
    add_reference_weighted(alpha, 1.0, W_hf);
    add_reference_weighted(beta, 1.0, W_hf);
    const RealMatrix zeta = weighted_density(alpha, dm1a) + weighted_density(beta, dm1b) + W_hf;

    const RealMatrix dm1_ao_a = alpha.to_ao(dm1a);
    const RealMatrix dm1_ao_b = beta.to_ao(dm1b);
    const RealMatrix dm1_sym_a = dm1_ao_a + xt::transpose(dm1_ao_a);
    const RealMatrix dm1_sym_b = dm1_ao_b + xt::transpose(dm1_ao_b);
    g_uhf(eri, dm1_sym_a, dm1_sym_b, Ga, Gb);
    const RealMatrix P_occ_a = xt::linalg::dot(alpha.Co, xt::transpose(alpha.Co));
    const RealMatrix P_occ_b = xt::linalg::dot(beta.Co, xt::transpose(beta.Co));
    const RealMatrix vhf_s1occ = 0.5 * (xt::linalg::dot(P_occ_a, xt::linalg::dot(Ga, P_occ_a)) +
                                        xt::linalg::dot(P_occ_b, xt::linalg::dot(Gb, P_occ_b)));
    const RealMatrix dm1pa = P_hf_a + dm1_ao_a * 2.0;
    const RealMatrix dm1pb = P_hf_b + dm1_ao_b * 2.0;
    const RealMatrix dm1_tot = P_hf_a + P_hf_b + dm1_ao_a + dm1_ao_b;

    for (int A = 0; A < natm; ++A)
    {
        for (int d = 0; d < 3; ++d)
        {
            const RealMatrix v1a = xt::view(vhf1, A, 0, d, xt::all(), xt::all());
            const RealMatrix v1b = xt::view(vhf1, A, 1, d, xt::all(), xt::all());
            add_one_electron(dpack, A, d, im1, dm1_tot, zeta, vhf_s1occ, de(A, d));
            de(A, d) -= xt::sum(v1a * dm1pa)();
            de(A, d) -= xt::sum(v1b * dm1pb)();
            de(A, d) += dpack.dV_nuc(A, d);
        }
    }

    return GradientResult{FromHartreeBohr{}, de, e_scf_ha + e_corr_ha};
}

} // namespace ATV::cpu::scf::internal
