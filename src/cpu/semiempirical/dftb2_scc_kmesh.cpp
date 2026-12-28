/// @file src/cpu/semiempirical/dftb2_scc_kmesh.cpp
/// @brief Charge loop of DFTB2 on a Monkhorst-Pack mesh: Bloch H0(k), S(k), densities.
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::dftb2::bloch_phase;
using internal::dftb2::Cplx;
using internal::dftb2::CplxMatrix;
using internal::dftb2::KPoint;
using internal::dftb2::lattice_images_for;
using internal::dftb2::pair_rcut_A;
using internal::dftb2::repulsive_energy;
using internal::dftb2::require_scc_converged;
using internal::dftb2::SccResult;
using internal::dftb2::spin_energy;

namespace
{

/// Monkhorst–Pack: κ_d = (2r − N − 1)/(2N), r = 1..N.
/// A Γ-centered mesh adds half a spacing on the even axes.
std::vector<KPoint> monkhorst_pack_mesh(const ATV::electronic::MonkhorstPack& k_points)
{
    const auto& mesh = k_points.mesh;
    std::vector<KPoint> full;
    const double w0 = 1.0 / (static_cast<double>(mesh[0]) * mesh[1] * mesh[2]);
    for (int r0 = 1; r0 <= mesh[0]; ++r0)
    {
        for (int r1 = 1; r1 <= mesh[1]; ++r1)
        {
            for (int r2 = 1; r2 <= mesh[2]; ++r2)
            {
                KPoint kp;
                const int r[3] = {r0, r1, r2};
                for (int d = 0; d < 3; ++d)
                {
                    const int shift = k_points.gamma_centered && mesh[d] % 2 == 0 ? 1 : 0;
                    double f = (2.0 * r[d] - mesh[d] - 1.0 + shift) / (2.0 * static_cast<double>(mesh[d]));
                    f -= std::floor(f + 0.5);
                    if (f <= -0.5)
                        f += 1.0;
                    kp.frac[d] = f;
                }
                kp.weight = w0;
                full.push_back(kp);
            }
        }
    }

    if (!k_points.time_reversal)
        return full;

    std::vector<KPoint> folded;
    std::vector<bool> used(full.size(), false);
    constexpr double tol = 1e-12;
    auto same = [&](const double a[3], const double b[3]) {
        for (int d = 0; d < 3; ++d)
        {
            double diff = a[d] - b[d];
            diff -= std::nearbyint(diff);
            if (std::abs(diff) > tol)
                return false;
        }
        return true;
    };
    for (std::size_t i = 0; i < full.size(); ++i)
    {
        if (used[i])
            continue;
        used[i] = true;
        KPoint kp = full[i];
        const double neg[3] = {-kp.frac[0], -kp.frac[1], -kp.frac[2]};
        for (std::size_t j = i + 1; j < full.size(); ++j)
        {
            if (used[j])
                continue;
            if (same(full[j].frac, neg))
            {
                used[j] = true;
                kp.weight += full[j].weight;
                break;
            }
        }
        folded.push_back(kp);
    }
    return folded;
}

/// Write directed real SK block scaled by complex phase into H0/S.
void fill_sk_block_phased(const DftbElementRow& ea, const DftbElementRow& eb, double dx, double dy, double dz, double r,
                          const Cplx& phase, CplxMatrix& H0, CplxMatrix& S, int ia0, int ib0)
{
    // Stage into a tiny real scratch via the shared MioSketchPair kernel
    // (transcribed mio-1-1), then phase-multiply into complex H0/S.
    if (r < 1e-12)
        return;
    const int na = ea.n_ao;
    const int nb = eb.n_ao;
    linalg::RealMatrix h_scratch = xt::zeros<double>({na, nb});
    linalg::RealMatrix s_scratch = xt::zeros<double>({na, nb});
    // add_block indexes (ia0+i, ib0+j); stage at origin of the scratch.
    internal::MioSketchPair{ea, eb}.add_block(dx, dy, dz, r, h_scratch, s_scratch, 0, 0);
    for (int i = 0; i < na; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            H0(ia0 + i, ib0 + j) += phase * h_scratch(i, j);
            S(ia0 + i, ib0 + j) += phase * s_scratch(i, j);
        }
    }
}

void hermitize_in_place(CplxMatrix& M)
{
    const int n = static_cast<int>(M.shape(0));
    for (int i = 0; i < n; ++i)
    {
        M(i, i) = Cplx(M(i, i).real(), 0.0);
        for (int j = i + 1; j < n; ++j)
        {
            const Cplx avg = 0.5 * (M(i, j) + std::conj(M(j, i)));
            M(i, j) = avg;
            M(j, i) = std::conj(avg);
        }
    }
}

/// Build lattice-summed complex H0(k)/S(k) for one fractional k-point.
void build_h0_s_k(int n_at, int n_ao, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                  const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                  const cpu::Box& box, const double kappa[3], CplxMatrix& H0, CplxMatrix& S)
{
    H0 = xt::zeros<Cplx>({n_ao, n_ao});
    S = xt::zeros<Cplx>({n_ao, n_ao});
    const auto images = lattice_images_for(box, el, /*periodic=*/true);

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = Cplx(ea.e_s, 0.0);
        S(ia, ia) = Cplx(1.0, 0.0);
        if (ea.n_ao == 4)
        {
            for (int p = 1; p < 4; ++p)
            {
                H0(ia + p, ia + p) = Cplx(ea.e_p, 0.0);
                S(ia + p, ia + p) = Cplx(1.0, 0.0);
            }
        }
    }

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        const auto xa = static_cast<double>(x[a]);
        const auto ya = static_cast<double>(y[a]);
        const auto za = static_cast<double>(z[a]);
        for (int b = 0; b < n_at; ++b)
        {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            const int ib = ao0[static_cast<std::size_t>(b)];
            const auto xb = static_cast<double>(x[b]);
            const auto yb = static_cast<double>(y[b]);
            const auto zb = static_cast<double>(z[b]);
            const double rcut = pair_rcut_A(ea, eb, type[a], type[b]);
            for (const auto& T : images)
            {
                const double dx = xb + T.tx - xa;
                const double dy = yb + T.ty - ya;
                const double dz = zb + T.tz - za;
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-12 || r > rcut)
                    continue;
                const Cplx phase = bloch_phase(kappa, T.n0, T.n1, T.n2);
                fill_sk_block_phased(ea, eb, dx, dy, dz, r, phase, H0, S, ia, ib);
            }
        }
    }
    hermitize_in_place(H0);
    hermitize_in_place(S);
}

void apply_shift_k(int n_at, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                   const CplxMatrix& H0, const CplxMatrix& S, const std::vector<double>& eps_at, CplxMatrix& H)
{
    H = H0;
    for (int a = 0; a < n_at; ++a)
    {
        const int ia = ao0[static_cast<std::size_t>(a)];
        const int na = el[static_cast<std::size_t>(a)]->n_ao;
        for (int b = 0; b < n_at; ++b)
        {
            const int ib = ao0[static_cast<std::size_t>(b)];
            const int nb = el[static_cast<std::size_t>(b)]->n_ao;
            const double half = 0.5 * (eps_at[static_cast<std::size_t>(a)] + eps_at[static_cast<std::size_t>(b)]);
            for (int i = 0; i < na; ++i)
            {
                for (int j = 0; j < nb; ++j)
                    H(ia + i, ib + j) += half * S(ia + i, ib + j);
            }
        }
    }
}

/// Cache S = L L† throughout SCC. The column-major view of row-major
/// S is Sᵀ, so LAPACK's upper factor is U = Lᵀ.
CplxMatrix overlap_factor_k(const CplxMatrix& S)
{
    const int n = static_cast<int>(S.shape(0));
    CplxMatrix L = S;
    // S - δI is positive definite exactly when every eigenvalue exceeds
    // δ. Preserve the overlap cutoff without perturbing the physical S.
    for (int i = 0; i < n; ++i)
        L(i, i) -= 1e-12;
    int info = 0;
    zpotrf_("U", &n, reinterpret_cast<double*>(L.data()), &n, &info);
    if (info != 0)
        throw std::runtime_error("DFTB2 multi-k: non-positive overlap eigenvalue at k");
    L = S;
    zpotrf_("U", &n, reinterpret_cast<double*>(L.data()), &n, &info);
    if (info != 0)
        throw std::runtime_error("DFTB2 multi-k: overlap factorization failed");
    return L;
}

std::pair<std::vector<double>, CplxMatrix> diagonalize_fock_k(CplxMatrix& H, const CplxMatrix& L)
{
    // Reduce H in place to L⁻¹ H L⁻†. The upper triangle in Fortran
    // storage is the logical lower triangle read by eigh_hermitian.
    const int n = static_cast<int>(H.shape(0));
    const int itype = 1;
    int info = 0;
    zhegst_(&itype, "U", &n, reinterpret_cast<double*>(H.data()), &n, reinterpret_cast<const double*>(L.data()), &n,
            &info);
    if (info != 0)
        throw std::runtime_error("DFTB2 multi-k: Fock reduction failed");
    std::vector<double> eps;
    CplxMatrix C;
    linalg::eigh_hermitian(H, eps, C);
    // Solve L† C = C' as Cᵀ U† = C'ᵀ.
    const Cplx one(1, 0);
    ztrsm_("R", "U", "C", "N", &n, &n, reinterpret_cast<const double*>(&one), reinterpret_cast<const double*>(L.data()),
           &n, reinterpret_cast<double*>(C.data()), &n);
    return {std::move(eps), std::move(C)};
}

/// P = 2 L_occ R_occ†. The column-major view of the row-major result
/// is Pᵀ = 2 conj(R_occ) L_occᵀ. Read the occupied rows of each transpose
/// with the original leading dimension, including when n_occ is zero.
void occupied_product_k(const CplxMatrix& L, const CplxMatrix& R, int n_occ, CplxMatrix& P)
{
    const int n = static_cast<int>(L.shape(0));
    P = xt::empty<Cplx>({n, n});
    const Cplx two(2, 0);
    const Cplx zero(0, 0);
    zgemm_("C", "N", &n, &n, &n_occ, reinterpret_cast<const double*>(&two), reinterpret_cast<const double*>(R.data()),
           &n, reinterpret_cast<const double*>(L.data()), &n, reinterpret_cast<const double*>(&zero),
           reinterpret_cast<double*>(P.data()), &n);
}

/// P += Σ_o C_o C_o† over the lowest n_occ orbitals.
void add_occupied_density(const CplxMatrix& C, int n_occ, CplxMatrix& P)
{
    const int n_ao = static_cast<int>(C.shape(0));
    for (int o = 0; o < n_occ; ++o)
    {
        for (int mu = 0; mu < n_ao; ++mu)
        {
            for (int nu = 0; nu < n_ao; ++nu)
                P(mu, nu) += C(mu, o) * std::conj(C(nu, o));
        }
    }
}

/// W += Σ_o ε_o C_o C_o† over the lowest n_occ orbitals.
void add_weighted_density(const CplxMatrix& C, const std::vector<double>& eps, int n_occ, CplxMatrix& W)
{
    const int n_ao = static_cast<int>(C.shape(0));
    for (int o = 0; o < n_occ; ++o)
    {
        const double e_o = eps[static_cast<std::size_t>(o)];
        for (int mu = 0; mu < n_ao; ++mu)
        {
            for (int nu = 0; nu < n_ao; ++nu)
                W(mu, nu) += e_o * (C(mu, o) * std::conj(C(nu, o)));
        }
    }
}

double re_trace_product_k(const CplxMatrix& P, const CplxMatrix& H0)
{
    const int n = static_cast<int>(P.shape(0));
    double t = 0;
    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < n; ++nu)
            t += (P(mu, nu) * H0(nu, mu)).real();
    }
    return t;
}

/// ε^σ_A = V_A ± W_A m_A [eV] for the α and β orbitals.
void spin_potentials(const internal::GammaLattice& gam, const std::vector<double>& dq,
                     const std::vector<double>& spin_w_ev, const std::vector<double>& mspin, std::vector<double>& eps_a,
                     std::vector<double>& eps_b)
{
    eps_a.resize(dq.size());
    eps_b.resize(dq.size());
    for (std::size_t a = 0; a < dq.size(); ++a)
    {
        const double shift = gam.potential(dq, static_cast<int>(a));
        const double spin = spin_w_ev[a] * mspin[a];
        eps_a[a] = shift + spin;
        eps_b[a] = shift - spin;
    }
}

} // namespace

SccResult DFTB2::Workspace::scc_energy_restricted_kmesh(
    int n_at, int n_ao, int n_occ, const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
    const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z, const cpu::Box& box,
    const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta, const double* dq_guess,
    const ATV::electronic::MonkhorstPack& k_points, Runtime* host)
{
    if (n_occ > n_ao)
        throw std::runtime_error("DFTB2 multi-k: n_occ exceeds basis size (no fractional fill)");

    const std::vector<KPoint> kpts = monkhorst_pack_mesh(k_points);
    const std::size_t nk = kpts.size();
    std::vector<CplxMatrix> H0k(nk);
    std::vector<CplxMatrix> Sk(nk);
    std::vector<CplxMatrix> Lk(nk);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        build_h0_s_k(n_at, n_ao, el, ao0, type, x, y, z, box, kpts[ik].frac, H0k[ik], Sk[ik]);
        Lk[ik] = overlap_factor_k(Sk[ik]);
    }

    const auto n = static_cast<std::size_t>(n_at);
    // A neutral start is only the *default* guess; an MD caller can hand over
    // an extrapolated Δq from previous steps, which is what makes the SCC
    // cheap without changing where it converges.
    std::vector<double> dq(n, 0.0);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    std::vector<double> dq_out(n, 0.0);
    double scc_residual = 0;
    int iterations = 0;
    mixer.reset(n, mix_beta);

    // Keep each density and its eigensystem together until the SCC verdict.
    std::vector<CplxMatrix> Pk(nk);
    std::vector<CplxMatrix> Ck(nk);
    std::vector<std::vector<double>> eps_k(nk);
    std::vector<double> atom_shift;
    std::vector<double> q_ao;

    auto& scc = *this;
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol,
        [&] {
            atom_shift.assign(n, 0.0);
            for (int a = 0; a < n_at; ++a)
                atom_shift[static_cast<std::size_t>(a)] = gam.potential(dq, a);
        },
        [&] {
            q_ao.assign(static_cast<std::size_t>(n_ao), 0.0);
            for (std::size_t ik = 0; ik < nk; ++ik)
            {
                CplxMatrix Hk;
                apply_shift_k(n_at, el, ao0, H0k[ik], Sk[ik], atom_shift, Hk);
                auto sol = diagonalize_fock_k(Hk, Lk[ik]);
                eps_k[ik] = std::move(sol.first);
                Ck[ik] = std::move(sol.second);
                occupied_product_k(Ck[ik], Ck[ik], n_occ, Pk[ik]);
                // Only diag(PS) enters Mulliken populations. Hermiticity
                // lets both rows stream contiguously.
                for (int mu = 0; mu < n_ao; ++mu)
                {
                    double population = 0;
                    for (int nu = 0; nu < n_ao; ++nu)
                        population += (Pk[ik](mu, nu) * std::conj(Sk[ik](mu, nu))).real();
                    q_ao[static_cast<std::size_t>(mu)] += kpts[ik].weight * population;
                }
            }
        },
        [&] {
            scc_residual = 0;
            for (int a = 0; a < n_at; ++a)
            {
                double qa = 0;
                const int ia = ao0[static_cast<std::size_t>(a)];
                const int na = el[static_cast<std::size_t>(a)]->n_ao;
                for (int i = 0; i < na; ++i)
                    qa += q_ao[static_cast<std::size_t>(ia) + i];
                dq_out[static_cast<std::size_t>(a)] = qa - el[static_cast<std::size_t>(a)]->n_val;
                scc_residual = std::max(
                    scc_residual, std::abs(dq_out[static_cast<std::size_t>(a)] - dq[static_cast<std::size_t>(a)]));
            }
            scc.set_residual(scc_residual);
        },
        [&] { dq = dq_out; }, [&] { dq = mixer.next(dq, dq_out); });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    // As at Γ, dq is the Mulliken output of the accepted P. Use those
    // same eigenpairs for the band sum and Pulay density. Another solve
    // at dq would produce a different P whose charges were never checked.
    double e_band_neps = 0;
    std::vector<CplxMatrix> Wk(nk);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        CplxMatrix C = std::move(Ck[ik]);
        CplxMatrix weighted = C;
        for (int mu = 0; mu < n_ao; ++mu)
        {
            for (int o = 0; o < n_occ; ++o)
                weighted(mu, o) *= eps_k[ik][static_cast<std::size_t>(o)];
        }
        occupied_product_k(weighted, C, n_occ, Wk[ik]);
        for (int o = 0; o < n_occ; ++o)
            e_band_neps += kpts[ik].weight * 2.0 * eps_k[ik][static_cast<std::size_t>(o)];
    }

    double e_band = 0;
    for (std::size_t ik = 0; ik < nk; ++ik)
        e_band += kpts[ik].weight * re_trace_product_k(Pk[ik], H0k[ik]);

    const double e_scc = gam.energy(dq);
    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic());

    SccResult out;
    out.energy = e_band + e_scc + e_rep;
    out.e_band = e_band_neps;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.dq = std::move(dq);
    out.spin.assign(static_cast<std::size_t>(n_at), 0.0);
    out.n_occ = n_occ;
    // No real Γ orbitals here — the multi-k analytic gradient consumes the
    // Bloch pair (P(k), W(k)) below instead.
    out.kpts = kpts;
    out.Pk = std::move(Pk);
    out.Wk = std::move(Wk);
    return out;
}

SccResult DFTB2::Workspace::scc_energy_unrestricted_kmesh(
    int n_at, int n_ao, int n_alpha, int n_beta, const std::vector<const DftbElementRow*>& el,
    const std::vector<int>& ao0, const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
    const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter, double mix_beta,
    const double* dq_guess, const double* spin_guess, const ATV::electronic::MonkhorstPack& k_points,
    const std::vector<double>& spin_w_ev, Runtime* host)
{
    if (n_alpha > n_ao || n_beta > n_ao)
        throw std::runtime_error("DFTB2 multi-k open shell: n_alpha/n_beta exceeds basis size");

    const std::vector<KPoint> kpts = monkhorst_pack_mesh(k_points);
    const std::size_t nk = kpts.size();
    std::vector<CplxMatrix> H0k(nk);
    std::vector<CplxMatrix> Sk(nk);
    std::vector<CplxMatrix> Lk(nk);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        build_h0_s_k(n_at, n_ao, el, ao0, type, x, y, z, box, kpts[ik].frac, H0k[ik], Sk[ik]);
        Lk[ik] = overlap_factor_k(Sk[ik]);
    }

    const auto n = static_cast<std::size_t>(n_at);
    std::vector<double> dq(n, 0.0);
    std::vector<double> mspin(n, 0.0);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    if (spin_guess)
        std::copy(spin_guess, spin_guess + n, mspin.begin());
    std::vector<double> dq_out(n, 0.0);
    std::vector<double> mspin_out(n, 0.0);
    if (!spin_guess && n_alpha != n_beta)
    {
        const auto m_tot = static_cast<double>(n_alpha - n_beta);
        for (int a = 0; a < n_at; ++a)
            mspin[static_cast<std::size_t>(a)] = m_tot / static_cast<double>(n_at);
    }

    double scc_residual = 0;
    int iterations = 0;
    mixer.reset(2 * n, mix_beta);
    std::vector<CplxMatrix> Pak(nk);
    std::vector<CplxMatrix> Pbk(nk);
    std::vector<CplxMatrix> Wak(nk);
    std::vector<CplxMatrix> Wbk(nk);
    std::vector<double> eps_a;
    std::vector<double> eps_b;
    std::vector<double> qa_ao;
    std::vector<double> qb_ao;

    auto& scc = *this;
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol, [&] { spin_potentials(gam, dq, spin_w_ev, mspin, eps_a, eps_b); },
        [&] {
            qa_ao.assign(static_cast<std::size_t>(n_ao), 0.0);
            qb_ao.assign(static_cast<std::size_t>(n_ao), 0.0);
            for (std::size_t ik = 0; ik < nk; ++ik)
            {
                CplxMatrix H_alpha;
                CplxMatrix H_beta;
                apply_shift_k(n_at, el, ao0, H0k[ik], Sk[ik], eps_a, H_alpha);
                apply_shift_k(n_at, el, ao0, H0k[ik], Sk[ik], eps_b, H_beta);
                auto sol_a = diagonalize_fock_k(H_alpha, Lk[ik]);
                auto sol_b = diagonalize_fock_k(H_beta, Lk[ik]);
                const CplxMatrix& Ca = sol_a.second;
                const CplxMatrix& Cb = sol_b.second;

                CplxMatrix P_alpha = xt::zeros<Cplx>({n_ao, n_ao});
                CplxMatrix P_beta = xt::zeros<Cplx>({n_ao, n_ao});
                add_occupied_density(Ca, n_alpha, P_alpha);
                add_occupied_density(Cb, n_beta, P_beta);
                Pak[ik] = P_alpha;
                Pbk[ik] = P_beta;

                const CplxMatrix PSa = linalg::c_mul(P_alpha, Sk[ik]);
                const CplxMatrix PSb = linalg::c_mul(P_beta, Sk[ik]);
                const double w = kpts[ik].weight;
                for (int mu = 0; mu < n_ao; ++mu)
                {
                    qa_ao[static_cast<std::size_t>(mu)] += w * PSa(mu, mu).real();
                    qb_ao[static_cast<std::size_t>(mu)] += w * PSb(mu, mu).real();
                }
            }
        },
        [&] {
            scc_residual = 0;
            for (int a = 0; a < n_at; ++a)
            {
                double qa = 0;
                double qb = 0;
                const int ia = ao0[static_cast<std::size_t>(a)];
                const int na = el[static_cast<std::size_t>(a)]->n_ao;
                for (int i = 0; i < na; ++i)
                {
                    qa += qa_ao[static_cast<std::size_t>(ia) + i];
                    qb += qb_ao[static_cast<std::size_t>(ia) + i];
                }
                dq_out[static_cast<std::size_t>(a)] = (qa + qb) - el[static_cast<std::size_t>(a)]->n_val;
                mspin_out[static_cast<std::size_t>(a)] = qa - qb;
                scc_residual = std::max(
                    scc_residual, std::abs(dq_out[static_cast<std::size_t>(a)] - dq[static_cast<std::size_t>(a)]));
                scc_residual = std::max(scc_residual, std::abs(mspin_out[static_cast<std::size_t>(a)] -
                                                               mspin[static_cast<std::size_t>(a)]));
            }
            scc.set_residual(scc_residual);
        },
        [&] {
            dq = dq_out;
            mspin = mspin_out;
        },
        [&] {
            std::vector<double> in(dq);
            in.insert(in.end(), mspin.begin(), mspin.end());
            std::vector<double> mixed_in(dq_out);
            mixed_in.insert(mixed_in.end(), mspin_out.begin(), mspin_out.end());
            const auto& mixed = mixer.next(in, mixed_in);
            for (std::size_t a = 0; a < n; ++a)
            {
                dq[a] = mixed[a];
                mspin[a] = mixed[n + a];
            }
        });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    // Final densities + energy-weighted W(k) at converged (dq, m). Σ_i n_i ε_i
    // (k-weighted, both spin channels) — the band energy, NOT the Tr(ρH⁰) that
    // assembles the total.
    double e_band_neps = 0;
    spin_potentials(gam, dq, spin_w_ev, mspin, eps_a, eps_b);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        const double wk = kpts[ik].weight;
        const auto channel = [&](const std::vector<double>& potential, int n_occ, CplxMatrix& P_out,
                                 CplxMatrix& W_out) {
            CplxMatrix H_spin;
            apply_shift_k(n_at, el, ao0, H0k[ik], Sk[ik], potential, H_spin);
            const auto [energies, orbitals] = diagonalize_fock_k(H_spin, Lk[ik]);
            P_out = xt::zeros<Cplx>({n_ao, n_ao});
            W_out = xt::zeros<Cplx>({n_ao, n_ao});
            add_occupied_density(orbitals, n_occ, P_out);
            add_weighted_density(orbitals, energies, n_occ, W_out);
            for (int o = 0; o < n_occ; ++o)
                e_band_neps += wk * energies[static_cast<std::size_t>(o)];
        };
        channel(eps_a, n_alpha, Pak[ik], Wak[ik]);
        channel(eps_b, n_beta, Pbk[ik], Wbk[ik]);
    }

    double e_band = 0;
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        e_band += kpts[ik].weight * (re_trace_product_k(Pak[ik], H0k[ik]) + re_trace_product_k(Pbk[ik], H0k[ik]));
    }
    const double e_scc = gam.energy(dq);
    const double e_spin = spin_energy(spin_w_ev, mspin);

    // Totals for charge-only callers; dual channels for the open-shell force.
    std::vector<CplxMatrix> Pk(nk);
    std::vector<CplxMatrix> Wk(nk);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        Pk[ik] = Pak[ik];
        Wk[ik] = Wak[ik];
        for (int mu = 0; mu < n_ao; ++mu)
        {
            for (int nu = 0; nu < n_ao; ++nu)
            {
                Pk[ik](mu, nu) += Pbk[ik](mu, nu);
                Wk[ik](mu, nu) += Wbk[ik](mu, nu);
            }
        }
    }

    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic());

    SccResult out;
    out.energy = e_band + e_scc + e_spin + e_rep;
    out.e_band = e_band_neps;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.dq = std::move(dq);
    out.spin = std::move(mspin);
    out.n_alpha = n_alpha;
    out.n_beta = n_beta;
    out.unrestricted = true;
    out.kpts = kpts;
    out.Pk = std::move(Pk);
    out.Wk = std::move(Wk);
    out.Pak = std::move(Pak);
    out.Pbk = std::move(Pbk);
    out.Wak = std::move(Wak);
    out.Wbk = std::move(Wbk);
    return out;
}

} // namespace ATV::cpu::semiempirical
