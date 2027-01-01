/// @file src/cpu/semiempirical/dftb2_scc_kmesh.cpp
/// @brief Charge loop of DFTB2 on a Monkhorst-Pack mesh: Bloch H0(k), S(k), densities.
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "dftb0_lattice.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/electronic/k_points.h"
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
using internal::dftb2::lattice_images_for;
using internal::dftb2::pair_rcut_A;
using internal::dftb2::repulsive_energy;
using internal::dftb2::require_scc_converged;
using internal::dftb2::SccResult;
using internal::dftb2::spin_energy;

namespace
{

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

void reduce_fock_k(CplxMatrix& H, const CplxMatrix& L)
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
}

std::pair<std::vector<double>, CplxMatrix> diagonalize_fock_k(CplxMatrix& H, const CplxMatrix& L,
                                                              CplxMatrix* orthogonal = nullptr)
{
    const int n = static_cast<int>(H.shape(0));
    reduce_fock_k(H, L);
    std::vector<double> eps;
    CplxMatrix C;
    linalg::eigh_hermitian(H, eps, C);
    if (orthogonal)
        std::copy_n(C.data(), C.size(), orthogonal->data());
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
    P.resize(L.shape());
    const Cplx two(2, 0);
    const Cplx zero(0, 0);
    zgemm_("C", "N", &n, &n, &n_occ, reinterpret_cast<const double*>(&two), reinterpret_cast<const double*>(R.data()),
           &n, reinterpret_cast<const double*>(L.data()), &n, reinterpret_cast<const double*>(&zero),
           reinterpret_cast<double*>(P.data()), &n);
}

void fixed_count_screening(linalg::RealMatrix& response, const std::vector<double>& slope,
                           const internal::GammaLattice& gam, linalg::RealMatrix& system)
{
    const auto atoms = slope.size();
    // Eliminate the common chemical potential at fixed electron count:
    // R_N = R_mu - slope slopeᵀ / sum(slope). Set the diagonal by the
    // constant-potential null mode, including the insulating limit.
    const double total = std::accumulate(slope.begin(), slope.end(), 0.);
    for (std::size_t a = 0; a < atoms; ++a)
    {
        for (std::size_t b = 0; b < a; ++b)
        {
            if (total > 0)
                response(a, b) -= (slope[a] / total) * slope[b];
            response(b, a) = response(a, b);
            response(a, a) -= response(a, b);
            response(b, b) -= response(a, b);
        }
    }
    // GammaLattice stores contiguous rows, RealMatrix stores columns.
    const int n = gam.size();
    linalg::internal::gemm('N', 'T', n, n, n, 1., response.data(), n, gam.row(0), n, 0., system.data(), n);
    for (int a = 0; a < n; ++a)
        system(a, a) += 1.;
}

} // namespace

void internal::dftb2::TrialCharges::prepare(std::size_t nk, std::size_t bands, std::size_t atoms)
{
    basis_.resize(nk);
    for (auto& u : basis_)
        u.resize({bands, bands});
    for (auto* matrix : {&scaled_, &left_, &right_})
        matrix->resize({bands, bands});
    response_.resize({atoms, atoms});
    lu_.resize({atoms, atoms});
    slope_.resize(atoms);
    factors_.resize(bands);
    pivots_.resize(atoms);
}

/// Frozen independent-particle response for the Anderson residual only.
/// Approximate each atomic population by its projector in the Cholesky
/// basis. For x=(epsilon-mu)/kT and g_t(x)=exp(tx)/(1+exp(x)), the negative
/// divided difference of the spin-summed Fermi function is
/// 2/kT integral_0^1 g_t(x_i) g_(1-t)(x_j) dt, also at degeneracy.
/// With G_t = U diag(g_t) U†, summing Re[G_t(a,b) G_(1-t)(b,a)] over
/// AO blocks costs O(n^2) per node after two O(n^3) products. No transition
/// tensor is needed. The physical populations still use Mulliken charges.
void internal::dftb2::TrialCharges::factor(const Dftb2Filling& filling, double mu,
                                           const std::vector<std::vector<double>>& eps, const std::vector<int>& ao0,
                                           const GammaLattice& gam)
{
    const int n = filling.bands();
    const auto atoms = slope_.size();
    const double width = filling.width();
    response_.fill(0.);
    std::ranges::fill(slope_, 0.);
    for (std::size_t k = 0; k < basis_.size(); ++k)
    {
        const double weight = filling.points()[k].weight;
        const auto& u = basis_[k];
        const auto* occ = filling.occupations().data() + k * n;
        for (std::size_t a = 0; a < atoms; ++a)
        {
            for (int i = ao0[a]; i < ao0[a + 1]; ++i)
            {
                for (int j = 0; j < n; ++j)
                    slope_[a] += weight * std::norm(u(i, j)) * occ[j] * (1 - 0.5 * occ[j]) / width;
            }
        }

        auto propagate = [&](double t, CplxMatrix& result) {
            for (int j = 0; j < n; ++j)
            {
                const double x = (eps[k][j] - mu) / width;
                // occupied_product_k supplies the factor two.
                factors_[j] = 0.5 * std::exp(x > 0 ? (t - 1) * x : t * x) / (1 + std::exp(-std::abs(x)));
            }
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                    scaled_(i, j) = factors_[j] * u(i, j);
            }
            occupied_product_k(scaled_, u, n, result);
        };

        // Fold t about 1/2 and use t=s²/2 to resolve the low-temperature
        // endpoint. Six-point Gauss-Legendre on s in [0,1].
        constexpr double nodes[] = {0.033765242898424, 0.169395306766868, 0.380690406958402,
                                    0.619309593041598, 0.830604693233132, 0.966234757101576};
        constexpr double weights[] = {0.085662246189585, 0.180380786524069, 0.233956967286346,
                                      0.233956967286346, 0.180380786524069, 0.085662246189585};
        for (std::size_t q = 0; q < std::size(nodes); ++q)
        {
            const double t = 0.5 * nodes[q] * nodes[q];
            propagate(t, left_);
            propagate(1 - t, right_);
            const double scale = 4 * weight * weights[q] * nodes[q] / width;
            for (std::size_t a = 0; a < atoms; ++a)
            {
                for (std::size_t b = 0; b < a; ++b)
                {
                    for (int i = ao0[a]; i < ao0[a + 1]; ++i)
                    {
                        for (int j = ao0[b]; j < ao0[b + 1]; ++j)
                            response_(a, b) += scale * (left_(i, j) * std::conj(right_(i, j))).real();
                    }
                }
            }
        }
    }

    fixed_count_screening(response_, slope_, gam, lu_);
    const int count = gam.size();
    if (cxxlapack::getrf(count, count, lu_.data(), count, pivots_.data()) != 0)
        throw std::runtime_error("DFTB2 multi-k: singular charge response");
    factored_ = true;
}

void internal::dftb2::TrialCharges::screen(const Dftb2Filling& filling, double mu,
                                           const std::vector<std::vector<double>>& eps, const std::vector<int>& ao0,
                                           const GammaLattice& gam, const std::vector<double>& dq,
                                           std::vector<double>& dq_out)
{
    if (!factored_)
        factor(filling, mu, eps, ao0, gam);

    // Only the trial update solves (I + R_N gamma) delta = dq_out - dq.
    // The criterion has already tested the unscreened Mulliken residual.
    const int n = gam.size();
    for (int a = 0; a < n; ++a)
        dq_out[a] -= dq[a];
    if (cxxlapack::getrs('N', n, 1, lu_.data(), n, pivots_.data(), dq_out.data(), n) != 0)
        throw std::runtime_error("DFTB2 multi-k: charge screening solve failed");
    for (int a = 0; a < n; ++a)
        dq_out[a] += dq[a];
}

namespace
{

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
    const ATV::electronic::MonkhorstPack& k_points, Runtime* host, internal::dftb2::BlochOrbitals* orbitals)
{
    if (n_occ > n_ao)
        throw std::runtime_error("DFTB2 multi-k: n_occ exceeds basis size");

    const auto fixed_points =
        periodic_filling ? std::vector<electronic::KPoint>{} : electronic::sample_kpoints(k_points);
    const auto& kpts = periodic_filling ? periodic_filling->points() : fixed_points;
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
    std::optional<double> mu_ev;
    trial.reset();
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
                auto sol = diagonalize_fock_k(Hk, Lk[ik], trial.orbitals(ik));
                eps_k[ik] = std::move(sol.first);
                Ck[ik] = std::move(sol.second);
                if (periodic_filling)
                    periodic_filling->set_spectrum(ik, eps_k[ik]);
            }
            if (periodic_filling)
                mu_ev = periodic_filling->fill(n_occ);
            for (std::size_t ik = 0; ik < nk; ++ik)
            {
                int active = n_occ;
                if (periodic_filling)
                {
                    active = periodic_filling->active_columns(ik);
                    periodic_filling->scale_columns(ik, Ck[ik]);
                }
                occupied_product_k(Ck[ik], Ck[ik], active, Pk[ik]);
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
        [&] { dq = dq_out; },
        [&] {
            if (mu_ev)
                trial.screen(*periodic_filling, *mu_ev, eps_k, ao0, gam, dq, dq_out);
            dq = mixer.next(dq, dq_out);
        });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    SccResult out;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.n_occ = n_occ;
    out.kpts = kpts;
    if (orbitals)
    {
        // The response needs the accepted eigensystem, before the Pulay contraction consumes it.
        *orbitals = {std::move(Ck), std::move(Sk), std::move(eps_k)};
        return out;
    }

    // As at Γ, dq is the Mulliken output of the accepted P. Use those
    // same eigenpairs for the band sum and Pulay density. Another solve
    // at dq would produce a different P whose charges were never checked.
    double e_band_neps = periodic_filling ? periodic_filling->band_energy() : 0.;
    std::vector<CplxMatrix> Wk(nk);
    for (std::size_t ik = 0; ik < nk; ++ik)
    {
        const int active = periodic_filling ? periodic_filling->active_columns(ik) : n_occ;
        const auto& C = Ck[ik];
        auto& weighted = Lk[ik]; // reuse the overlap factor after the last solve
        for (int mu = 0; mu < n_ao; ++mu)
        {
            for (int o = 0; o < active; ++o)
                weighted(mu, o) = C(mu, o) * eps_k[ik][static_cast<std::size_t>(o)];
        }
        occupied_product_k(weighted, C, active, Wk[ik]);
        if (!periodic_filling)
        {
            for (int o = 0; o < n_occ; ++o)
                e_band_neps += kpts[ik].weight * 2.0 * eps_k[ik][static_cast<std::size_t>(o)];
        }
    }

    double e_band = 0;
    for (std::size_t ik = 0; ik < nk; ++ik)
        e_band += kpts[ik].weight * re_trace_product_k(Pk[ik], H0k[ik]);

    const double e_scc = gam.energy(dq);
    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic());

    out.energy = e_band + e_scc + e_rep;
    out.e_band = e_band_neps;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.dq = std::move(dq);
    out.spin.assign(static_cast<std::size_t>(n_at), 0.0);
    // No real Γ orbitals here — the multi-k analytic gradient consumes the
    // Bloch pair (P(k), W(k)) below instead.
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

    const auto kpts = electronic::sample_kpoints(k_points);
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

// Pack one Hermitian triangle by lattice translation. At fixed density
// the SCC term 1/2 (V_A + V_B) S_AB(T) is also a real image block.
// Only its Bloch phase depends on the point along the path.
namespace
{
struct BandEntry
{
    std::size_t index;
    double h, s, spin;
};
using ImageBlocks = std::map<std::array<int, 3>, std::vector<BandEntry>>;

ImageBlocks band_blocks(const Frame& frame, bool mio, std::span<const double> charge, std::span<const double> spin,
                        const std::vector<int>& offsets)
{
    const double reach = mio ? internal::Dftb0Lattice::cutoff() : internal::DftbImages::bond_cutoff();
    NeighborList<> neighbor(reach, 0.);
    FramePairs pairs(frame, neighbor);
    const auto ctx = pairs.context();
    const internal::DftbImages images(ctx, reach);
    const auto x = ctx.frame.span(kAtom_x);
    const auto y = ctx.frame.span(kAtom_y);
    const auto z = ctx.frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    const auto n = static_cast<std::size_t>(offsets.back());
    const double unit = mio ? 1. : units::kHartreeInEv;
    ImageBlocks blocks;
    auto& center = blocks[{}];
    linalg::RealMatrix h = xt::zeros<double>({8, 8});
    linalg::RealMatrix s = xt::zeros<double>({8, 8});
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int za = species[a];
        auto onsite = [&](const auto& element) {
            for (int i = offsets[a]; i < offsets[a + 1]; ++i)
            {
                const double energy = i == offsets[a] ? element.e_s : element.e_p;
                center.push_back({i * (n + 1), unit * energy + charge[a], 1., spin[a]});
            }
        };
        if (mio)
            onsite(internal::dftb2::element_row(za));
        else
            onsite(internal::element_3ob(za));

        images.for_each(a, reach * reach, [&](int b, double dx, double dy, double dz, double r2) {
            if (a < b)
                return;
            const int zb = species[b];
            const double r = std::sqrt(r2);
            if (mio)
            {
                if (r > internal::MioSkTable{za, zb}.cutoff())
                    return;
                h.fill(0.);
                s.fill(0.);
                internal::MioSketchPair{internal::dftb2::element_row(za), internal::dftb2::element_row(zb)}.add_block(
                    dx, dy, dz, r, h, s, 0, 4);
            }
            else
            {
                constexpr double scale = units::kAngstromInBohr;
                if (r * scale > internal::sk_cutoff_3ob(za, zb))
                    return;
                internal::fill_sk_block_3ob(internal::element_3ob(za), internal::element_3ob(zb), za, zb, scale * dx,
                                            scale * dy, scale * dz, scale * r, h, s, 0, 4);
            }
            const auto t = frame.box.to_fractional({dx + x[a] - x[b], dy + y[a] - y[b], dz + z[a] - z[b]});
            std::array<int, 3> image{};
            for (int k = 0; k < 3; ++k)
                image[k] = static_cast<int>(std::round(t[k]));
            auto& entries = blocks[image];
            for (int i = offsets[a]; i < offsets[a + 1]; ++i)
            {
                for (int j = offsets[b]; j < offsets[b + 1] && j <= i; ++j)
                {
                    const double overlap = s(i - offsets[a], 4 + j - offsets[b]);
                    const double hop = unit * h(i - offsets[a], 4 + j - offsets[b]);
                    entries.push_back({i * n + j, hop + .5 * (charge[a] + charge[b]) * overlap, overlap,
                                       .5 * (spin[a] + spin[b]) * overlap});
                }
            }
        });
    }
    return blocks;
}
} // namespace

void DFTB2::Workspace::freeze_bands(const Frame& frame, const internal::GammaLattice& gamma)
{
    const int count = frame.nlocal();
    auto& snapshot = band_frame.emplace(count);
    snapshot.box = frame.box;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::copy_n(frame.span(key).data(), count, snapshot.span(key).data());
    std::copy_n(frame.span(kAtom_atomic_number).data(), count, snapshot.span(kAtom_atomic_number).data());
    band_charge_ev.resize(count);
    band_spin_ev.resize(count);
    for (int a = 0; a < count; ++a)
    {
        band_charge_ev[a] = gamma.potential(owner->last_dq_, a);
        band_spin_ev[a] = atomic_w[a] * owner->last_spin_[a];
    }
}

std::vector<double> DFTB2::bands(std::span<const std::array<double, 3>> path) const
{
    const auto& w = *workspace_;
    if (boundary_ != DftbBoundary::lattice || !w.band_frame || last_charges().empty())
        throw std::logic_error("DFTB2 bands require a converged periodic calc_energy(frame)");
    if (path.empty())
        throw std::invalid_argument("DFTB2 bands need a nonempty path");
    for (const auto& point : path)
    {
        if (!std::ranges::all_of(point, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("DFTB2 bands need finite fractional coordinates");
    }

    const auto& frame = *w.band_frame;
    const bool mio = sk_set_ == DftbSkSet::MioSketch;
    std::vector<int> offsets(frame.nlocal() + 1);
    const auto species = frame.span(kAtom_atomic_number);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int z = species[a];
        offsets[a + 1] = offsets[a] + (mio ? internal::dftb2::element_row(z).n_ao : internal::element_3ob(z).n_ao);
    }
    const int n = offsets.back();
    const auto blocks = band_blocks(frame, mio, w.band_charge_ev, w.band_spin_ev, offsets);
    const int channels = multiplicity_ == 1 ? 1 : 2;
    std::vector<double> values(path.size() * channels * n);
    CplxMatrix h = xt::zeros<Cplx>({n, n});
    CplxMatrix s = xt::zeros<Cplx>({n, n});
    // JOBZ=N needs no quadratic eigenvector workspace. Leave space for
    // 64-column panels during tridiagonalization.
    const int lw = 65 * n, lr = n, li = 1;
    std::vector<Cplx> work(lw);
    std::vector<double> real(lr);
    int iwork = 0;
    for (std::size_t k = 0; k < path.size(); ++k)
    {
        auto point = path[k];
        for (double& x : point)
            x = std::remainder(x, 1.);
        CplxMatrix factor;
        for (int channel = 0; channel < channels; ++channel)
        {
            h.fill(0.);
            if (channel == 0)
                s.fill(0.);
            for (const auto& [image, entries] : blocks)
            {
                const auto phase = bloch_phase(point.data(), image[0], image[1], image[2]);
                for (const auto& entry : entries)
                {
                    h.data()[entry.index] += phase * (entry.h + (channel == 0 ? entry.spin : -entry.spin));
                    if (channel == 0)
                        s.data()[entry.index] += phase * entry.s;
                }
            }
            if (channel == 0)
                factor = overlap_factor_k(s);
            reduce_fock_k(h, factor);
            int info = 0;
            auto* eps = values.data() + (k * channels + channel) * n;
            zheevd_("N", "U", &n, reinterpret_cast<double*>(h.data()), &n, eps, reinterpret_cast<double*>(work.data()),
                    &lw, real.data(), &lr, &iwork, &li, &info);
            if (info != 0)
                throw std::runtime_error("DFTB2 bands: diagonalization failed");
        }
    }
    for (double& value : values)
        value = in_frame_units_(value);
    return values;
}

} // namespace ATV::cpu::semiempirical
