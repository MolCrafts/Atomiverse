/// @file src/cpu/semiempirical/dftb2_space_bloch.cpp
/// @brief Bloch orbitals of the mio tables on a k mesh, the frozen charge response and the band path.
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "dftb0_lattice.h"
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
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
using internal::dftb2::MioSystem;
using internal::dftb2::ScfPotential;
using internal::dftb2::ScfTerms;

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
void build_h0_s_k(const MioSystem& system, const double kappa[3], CplxMatrix& H0, CplxMatrix& S)
{
    const int n_at = system.atoms();
    const int n_ao = system.orbitals();
    const auto& el = system.elements;
    const auto& ao0 = system.first;
    const auto* x = system.x;
    const auto* y = system.y;
    const auto* z = system.z;
    H0 = xt::zeros<Cplx>({n_ao, n_ao});
    S = xt::zeros<Cplx>({n_ao, n_ao});
    const auto images = lattice_images_for(*system.box, el, /*periodic=*/true);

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
            const double rcut = system.table(a, b).cutoff();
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

void apply_shift_k(const CplxMatrix& h0, const CplxMatrix& s, std::span<const double> v, CplxMatrix& h)
{
    const auto n = v.size();
    h.resize(h0.shape());
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
            h(i, j) = h0(i, j) + 0.5 * (v[i] + v[j]) * s(i, j);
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

/// P = g L_occ R_occ†. The column-major view of the row-major result
/// is Pᵀ = g conj(R_occ) L_occᵀ. Read the occupied rows of each transpose
/// with the original leading dimension, including when n_occ is zero.
void occupied_product_k(const CplxMatrix& L, const CplxMatrix& R, int n_occ, CplxMatrix& P, double degeneracy = 2.)
{
    const int n = static_cast<int>(L.shape(0));
    P.resize(L.shape());
    const Cplx factor(degeneracy, 0);
    const Cplx zero(0, 0);
    zgemm_("C", "N", &n, &n, &n_occ, reinterpret_cast<const double*>(&factor),
           reinterpret_cast<const double*>(R.data()), &n, reinterpret_cast<const double*>(L.data()), &n,
           reinterpret_cast<const double*>(&zero), reinterpret_cast<double*>(P.data()), &n);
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
                                           const GammaLattice& gam, std::span<const double> dq,
                                           std::span<double> dq_out)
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

// Scale each column once. Both the Mulliken and Pulay contractions must
// use the occupations selected from the complete spectrum of this spin.
void mesh_density(const internal::Dftb2Filling& mesh, std::vector<CplxMatrix>& coefficients,
                  const std::vector<CplxMatrix>& overlap, std::vector<CplxMatrix>& density,
                  std::vector<double>& populations, double degeneracy)
{
    const int n = mesh.bands();
    populations.assign(n, 0.);
    for (std::size_t k = 0; k < mesh.points().size(); ++k)
    {
        mesh.scale_columns(k, coefficients[k]);
        occupied_product_k(coefficients[k], coefficients[k], mesh.active_columns(k), density[k], degeneracy);
        // Only diag(PS) enters Mulliken populations. Hermiticity
        // lets both rows stream contiguously.
        for (int mu = 0; mu < n; ++mu)
        {
            double population = 0;
            for (int nu = 0; nu < n; ++nu)
                population += (density[k](mu, nu) * std::conj(overlap[k](mu, nu))).real();
            populations[mu] += mesh.points()[k].weight * population;
        }
    }
}

void mesh_pulay(const internal::Dftb2Filling& mesh, const std::vector<CplxMatrix>& coefficients,
                const std::vector<std::vector<double>>& energies, std::vector<CplxMatrix>& scratch,
                std::vector<CplxMatrix>& weighted, double degeneracy)
{
    // Reuse the overlap factors after the last solve.
    for (std::size_t k = 0; k < mesh.points().size(); ++k)
    {
        const int active = mesh.active_columns(k);
        for (int mu = 0; mu < mesh.bands(); ++mu)
        {
            for (int o = 0; o < active; ++o)
                scratch[k](mu, o) = coefficients[k](mu, o) * energies[k][o];
        }
        occupied_product_k(scratch[k], coefficients[k], active, weighted[k], degeneracy);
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

} // namespace

DFTB2::Workspace::BlochSpace::BlochSpace(Workspace& workspace, const MioSystem& system,
                                         const internal::GammaLattice& gamma,
                                         const ATV::electronic::MonkhorstPack& mesh,
                                         internal::dftb2::Occupancy occupancy)
    : w_(workspace), gamma_(gamma), degeneracy_(occupancy.unrestricted ? 1. : 2.)
{
    const int n = system.orbitals();
    if (std::max(occupancy.n_alpha, occupancy.n_beta) > n)
        throw std::runtime_error("DFTB2 multi-k: electron count exceeds basis size");
    // Multiplicity fixes separate electron counts across the mesh.
    own_.reserve(2);
    auto add = [&](internal::Dftb2Filling* levels, int count) {
        const auto nk = levels->points().size();
        channels_.push_back({levels,
                             count,
                             std::vector<CplxMatrix>(nk),
                             std::vector<CplxMatrix>(nk),
                             std::vector<std::vector<double>>(nk),
                             {}});
    };
    if (w_.periodic_filling && !occupancy.unrestricted)
    {
        add(&*w_.periodic_filling, occupancy.n_alpha);
    }
    else
    {
        add(&own_.emplace_back(mesh, n, 0.), occupancy.n_alpha);
        if (occupancy.unrestricted)
            add(&own_.emplace_back(mesh, n, 0.), occupancy.n_beta);
    }

    const auto& k = points();
    h0_.resize(k.size());
    s_.resize(k.size());
    factor_.resize(k.size());
    phase_.resize(k.size());
    self_paired_.assign(k.size(), true);
    for (std::size_t i = 0; i < k.size(); ++i)
    {
        build_h0_s_k(system, k[i].frac, h0_[i], s_[i]);
        factor_[i] = overlap_factor_k(s_[i]);
        // A point with k = -k (mod 1) has no partner, so its own imaginary part must vanish.
        if (mesh.time_reversal)
        {
            self_paired_[i] = std::ranges::all_of(
                k[i].frac, [](double d) { return std::abs(2. * d - std::nearbyint(2. * d)) < 1e-12; });
        }
    }
    w_.trial.reset();
}

void DFTB2::Workspace::BlochSpace::solve(const ScfPotential& v, ScfTerms /*terms*/)
{
    for (std::size_t spin = 0; spin < channels_.size(); ++spin)
    {
        auto& channel = channels_[spin];
        for (std::size_t k = 0; k < h0_.size(); ++k)
        {
            CplxMatrix h;
            apply_shift_k(h0_[k], s_[k], spin == 0 ? v.alpha : v.beta, h);
            std::tie(channel.levels[k], channel.c[k]) =
                diagonalize_fock_k(h, factor_[k], channels_.size() == 1 ? w_.trial.orbitals(k) : nullptr);
            channel.filling->set_spectrum(k, channel.levels[k]);
        }
        mu_ = channel.filling->fill(channel.count);
        mesh_density(*channel.filling, channel.c, s_, channel.p, channel.population, degeneracy_);
    }
}

void DFTB2::Workspace::BlochSpace::populations(std::vector<double>& alpha, std::vector<double>& beta)
{
    alpha = channels_.front().population;
    if (channels_.size() > 1)
        beta = channels_.back().population;
}

void DFTB2::Workspace::BlochSpace::screen(std::span<const double> in, std::span<double> out)
{
    if (mu_ && channels_.size() == 1)
        w_.trial.screen(*channels_.front().filling, *mu_, channels_.front().levels, w_.basis.first, gamma_, in, out);
}

double DFTB2::Workspace::BlochSpace::core_energy() const
{
    double sum = 0.;
    for (std::size_t k = 0; k < h0_.size(); ++k)
    {
        for (const auto& channel : channels_)
            sum += points()[k].weight * re_trace_product_k(channel.p[k], h0_[k]);
    }
    return sum;
}

double DFTB2::Workspace::BlochSpace::band_energy() const
{
    // The filling reports a paired sum. Each spin contributes half of it.
    double sum = 0.;
    for (const auto& channel : channels_)
        sum += 0.5 * degeneracy_ * channel.filling->band_energy();
    return sum;
}

void DFTB2::Workspace::BlochSpace::prepare_gradient(const ScfPotential& v, ScfTerms /*terms*/)
{
    // The charges were checked against these eigenpairs. Another solve would give a different P.
    const int n = w_.basis.orbitals();
    m_.resize(h0_.size());
    std::vector<CplxMatrix> weighted(h0_.size());
    for (std::size_t spin = 0; spin < channels_.size(); ++spin)
    {
        auto& channel = channels_[spin];
        const auto shift = spin == 0 ? v.alpha : v.beta;
        // The overlap factors have no reader after the last solve.
        mesh_pulay(*channel.filling, channel.c, channel.levels, factor_, weighted, degeneracy_);
        for (std::size_t k = 0; k < h0_.size(); ++k)
        {
            auto& total = channels_.front().p[k];
            if (spin == 0)
                m_[k] = xt::zeros<Cplx>({n, n});
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    m_[k](i, j) += 0.5 * (shift[i] + shift[j]) * channel.p[k](i, j) - weighted[k](i, j);
                    if (spin == 1)
                        total(i, j) += channel.p[k](i, j);
                }
            }
        }
    }
    imaginary_ = 0.;
}

/// Substituting the Bloch sum of H0(k) into the band energy leaves real blocks
/// for each image, P(a,b,T) = sum_k w_k Re[P_ab(k) exp(-2 pi i k.n_T)], because
/// P(-k) = conj P(k). M has the same form.
void DFTB2::Workspace::BlochSpace::project(const std::array<int, 3>& image, int ia, int ib, int na, int nb, Block& p,
                                           Block& m)
{
    for (std::size_t k = 0; k < phase_.size(); ++k)
        phase_[k] = points()[k].weight * std::conj(bloch_phase(points()[k].frac, image[0], image[1], image[2]));
    for (int i = 0; i < na; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            Cplx sum_p;
            Cplx sum_m;
            double leftover_p = 0.;
            double leftover_m = 0.;
            for (std::size_t k = 0; k < phase_.size(); ++k)
            {
                const Cplx zp = channels_.front().p[k](ia + i, ib + j) * phase_[k];
                const Cplx zm = m_[k](ia + i, ib + j) * phase_[k];
                sum_p += zp;
                sum_m += zm;
                if (self_paired_[k])
                {
                    leftover_p += zp.imag();
                    leftover_m += zm.imag();
                }
            }
            p[nb * i + j] = sum_p.real();
            m[nb * i + j] = sum_m.real();
            imaginary_ = std::max({imaginary_, std::abs(leftover_p), std::abs(leftover_m)});
        }
    }
}

void DFTB2::Workspace::BlochSpace::finish_gradient() const
{
    constexpr double limit = 1e-9;
    if (imaginary_ > limit)
    {
        throw std::runtime_error("DFTB2 multi-k: Bloch density k-sum did not reduce to a real force (max |Im| " +
                                 std::to_string(imaginary_) + " > " + std::to_string(limit) +
                                 "); the ±k mesh is not time-reversal symmetric or P(k) is not Hermitian");
    }
}

internal::dftb2::BlochOrbitals DFTB2::Workspace::BlochSpace::release()
{
    auto& channel = channels_.front();
    return {std::move(channel.c), std::move(s_), std::move(channel.levels)};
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
        {
            onsite(internal::dftb2::element_row(za));
        }
        else
        {
            onsite(internal::element_3ob(za));
        }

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
            auto& entries = blocks[images.translation(a, b, dx, dy, dz)];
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
    // The lattice Hamiltonian sums images in all three directions.
    snapshot.box = Box(frame.box.cell());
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
    if (onsite_)
        throw std::invalid_argument("DFTB2: band paths do not support the on-site correction");
    if (!w.band_frame.has_value())
        throw std::logic_error("DFTB2 bands require a converged periodic calc_energy(frame)");
    const auto& frame = *w.band_frame;
    if (path.empty())
        throw std::invalid_argument("DFTB2 bands need a nonempty path");
    for (const auto& point : path)
    {
        if (!std::ranges::all_of(point, [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("DFTB2 bands need finite fractional coordinates");
    }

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
    const int lw = 65 * n;
    const int lr = n;
    constexpr int li = 1;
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
