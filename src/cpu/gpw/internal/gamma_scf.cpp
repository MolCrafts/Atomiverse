/// @file src/cpu/gpw/internal/gamma_scf.cpp
/// @brief Self-consistent GPW solution at the Γ point.
///
/// `GammaProblem` holds the matrices of the geometry and builds the
/// Hamiltonian of a density. Three solvers iterate it: `DensityMixing`
/// diagonalizes an extrapolated Hamiltonian, `ClosedShellOt` and `SpinOt`
/// minimize the energy with respect to the occupied orbitals.
#include "atomiverse/cpu/gpw/internal/scf_paths.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/ks_grid_build.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/ot.h"
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "atomiverse/cpu/linalg/density.h"
#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/linalg/pulay.h"

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::gpw::internal
{
namespace
{

using SpinPair = std::array<RealMatrix, 2>; ///< Alpha and beta, or one total matrix.

RealMatrix from_rows(const std::vector<double>& v, int n)
{
    RealMatrix m = RealMatrix::from_shape({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    std::size_t next = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
            m(i, j) = v[next++];
    }
    return m;
}

/// Σ_ij a_ij b_ij, by rows.
double contract(const RealMatrix& a, const RealMatrix& b)
{
    double t = 0.0;
    for (std::size_t i = 0; i < a.shape(0); ++i)
    {
        for (std::size_t j = 0; j < a.shape(1); ++j)
            t += a(i, j) * b(i, j);
    }
    return t;
}

double inner(const RealMatrix& a, const RealMatrix& b) { return xt::sum(a * b)(); }

double max_abs(const RealMatrix& m)
{
    double largest = 0.0;
    for (const double v : m)
        largest = std::max(largest, std::abs(v));
    return largest;
}

RealMatrix first_columns(const RealMatrix& C, int count) { return {xt::view(C, xt::all(), xt::range(0, count))}; }

/// Diagonalize F with the virtual levels raised by @p shift.
///
/// In the orthogonal basis the shift adds λ(1 − P'_occ), with P'_occ the
/// projector on the occupied orbitals @p C_prev. A wider gap stops occupied
/// and virtual orbitals from changing places between iterations. The shift has
/// no effect on the converged density.
RealMatrix orbitals_with_shift(const RealMatrix& F, const RealMatrix& X, const RealMatrix& S, const RealMatrix& C_prev,
                               int n_occ, double shift)
{
    if (shift <= 0.0 || C_prev.size() == 0)
        return std::get<1>(linalg::diagonalize_fock(F, X));
    RealMatrix Fp = xt::linalg::dot(xt::transpose(X), xt::linalg::dot(F, X));
    const RealMatrix occupied = xt::linalg::dot(xt::transpose(X), xt::linalg::dot(S, first_columns(C_prev, n_occ)));
    const RealMatrix projector = xt::linalg::dot(occupied, xt::transpose(occupied));
    for (std::size_t i = 0; i < Fp.shape(0); ++i)
    {
        Fp(i, i) += shift;
        for (std::size_t j = 0; j < Fp.shape(1); ++j)
            Fp(i, j) -= shift * projector(i, j);
    }
    return xt::linalg::dot(X, std::get<1>(xt::linalg::eigh(Fp)));
}

/// ⟨S²⟩ of a determinant: s_z(s_z+1) + N_β − Σ_ij |⟨φ_i^α|φ_j^β⟩|².
double spin_squared(const RealMatrix& C_alpha, const RealMatrix& C_beta, const RealMatrix& S, int n_alpha, int n_beta)
{
    const double sz = 0.5 * (n_alpha - n_beta);
    double overlap = 0.0;
    if (n_alpha > 0 && n_beta > 0)
    {
        const RealMatrix ab = xt::linalg::dot(xt::transpose(first_columns(C_alpha, n_alpha)),
                                              xt::linalg::dot(S, first_columns(C_beta, n_beta)));
        for (int i = 0; i < n_alpha; ++i)
        {
            for (int j = 0; j < n_beta; ++j)
                overlap += ab(i, j) * ab(i, j);
        }
    }
    return sz * (sz + 1.0) + n_beta - overlap;
}

/// One geometry at Γ: its fixed matrices, and the Hamiltonian of a density.
struct GammaProblem
{
    const GpwGeometry& geometry;
    const GpwDft& cfg;
    const IonicTerms& ions;
    GpwWorkspace& workspace;
    int nb;
    int spins;         ///< Number of spin channels.
    double degeneracy; ///< Electrons per filled orbital.
    int n_occ[2] = {0, 0};
    bool products; ///< Whether the density uses the product grids.
    bool trace;

    GammaMatrices m{};
    RealMatrix H_core;
    PlusUShells shells;
    std::vector<NetMullikenBlock> net_blocks; ///< +U on net populations.
    std::optional<linalg::CanonicalOrth> orth;
    double dispersion; ///< Of the atoms, or of the last density [Hartree].
    GpwResult result;

    GammaProblem(const GpwGeometry& geometry_, const GpwDft& cfg_, const IonicTerms& ions_, GpwWorkspace& workspace_);

    /// Transform to an orthonormal basis without the nearly dependent
    /// directions. A direct minimization needs it only for its result.
    const RealMatrix& orthogonalizer();

    /// Closed-shell or one-spin density of the first occupied columns of C.
    [[nodiscard]] RealMatrix density(const RealMatrix& C, int s) const
    {
        if (n_occ[s] == 0)
            return xt::zeros<double>({nb, nb});
        return linalg::build_density_matrix(C, n_occ[s], nb, degeneracy);
    }

    /// Fill @p H and the energy terms of the result from density @p P.
    /// @return Total energy without dispersion [Hartree].
    double build(const SpinPair& P, SpinPair& H);

    /// Orbitals, levels and density of the Hamiltonians @p H.
    void store_state(const SpinPair& H);

    /// Add the dispersion of the final density @p P.
    void add_dispersion(const RealMatrix& P);

    [[nodiscard]] std::vector<double> density_on_grid(const RealMatrix& P) const;

  private:
    void select_net_blocks_();
    double potential_(const SpinPair& P);
    void integrate_(SpinPair& H) const;
    double plus_u_(const SpinPair& P, SpinPair& H);
};

GammaProblem::GammaProblem(const GpwGeometry& geometry_, const GpwDft& cfg_, const IonicTerms& ions_,
                           GpwWorkspace& workspace_)
    : geometry(geometry_), cfg(cfg_), ions(ions_), workspace(workspace_), nb(geometry.ao.nb()),
      spins(cfg.is_uks() ? 2 : 1), degeneracy(cfg.is_uks() ? 1.0 : 2.0),
      n_occ{cfg.is_uks() ? cfg.n_alpha() : cfg.n_occ(), cfg.is_uks() ? cfg.n_beta() : 0},
      products(!geometry.product_grid.levels.empty()), trace(ATV::detail::environment("ATV_GPW_TRACE") != nullptr),
      shells(plus_u_shells(geometry.atoms, cfg.plus_u())), dispersion(ions.dispersion)
{
    StageTimer timer("[gpw setup]");
    m = gamma_matrices(geometry.ao, geometry.atoms, geometry.cell.data(), !cfg.nonperiodic(), cfg.local_pp_on_grid());
    H_core = m.T + m.V_pseudo;
    timer.mark("matrices");
    if (!shells.empty() && cfg.plus_u().front().projector == PlusUProjector::NetMulliken)
        select_net_blocks_();
}

void GammaProblem::select_net_blocks_()
{
    for (std::size_t a = 0; a < shells.z_of_atom.size(); ++a)
    {
        for (std::size_t k = 0; k < shells.slots.size(); ++k)
        {
            if (shells.z_keys[k] != shells.z_of_atom[a])
                continue;
            const int atom = static_cast<int>(a);
            const auto& [l, u_ha] = shells.slots[k];
            auto functions = ao_indices_for_shell(shells.tags, atom, l);
            if (functions.empty())
                throw std::invalid_argument("GPW: the basis has no shell for the net Mulliken DFT+U");
            const auto n = functions.size();
            net_blocks.emplace_back(std::move(functions), u_ha, m.S);
            result.plus_u_occupations.push_back({atom, l, xt::empty<double>({n, n}), xt::empty<double>({n, n})});
        }
    }
}

const RealMatrix& GammaProblem::orthogonalizer()
{
    if (orth)
        return orth->X;
    orth.emplace(m.S, cfg.lindep_threshold());
    // An overlap matrix cannot have a negative eigenvalue. A nearly dependent
    // basis gives zeros of either sign at the rounding level, so a larger one
    // means that the lattice sum lost images.
    if (orth->s_min < -1e-8)
    {
        throw std::runtime_error("GPW: the overlap matrix has the negative eigenvalue " + std::to_string(orth->s_min) +
                                 ", so its lattice sum is incomplete");
    }
    if (orth->n_dropped > 0)
    {
        spdlog::warn("GPW: the basis is nearly linearly dependent: dropped {} of {} directions (smallest overlap "
                     "eigenvalue {:.3e}, lindep_threshold {:.1e})",
                     orth->n_dropped, nb, orth->s_min, cfg.lindep_threshold());
    }
    const int needed = std::max(n_occ[0], n_occ[1]);
    if (std::cmp_greater(needed, orth->X.shape(1)))
    {
        throw std::runtime_error("GPW: " + std::to_string(needed) + " occupied orbitals exceed the " +
                                 std::to_string(orth->X.shape(1)) +
                                 " independent basis directions that lindep_threshold keeps");
    }
    return orth->X;
}

std::vector<double> GammaProblem::density_on_grid(const RealMatrix& P) const
{
    if (!products)
        return collocate_density(geometry.cbg, nb, to_rows(P));
    return multigrid_collocate_rho(geometry.product_grid, geometry.products, nb, to_rows(P), cfg.eps_default());
}

/// Density, electrostatic and exchange-correlation potential on the grid.
/// @return Energy of the local pseudopotential on the grid [Hartree].
double GammaProblem::potential_(const SpinPair& P)
{
    StageTimer timer("[gpw prof]");
    std::vector<double> rho;
    std::vector<double> rho_beta;
    if (spins == 2 && !products)
    {
        collocate_density_spin(geometry.cbg, nb, to_rows(P[0]), to_rows(P[1]), rho, rho_beta);
    }
    else
    {
        rho = density_on_grid(P[0]);
        if (spins == 2)
            rho_beta = density_on_grid(P[1]);
    }
    timer.mark("collocate");
    const auto nonlocal = nonlocal_correlation(cfg.dispersion());
    double e_local = 0.0;
    const auto take = [&](auto& ks) {
        e_local = ks.e_locgrid;
        result.e_es = ks.e_hartree - ions.self_energy + ions.overlap_energy;
        result.e_xc = ks.e_xc;
        if (nonlocal)
            dispersion = ks.e_nl_vdw;
        workspace.v_es = std::move(ks.v_es);
    };
    if (spins == 1)
    {
        auto ks = ks_grid_build_rks(geometry.grid, rho, ions.density, ions.local_potential, cfg.xc(), cfg.nonperiodic(),
                                    nonlocal);
        take(ks);
        workspace.veff = std::move(ks.veff);
    }
    else
    {
        auto ks = ks_grid_build_uks(geometry.grid, rho, rho_beta, ions.density, ions.local_potential, cfg.xc(),
                                    cfg.nonperiodic(), nonlocal);
        take(ks);
        workspace.veff_a = std::move(ks.veff_a);
        workspace.veff_b = std::move(ks.veff_b);
    }
    timer.mark("potential");
    return e_local;
}

/// H = core Hamiltonian + matrix of the grid potential.
void GammaProblem::integrate_(SpinPair& H) const
{
    if (spins == 2 && !products)
    {
        std::vector<double> alpha;
        std::vector<double> beta;
        integrate_potential_spin(geometry.cbg, nb, workspace.veff_a, workspace.veff_b, alpha, beta);
        H = {H_core + from_rows(alpha, nb), H_core + from_rows(beta, nb)};
        return;
    }
    const auto integrate = [&](const std::vector<double>& potential) -> RealMatrix {
        return H_core + from_rows(products ? multigrid_integrate_veff(geometry.product_grid, geometry.products, nb,
                                                                      potential, cfg.eps_default())
                                           : integrate_potential(geometry.cbg, nb, potential),
                                  nb);
    };
    H[0] = integrate(spins == 1 ? workspace.veff : workspace.veff_a);
    if (spins == 2)
        H[1] = integrate(workspace.veff_b);
}

/// Add the +U potential to H and return its energy [Hartree].
double GammaProblem::plus_u_(const SpinPair& P, SpinPair& H)
{
    double energy = 0.0;
    for (std::size_t k = 0; k < net_blocks.size(); ++k)
    {
        auto& q = result.plus_u_occupations[k];
        energy += net_blocks[k].apply(H[0], P[0], q.alpha);
        energy += net_blocks[k].apply(H[1], P[1], q.beta);
    }
    if (!net_blocks.empty())
        return energy;
    for (int s = 0; s < 2; ++s)
        energy += apply_dft_plus_u(H[s], P[s], m.S, shells.tags, shells.z_of_atom, shells.slots, shells.z_keys);
    return energy;
}

double GammaProblem::build(const SpinPair& P, SpinPair& H)
{
    const double e_local = potential_(P);
    StageTimer timer("[gpw prof]");
    integrate_(H);
    timer.mark("integrate");
    result.e_dftu = shells.empty() ? 0.0 : plus_u_(P, H);
    const RealMatrix sum = spins == 2 ? RealMatrix(P[0] + P[1]) : RealMatrix{};
    const RealMatrix& total = spins == 2 ? sum : P[0];
    result.e_kinetic = contract(total, m.T);
    result.e_nonlocal = 0.0;
    result.e_loc_sr = contract(total, m.V_pseudo) + e_local;
    return result.e_kinetic + result.e_loc_sr + result.e_es + result.e_xc + result.e_dftu;
}

void GammaProblem::store_state(const SpinPair& H)
{
    const auto store = [&](int s, RealMatrix& C, std::vector<double>& eps, RealMatrix& P) {
        auto [levels, orbitals] = linalg::diagonalize_fock(H[s], orthogonalizer());
        eps.assign(levels.begin(), levels.end());
        C = std::move(orbitals);
        P = linalg::build_density_matrix(C, n_occ[s], nb, degeneracy);
    };
    store(0, result.C, result.eps, result.P);
    result.S = m.S;
    if (spins == 2)
    {
        store(1, result.C_beta, result.eps_beta, result.P_beta);
        result.s2 = spin_squared(result.C, result.C_beta, m.S, n_occ[0], n_occ[1]);
    }
}

void GammaProblem::add_dispersion(const RealMatrix& P)
{
    if (needs_volumes(cfg.dispersion()))
    {
        dispersion = hirshfeld_dispersion_energy(geometry.grid, density_on_grid(P), geometry.atoms, !cfg.nonperiodic(),
                                                 cfg.dispersion(), result.volume_ratios);
    }
    result.e_disp = dispersion;
    result.e_total += dispersion;
}

// ── Density mixing ──────────────────────────────────────────────────────────

/// Diagonalize the Hamiltonian, extrapolated (DIIS) or not, and mix densities.
class DensityMixing
{
  public:
    /// @param P Initial density.
    /// @param C Orbitals that the first level shift counts as occupied.
    DensityMixing(GammaProblem& problem, SpinPair P, SpinPair C)
        : p_(problem), use_diis_(problem.cfg.diis_history() > 0), X_(problem.orthogonalizer()), P_(std::move(P)),
          C_(std::move(C)),
          diis_(use_diis_ ? problem.cfg.diis_history() : 1,
                problem.spins == 1 && problem.cfg.ngrids() > 1 ? ATV::gpw::internal::multigrid_diis_shift : 0.)
    {
    }

    void run(const ScfDrive& scf);

  private:
    double residual_();
    void extrapolate_();
    void diagonalize_();
    void update_density_();
    void finish_closed_shell_();
    void finish_spin_(bool converged);

    GammaProblem& p_;
    bool use_diis_;
    const RealMatrix& X_;
    SpinPair P_;
    SpinPair C_;
    SpinPair H_;
    SpinPair mixed_; ///< Extrapolated Hamiltonian.
    SpinPair error_;
    linalg::internal::DIISMixer diis_;
};

void DensityMixing::run(const ScfDrive& scf)
{
    const bool converged = scf(
        [&](double& e_total, double& residual, const double& previous_energy) {
            KsBuildStage::Op build = [&] {
                e_total = p_.build(P_, H_);
                p_.result.e_total = e_total;
                residual = residual_();
                if (p_.trace)
                {
                    std::fprintf(stderr, "[gpw] E=%.8f  dE=%.2e err=%.2e\n", e_total,
                                 std::isnan(previous_energy) ? 0.0 : std::abs(e_total - previous_energy), residual);
                }
            };
            MixStage::Op mix = [&] { extrapolate_(); };
            DiagonalizeStage::Op diagonalize = [&] { diagonalize_(); };
            DensityStage::Op density = [&] { update_density_(); };
            return std::make_tuple(std::move(build), std::move(mix), std::move(diagonalize), std::move(density));
        },
        p_.result);
    // The last density of an unconverged loop has no Hamiltonian yet.
    if (!converged)
        p_.result.e_total = p_.build(P_, H_);
    p_.store_state(H_);
    if (p_.spins == 1)
    {
        finish_closed_shell_();
    }
    else
    {
        finish_spin_(converged);
    }
}

/// Largest element of the commutator of H and P in the orthonormal basis.
double DensityMixing::residual_()
{
    double largest = 0.0;
    for (int s = 0; s < p_.spins; ++s)
    {
        diis_.error_into(H_[s], P_[s], p_.m.S, &X_, error_[s]);
        largest = std::max(largest, max_abs(error_[s]));
    }
    return largest;
}

void DensityMixing::extrapolate_()
{
    if (!use_diis_)
    {
        mixed_ = H_;
    }
    else if (p_.spins == 1)
    {
        mixed_[0] = diis_.step(H_[0], error_[0]);
    }
    else
    {
        // Both spins form one fixed point, so they share the coefficients.
        std::tie(mixed_[0], mixed_[1]) = diis_.step(H_[0], error_[0], H_[1], error_[1]);
    }
}

void DensityMixing::diagonalize_()
{
    if (p_.spins == 2 || p_.cfg.level_shift() > 0.0)
    {
        for (int s = 0; s < p_.spins; ++s)
            C_[s] = orbitals_with_shift(mixed_[s], X_, p_.m.S, C_[s], p_.n_occ[s], p_.cfg.level_shift());
        return;
    }
    // This route reuses the matrices of the mixer.
    const int rank = static_cast<int>(X_.shape(1));
    const auto [levels, rotation] = xt::linalg::eigh(diis_.working_fock(mixed_[0], X_));
    C_[0].resize(X_.shape());
    linalg::internal::cdiis_product('N', 'N', p_.nb, rank, rank, X_.data(), p_.nb, rotation.data(), rank, C_[0].data(),
                                    p_.nb);
}

void DensityMixing::update_density_()
{
    const double beta = p_.cfg.mix_beta();
    for (int s = 0; s < p_.spins; ++s)
    {
        RealMatrix next = linalg::build_density_matrix(C_[s], p_.n_occ[s], p_.nb, p_.degeneracy);
        if (use_diis_ && p_.shells.empty())
        {
            P_[s] = std::move(next);
            continue;
        }
        // With +U the potential depends on the occupations of single shells,
        // which the extrapolation of H alone lets oscillate.
        const double share = use_diis_ ? std::clamp(beta, 0.15, 0.6) : beta;
        P_[s] = (1.0 - share) * P_[s] + share * next;
    }
}

void DensityMixing::finish_closed_shell_()
{
    p_.result.H_ks = H_[0];
    // The published density is the one of the orbitals, not the one that built
    // the last potential.
    if (const auto nonlocal = nonlocal_correlation(p_.cfg.dispersion()))
    {
        p_.dispersion = nonlocal_vdw_on_grid(p_.geometry.grid, p_.density_on_grid(p_.result.P), *nonlocal,
                                             /*potential=*/false)
                            .energy;
    }
    p_.add_dispersion(p_.result.P);
}

void DensityMixing::finish_spin_(bool converged)
{
    GpwResult& r = p_.result;
    // Net populations are published for the returned density, with its energy.
    if (!p_.net_blocks.empty())
        r.e_total = p_.build({r.P, r.P_beta}, H_);
    if (!converged || !p_.net_blocks.empty())
        P_ = {r.P, r.P_beta};
    r.mulliken_spin =
        mulliken_spin_populations(P_[0], P_[1], p_.m.S, p_.shells.tags, static_cast<int>(p_.geometry.atoms.size()));
    p_.add_dispersion(P_[0] + P_[1]);
}

// ── Orbital transformation ──────────────────────────────────────────────────

// Both minimizers move along geodesics of the occupied space. A DIIS over the
// preconditioned gradients gives the first directions. It hands over to
// conjugate gradients when the gradient stops shrinking, and the last digits
// come from diagonalizations.
constexpr double kEnergyGap = 0.08; ///< Smallest virtual shift of the preconditioner [Hartree].
constexpr int kDiisDepth = 7;
constexpr double kDiisStep = 0.15;
constexpr int kDiisInverseEvery = 5; ///< Steps between preconditioners while DIIS runs.
constexpr int kDiisRestartEvery = 25;
constexpr double kGradientLimit = 1e-5; ///< [Hartree].

/// Minimum of the parabola with the value @p e0 and the slope @p slope at 0
/// and the value @p e1 at 1, or @p fallback when it has none.
double parabola_minimum(double e0, double e1, double slope, double fallback)
{
    const double curvature = 2.0 * (e1 - e0 - slope);
    const double step = curvature > 1e-300 ? -slope / curvature : fallback;
    return step > 0.0 ? step : fallback;
}

/// Longest conjugate-gradient step: shorter close to the minimum.
double longest_step(double gradient)
{
    if (gradient < 1e-2)
        return 0.5;
    return gradient < 5e-2 ? 1.0 : 2.0;
}

/// Closed shell: one Hamiltonian per iteration.
class ClosedShellOt
{
  public:
    /// @param C Initial orbitals; the first ones are occupied.
    /// @param max_steps Iteration limit of this solve.
    ClosedShellOt(GammaProblem& problem, const RealMatrix& C, int max_steps)
        : p_(problem), n_(problem.n_occ[0]), max_steps_(max_steps),
          C_(linalg::lowdin_orthonormalize(first_columns(C, n_), problem.m.S)),
          mixer_(std::max(problem.cfg.diis_history(), 1)), directions_(kDiisDepth, kDiisStep)
    {
    }

    void run(const OtDrive& ot);

  private:
    OtResidual measure_(int iter);
    OtResidual measure_mixing_(int iter);
    bool update_(int iter);
    void start_mixing_(int iter);
    bool mix_(int iter);
    void choose_method_(int iter);
    void use_conjugate_gradients_();
    void set_direction_();
    [[nodiscard]] double step_() const;
    void move_();

    GammaProblem& p_;
    int n_;
    int max_steps_;
    RealMatrix C_; ///< Occupied orbitals.
    SpinPair P_;
    SpinPair H_;
    double e_total_ = 0.0;
    double e_previous_ = 0.0;

    // Final mixing.
    linalg::internal::DIISMixer mixer_;
    RealMatrix error_;
    bool mixing_ = false;
    int mixing_start_ = 0;
    int mixing_limit_ = 0;

    // Minimization.
    OtOrbitalDiis directions_;
    std::optional<OtPrecondSingleInverse> inverse_;
    RealMatrix gradient_;
    RealMatrix preconditioned_;
    RealMatrix previous_preconditioned_;
    RealMatrix direction_;
    double slope_ = 0.0;
    double norm_ = 0.0; ///< Largest element of the gradient.
    double previous_norm_ = 1e300;
    double previous_product_ = 1.0;
    double step_scale_ = 1.0;
    bool conjugate_ = false; ///< Conjugate gradients instead of DIIS.
    bool has_previous_ = false;
    int rises_ = 0;
    int stalls_ = 0;
};

void ClosedShellOt::run(const OtDrive& ot)
{
    bool gave_up = false;
    const bool converged = ot([&](int iter) { return mixing_ ? measure_mixing_(iter) : measure_(iter); },
                              [&](int iter) {
                                  gave_up = update_(iter);
                                  return gave_up;
                              },
                              p_.result);
    RealMatrix P = p_.density(C_, 0);
    p_.result.e_total = e_total_;
    p_.store_state(H_);
    p_.result.H_ks = std::move(H_[0]);
    if (converged || gave_up)
        p_.result.P = P;
    p_.add_dispersion(P);
}

OtResidual ClosedShellOt::measure_(int iter)
{
    if (iter == 0)
    {
        P_[0] = p_.density(C_, 0);
        e_total_ = p_.build(P_, H_);
    }
    p_.result.iters = iter + 1;
    p_.result.e_total = e_total_;
    gradient_ = linalg::band_gradient(H_[0], p_.m.S, C_);
    norm_ = max_abs(gradient_);
    if (p_.trace)
    {
        std::fprintf(stderr, "[gpw OT %2d] E=%.8f dE=%.2e gnorm=%.2e mode=%s\n", iter, e_total_,
                     std::abs(e_total_ - e_previous_), norm_, conjugate_ ? "CG" : "DIIS");
    }
    return {norm_, kGradientLimit};
}

OtResidual ClosedShellOt::measure_mixing_(int iter)
{
    e_total_ = p_.build(P_, H_);
    p_.result.iters = iter + 1;
    p_.result.e_total = e_total_;
    error_ = linalg::diis_error(H_[0], P_[0], p_.m.S, p_.orthogonalizer());
    const double residual = max_abs(error_);
    if (p_.trace)
    {
        std::fprintf(stderr, "[gpw OT %2d] E=%.8f dE=%.2e err=%.2e mode=mixing\n", iter, e_total_,
                     std::abs(e_total_ - e_previous_), residual);
    }
    return {residual, p_.cfg.residual_tol()};
}

bool ClosedShellOt::update_(int iter)
{
    // Close to the minimum the mixing of Hamiltonians needs fewer builds.
    constexpr double kMixingGradient = 2.0;
    if (!mixing_ && iter > 0 && norm_ < kMixingGradient)
        start_mixing_(iter);
    if (mixing_)
        return mix_(iter);
    if (!inverse_ || iter % (conjugate_ ? 1 : kDiisInverseEvery) == 0)
        inverse_.emplace(H_[0], p_.m.S, C_, kEnergyGap);
    const OtPrecondSingleInverse& inverse = *inverse_;
    choose_method_(iter);
    previous_norm_ = norm_;
    e_previous_ = e_total_;
    preconditioned_ = linalg::s_tangent(C_, p_.m.S, inverse.apply(gradient_));
    set_direction_();
    move_();
    return false;
}

void ClosedShellOt::start_mixing_(int iter)
{
    constexpr int kMixingSteps = 30;
    mixing_ = true;
    mixing_start_ = iter;
    mixing_limit_ = std::min(kMixingSteps, max_steps_ - iter);
    P_[0] = p_.density(C_, 0);
    error_ = linalg::diis_error(H_[0], P_[0], p_.m.S, p_.orthogonalizer());
}

/// One diagonalization of the extrapolated Hamiltonian.
/// @return Whether the step limit is reached.
bool ClosedShellOt::mix_(int iter)
{
    e_previous_ = e_total_;
    if (p_.cfg.diis_history() > 0)
    {
        const RealMatrix H = mixer_.step(H_[0], error_);
        const RealMatrix C = orbitals_with_shift(H, p_.orthogonalizer(), p_.m.S, C_, n_, p_.cfg.level_shift());
        C_ = linalg::lowdin_orthonormalize(first_columns(C, n_), p_.m.S);
        P_[0] = p_.density(C_, 0);
    }
    else
    {
        C_ = occupied_eigenvectors(H_[0], p_.m.S, n_);
        P_[0] = 0.5 * P_[0] + 0.5 * p_.density(C_, 0);
    }
    return iter - mixing_start_ + 1 >= mixing_limit_;
}

void ClosedShellOt::use_conjugate_gradients_()
{
    conjugate_ = true;
    has_previous_ = false;
    directions_.reset();
    step_scale_ = 1.0;
}

void ClosedShellOt::choose_method_(int iter)
{
    if (iter == 0)
        return;
    if (!conjugate_)
    {
        if (iter % kDiisRestartEvery == 0)
            directions_.reset();
        stalls_ = norm_ > 0.98 * previous_norm_ ? stalls_ + 1 : 0;
        if (stalls_ >= 3)
            use_conjugate_gradients_();
    }
    // A clearly larger gradient means that the old directions mislead.
    if (conjugate_ && norm_ > 1.2 * previous_norm_)
        has_previous_ = false;
}

void ClosedShellOt::set_direction_()
{
    const RealMatrix& S = p_.m.S;
    const RealMatrix& z = preconditioned_;
    if (!conjugate_)
    {
        direction_ = linalg::s_tangent(C_, S, directions_.direction(gradient_, step_scale_ * z));
    }
    else
    {
        if (has_previous_)
        {
            const double beta = std::max(0.0, inner(gradient_, z - previous_preconditioned_) / previous_product_);
            direction_ = linalg::s_tangent(C_, S, -z + beta * direction_);
        }
        else
        {
            direction_ = -z;
        }
        previous_preconditioned_ = z;
        previous_product_ = inner(gradient_, z);
        if (previous_product_ < 1e-300)
            previous_product_ = 1.0;
        has_previous_ = true;
    }
    slope_ = inner(gradient_, direction_);
    if (slope_ >= 0.0)
    {
        direction_ = -z;
        slope_ = inner(gradient_, direction_);
    }
}

double ClosedShellOt::step_() const
{
    if (!conjugate_)
        return kDiisStep * step_scale_;
    const auto band_energy = [&](const RealMatrix& C) { return 2.0 * inner(C, xt::linalg::dot(H_[0], C)); };
    const double at_start = band_energy(C_);
    const double at_end = band_energy(ot_parameterize(C_, direction_, p_.m.S));
    return std::min(parabola_minimum(at_start, at_end, slope_, kDiisStep), longest_step(norm_));
}

/// Build the Hamiltonian of the moved orbitals. Keep it when the energy falls,
/// or when a DIIS step raises it by little; shorten the next step otherwise.
void ClosedShellOt::move_()
{
    const RealMatrix& S = p_.m.S;
    RealMatrix C = linalg::lowdin_orthonormalize(ot_parameterize(C_, step_() * direction_, S), S);
    SpinPair H;
    const double e = p_.build({p_.density(C, 0), RealMatrix{}}, H);
    const bool falls = e <= e_total_ + 1e-8;
    const bool rises_little = !conjugate_ && e < e_total_ + 0.05 * std::abs(e_total_);
    if (falls || rises_little)
    {
        H_ = std::move(H);
        e_total_ = e;
        C_ = std::move(C);
    }
    if (falls)
    {
        rises_ = 0;
        if (step_scale_ < 1.0)
            step_scale_ = std::min(1.0, step_scale_ * 1.2);
        return;
    }
    ++rises_;
    step_scale_ *= 0.5;
    if (!conjugate_ && (rises_ >= 2 || !rises_little))
    {
        use_conjugate_gradients_();
        rises_ = 0;
    }
}

/// Two spin channels: one step for both, with a line search on the energy.
class SpinOt
{
  public:
    /// @param C Initial orbitals; the first ones are occupied.
    SpinOt(GammaProblem& problem, const SpinPair& C);
    void run(const OtDrive& ot);

  private:
    template <class Step>
    void for_each_filled_(Step step) const
    {
        for (int s = 0; s < 2; ++s)
        {
            if (p_.n_occ[s] > 0)
                step(s);
        }
    }
    [[nodiscard]] double sum_inner_(const SpinPair& a, const SpinPair& b) const
    {
        double sum = 0.0;
        for_each_filled_([&](int s) { sum += inner(a[s], b[s]); });
        return sum;
    }
    [[nodiscard]] double band_energy_(const SpinPair& C) const
    {
        double sum = 0.0;
        for_each_filled_([&](int s) { sum += inner(C[s], xt::linalg::dot(H_[s], C[s])); });
        return sum;
    }
    [[nodiscard]] SpinPair densities_(const SpinPair& C) const { return {p_.density(C[0], 0), p_.density(C[1], 1)}; }
    [[nodiscard]] SpinPair moved_(double step) const;

    OtResidual measure_(int iter);
    void update_(int iter);
    void choose_method_(int iter);
    void use_conjugate_gradients_();
    void mix_();
    void set_direction_();
    void line_search_();

    GammaProblem& p_;
    double limit_; ///< Largest gradient of a converged state [Hartree].
    SpinPair C_;   ///< Occupied orbitals.
    SpinPair H_;
    double e_total_ = 0.0;
    double e_previous_ = 0.0;

    OtOrbitalDiis directions_[2] = {OtOrbitalDiis(kDiisDepth, kDiisStep), OtOrbitalDiis(kDiisDepth, kDiisStep)};
    std::optional<OtPrecondSingleInverse> inverse_[2];
    SpinPair gradient_;
    SpinPair preconditioned_;
    SpinPair previous_preconditioned_;
    SpinPair direction_;
    double slope_ = 0.0;
    double norm_ = 0.0;
    double previous_norm_ = 1e300;
    double previous_product_ = 1.0;
    bool conjugate_ = false;
    bool has_previous_ = false;
    int stalls_ = 0;
};

SpinOt::SpinOt(GammaProblem& problem, const SpinPair& C)
    : p_(problem),
      // The +U potential can leave a floor in the gradient at a stable energy.
      limit_(problem.shells.empty() ? kGradientLimit : 1e-2)
{
    for_each_filled_([&](int s) { C_[s] = linalg::lowdin_orthonormalize(first_columns(C[s], p_.n_occ[s]), p_.m.S); });
}

void SpinOt::run(const OtDrive& ot)
{
    ot([&](int iter) { return measure_(iter); },
       [&](int iter) {
           update_(iter);
           return false;
       },
       p_.result);
    GpwResult& r = p_.result;
    r.e_total = e_total_;
    p_.store_state(H_);
    r.mulliken_spin =
        mulliken_spin_populations(r.P, r.P_beta, p_.m.S, p_.shells.tags, static_cast<int>(p_.geometry.atoms.size()));
    p_.add_dispersion(r.P + r.P_beta);
}

OtResidual SpinOt::measure_(int iter)
{
    if (iter == 0)
        e_total_ = p_.build(densities_(C_), H_);
    if (iter % (conjugate_ ? 1 : kDiisInverseEvery) == 0)
        for_each_filled_([&](int s) { inverse_[s].emplace(H_[s], p_.m.S, C_[s], kEnergyGap); });
    if (iter > 0 && iter % kDiisRestartEvery == 0 && !conjugate_)
        for_each_filled_([&](int s) { directions_[s].reset(); });
    p_.result.iters = iter + 1;
    p_.result.e_total = e_total_;
    norm_ = 0.0;
    for_each_filled_([&](int s) {
        gradient_[s] = linalg::band_gradient(H_[s], p_.m.S, C_[s], 1.0);
        norm_ = std::max(norm_, max_abs(gradient_[s]));
    });
    if (p_.trace)
    {
        std::fprintf(stderr, "[gpw OT %2d] E=%.8f dE=%.2e gnorm=%.2e mode=%s\n", iter, e_total_,
                     std::abs(e_total_ - e_previous_), norm_, conjugate_ ? "CG" : "DIIS");
    }
    const bool energy_decides = !p_.shells.empty() && iter >= 5;
    return {norm_, energy_decides ? std::numeric_limits<double>::infinity() : limit_};
}

void SpinOt::update_(int iter)
{
    // Diagonalizations finish the solve. With +U they would leave the
    // potential of the shells behind the density.
    constexpr double kMixingGradient = 1e-2;
    choose_method_(iter);
    previous_norm_ = norm_;
    e_previous_ = e_total_;
    if (p_.shells.empty() && iter > 0 && norm_ < kMixingGradient)
    {
        mix_();
        return;
    }
    for_each_filled_(
        [&](int s) { preconditioned_[s] = linalg::s_tangent(C_[s], p_.m.S, inverse_[s]->apply(gradient_[s])); });
    set_direction_();
    line_search_();
}

void SpinOt::use_conjugate_gradients_()
{
    conjugate_ = true;
    has_previous_ = false;
    for (auto& history : directions_)
        history.reset();
}

/// DIIS over two spins stops far from the minimum, so it only starts the solve.
void SpinOt::choose_method_(int iter)
{
    constexpr int kDiisSteps = 7;
    if (iter == 0)
        return;
    if (!conjugate_)
    {
        stalls_ = norm_ > 0.98 * previous_norm_ ? stalls_ + 1 : 0;
        if (stalls_ >= 2 || iter >= kDiisSteps)
            use_conjugate_gradients_();
    }
    if (conjugate_ && norm_ > 1.2 * previous_norm_)
        has_previous_ = false;
}

/// Mix the density with the one of the current eigenvectors.
void SpinOt::mix_()
{
    const auto set_eigenvectors = [&] {
        for_each_filled_([&](int s) { C_[s] = occupied_eigenvectors(H_[s], p_.m.S, p_.n_occ[s]); });
    };
    SpinPair P = densities_(C_);
    set_eigenvectors();
    const SpinPair next = densities_(C_);
    // Mixing damps an oscillation that a nearly converged state does not have.
    const double share = norm_ < 10.0 * limit_ ? 1.0 : 0.5;
    for (int s = 0; s < 2; ++s)
        P[s] = (1.0 - share) * P[s] + share * next[s];
    e_total_ = p_.build(P, H_);
    // The next gradient is then the one of the new Hamiltonian.
    set_eigenvectors();
    has_previous_ = false;
}

void SpinOt::set_direction_()
{
    const RealMatrix& S = p_.m.S;
    const SpinPair& z = preconditioned_;
    if (!conjugate_)
    {
        for_each_filled_(
            [&](int s) { direction_[s] = linalg::s_tangent(C_[s], S, directions_[s].direction(gradient_[s], z[s])); });
    }
    else
    {
        double beta = 0.0;
        if (has_previous_)
        {
            double change = 0.0;
            for_each_filled_([&](int s) { change += inner(gradient_[s], z[s] - previous_preconditioned_[s]); });
            beta = std::max(0.0, change / previous_product_);
        }
        for_each_filled_([&](int s) {
            direction_[s] =
                has_previous_ ? linalg::s_tangent(C_[s], S, -z[s] + beta * direction_[s]) : RealMatrix(-z[s]);
        });
        previous_preconditioned_ = z;
        previous_product_ = sum_inner_(gradient_, z);
        if (previous_product_ < 1e-300)
            previous_product_ = 1.0;
        has_previous_ = true;
    }
    slope_ = sum_inner_(gradient_, direction_);
    if (slope_ >= 0.0)
    {
        for_each_filled_([&](int s) { direction_[s] = -z[s]; });
        slope_ = sum_inner_(gradient_, direction_);
    }
}

SpinPair SpinOt::moved_(double step) const
{
    SpinPair C;
    for_each_filled_([&](int s) {
        C[s] = linalg::lowdin_orthonormalize(ot_parameterize(C_[s], step * direction_[s], p_.m.S), p_.m.S);
    });
    return C;
}

/// Shorten the step until the energy decreases enough. The last trial leaves
/// its Hamiltonian in place.
void SpinOt::line_search_()
{
    constexpr double kDecrease = 1e-4;
    constexpr int kTrials = 50;
    SpinPair C;
    for_each_filled_([&](int s) { C[s] = ot_parameterize(C_[s], direction_[s], p_.m.S); });
    double step = std::min(parabola_minimum(band_energy_(C_), band_energy_(C), slope_, 1.0), longest_step(norm_));
    int trial = 0;
    for (;; ++trial)
    {
        C = moved_(step);
        SpinPair H;
        const double e = p_.build(densities_(C), H);
        if (e <= e_total_ + kDecrease * step * slope_ || trial + 1 == kTrials)
        {
            H_ = std::move(H);
            e_total_ = e;
            break;
        }
        const double excess = e - e_total_ - slope_ * step;
        const double shorter = excess > 1e-300 ? -slope_ * step * step / (2.0 * excess) : 0.5 * step;
        step = std::min(std::max(shorter, 0.1 * step), 0.5 * step);
    }
    C_ = std::move(C);
    // Several trials mean that the DIIS directions are bad.
    if (!conjugate_ && trial >= 2)
        use_conjugate_gradients_();
}

// ── Initial state ───────────────────────────────────────────────────────────

void check_guess(const RealMatrix& P, int nb, const char* name)
{
    if (std::cmp_not_equal(P.shape(0), nb) || std::cmp_not_equal(P.shape(1), nb))
    {
        throw std::invalid_argument(std::string("GpwDft: ") + name + " has the shape " + std::to_string(P.shape(0)) +
                                    "x" + std::to_string(P.shape(1)) + ", but the basis has " + std::to_string(nb) +
                                    " functions");
    }
}

/// Move density between the spins on the atoms with an initial moment.
void polarize(const GammaProblem& p, SpinPair& P)
{
    const auto& moments = p.cfg.atom_spin_guess();
    if (moments.empty())
        return;
    if (moments.size() != p.geometry.atoms.size())
        throw std::invalid_argument("GpwDft: atom_spin_guess size must be 0 or n_atoms");
    constexpr double kShare = 0.15;
    for (int i = 0; i < p.nb; ++i)
    {
        const double moment = moments[p.shells.tags[i].atom];
        if (moment == 0.0)
            continue;
        const double shift = kShare * moment * 0.5 * (P[0](i, i) + P[1](i, i));
        P[0](i, i) = std::max(P[0](i, i) + shift, 0.0);
        P[1](i, i) = std::max(P[1](i, i) - shift, 0.0);
    }
}

struct InitialState
{
    SpinPair P;
    SpinPair C; ///< The first columns are occupied.
};

InitialState initial_state(GammaProblem& p, const GammaGuess& guess)
{
    InitialState state;
    if (guess.P != nullptr)
    {
        check_guess(*guess.P, p.nb, "guess_P");
        state.P[0] = *guess.P;
        if (p.spins == 2)
        {
            if (guess.P_beta == nullptr)
                throw std::invalid_argument("GpwDft: a density guess with two spins needs guess_P_beta");
            check_guess(*guess.P_beta, p.nb, "guess_P_beta");
            state.P[1] = *guess.P_beta;
        }
        if (p.cfg.use_ot())
        {
            // The most occupied natural orbitals are the last columns.
            for (int s = 0; s < p.spins; ++s)
            {
                const auto natural = linalg::natural_orbitals(state.P[s], p.m.S, p.orthogonalizer()).second;
                const auto last = static_cast<int>(natural.shape(1));
                state.C[s] = xt::view(natural, xt::all(), xt::range(last - p.n_occ[s], last));
            }
            return state;
        }
        if (!(p.cfg.level_shift() > 0.0))
            return state;
    }
    const bool has_orbitals =
        guess.C != nullptr && std::cmp_equal(guess.C->shape(0), p.nb) && std::cmp_equal(guess.C->shape(1), p.nb);
    state.C[0] = has_orbitals ? *guess.C : std::get<1>(linalg::diagonalize_fock(p.H_core, p.orthogonalizer()));
    if (p.spins == 2)
        state.C[1] = state.C[0];
    if (guess.P == nullptr)
    {
        for (int s = 0; s < p.spins; ++s)
            state.P[s] = linalg::build_density_matrix(state.C[s], p.n_occ[s], p.nb, p.degeneracy);
        if (p.spins == 2)
            polarize(p, state.P);
    }
    return state;
}

/// Energy and Hamiltonian of the given density, without a new density.
void evaluate_density(GammaProblem& p, const GammaGuess& guess)
{
    if (guess.P == nullptr || (p.spins == 2 && guess.P_beta == nullptr))
    {
        throw std::invalid_argument(
            "GpwDft: max_iter == 0 evaluates a given density, so it needs guess_P for each spin");
    }
    if (p.cfg.use_ot())
        throw std::invalid_argument("GpwDft: max_iter == 0 does not combine with the orbital transformation");
    const SpinPair P = initial_state(p, guess).P;
    SpinPair H;
    GpwResult& r = p.result;
    r.e_total = p.build(P, H);
    r.P = P[0];
    r.H_ks = std::move(H[0]);
    r.S = p.m.S;
    if (p.spins == 2)
    {
        r.P_beta = P[1];
        r.H_ks_beta = std::move(H[1]);
    }
    r.converged = true;
    r.iters = 0;
    p.add_dispersion(p.spins == 2 ? RealMatrix(P[0] + P[1]) : P[0]);
}

} // namespace

GpwResult solve_gamma(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace,
                      const GammaGuess& guess, int max_steps, const ScfDrive& scf, const OtDrive& ot)
{
    GammaProblem p(geometry, cfg, ions, workspace);
    if (cfg.max_iter() == 0)
    {
        evaluate_density(p, guess);
        return std::move(p.result);
    }
    InitialState start = initial_state(p, guess);
    if (!cfg.use_ot())
    {
        DensityMixing(p, std::move(start.P), std::move(start.C)).run(scf);
    }
    else if (p.spins == 1)
    {
        ClosedShellOt(p, start.C[0], max_steps).run(ot);
    }
    else
    {
        SpinOt(p, start.C).run(ot);
    }
    return std::move(p.result);
}

} // namespace ATV::cpu::gpw::internal
