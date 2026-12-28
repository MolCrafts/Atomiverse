/// @file src/cpu/gpw/internal/kpoint_scf.cpp
/// @brief Self-consistent GPW solution on a k-point sampling.
///
/// The Bloch matrices S, T and V of the pseudopotential are fixed by the
/// geometry. The density of all k points gives one potential on the grid, and
/// that potential gives one Hamiltonian per k point. One class covers the
/// closed shell, with one channel of two electrons per orbital, and two spin
/// channels with one electron per orbital.
#include "atomiverse/cpu/gpw/internal/scf_paths.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/internal/environment.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/gamma_matrices.h"
#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/ks_grid_build.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/ot.h"
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"
#include "atomiverse/cpu/gpw/internal/stage_timer.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"
#include "atomiverse/electronic/smearing.h"

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::gpw::internal
{
namespace
{

using Cplx = std::complex<double>;
using BlochMatrices = std::vector<CplxMatrix>;                   ///< One matrix per k point.
using SpinMatrices = std::vector<BlochMatrices>;                 ///< One set per spin channel.
using SpinBands = std::vector<std::vector<std::vector<double>>>; ///< [channel][k point][band].

/// The k points of this process, and the sums over all processes.
struct KRanks
{
    int rank = 0;
    int nprocs = 1;
    bool active = false; ///< Whether there is more than one process.

    static KRanks world()
    {
        KRanks ranks;
#ifdef ATV_HAS_MPI
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (initialized)
        {
            MPI_Comm_rank(MPI_COMM_WORLD, &ranks.rank);
            MPI_Comm_size(MPI_COMM_WORLD, &ranks.nprocs);
            ranks.active = ranks.nprocs > 1;
        }
#endif
        return ranks;
    }

    void sum(std::span<double> values) const
    {
#ifdef ATV_HAS_MPI
        if (active)
        {
            MPI_Allreduce(MPI_IN_PLACE, values.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
        }
#else
        (void)values;
#endif
    }

    [[nodiscard]] double max(double value) const
    {
#ifdef ATV_HAS_MPI
        if (active)
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        return value;
    }

    /// Give every process the matrices of all k points.
    void share(BlochMatrices& matrices, std::size_t nb) const
    {
#ifdef ATV_HAS_MPI
        if (!active)
            return;
        for (std::size_t k = 0; k < matrices.size(); ++k)
        {
            const int owner = static_cast<int>(k) % nprocs;
            if (rank != owner)
                matrices[k].resize({nb, nb});
            MPI_Bcast(reinterpret_cast<double*>(matrices[k].data()), static_cast<int>(2 * nb * nb), MPI_DOUBLE, owner,
                      MPI_COMM_WORLD);
        }
#else
        (void)matrices;
        (void)nb;
#endif
    }

    /// Give every process the band energies of all k points.
    void share(std::vector<std::vector<double>>& energies, std::size_t max_bands) const
    {
#ifdef ATV_HAS_MPI
        if (!active || max_bands == 0)
            return;
        const std::size_t nk = energies.size();
        std::vector<double> packed(nk * max_bands, 0.0);
        std::vector<int> count(nk, 0);
        for (std::size_t k = static_cast<std::size_t>(rank); k < nk; k += static_cast<std::size_t>(nprocs))
        {
            count[k] = static_cast<int>(energies[k].size());
            std::copy(energies[k].begin(), energies[k].end(),
                      packed.begin() + static_cast<std::ptrdiff_t>(k * max_bands));
        }
        sum(packed);
        MPI_Allreduce(MPI_IN_PLACE, count.data(), static_cast<int>(nk), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        for (std::size_t k = 0; k < nk; ++k)
        {
            const auto first = packed.begin() + static_cast<std::ptrdiff_t>(k * max_bands);
            energies[k].assign(first, first + count[k]);
        }
#else
        (void)energies;
        (void)max_bands;
#endif
    }
};

/// Re Tr(P M).
double trace(const CplxMatrix& P, const CplxMatrix& M)
{
    const std::size_t n = P.shape(0);
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
            s += (P(i, j) * M(j, i)).real();
    }
    return s;
}

/// Re Tr(a† b).
double inner(const CplxMatrix& a, const CplxMatrix& b)
{
    double s = 0.0;
    for (std::size_t i = 0; i < a.shape(0); ++i)
    {
        for (std::size_t j = 0; j < a.shape(1); ++j)
            s += (std::conj(a(i, j)) * b(i, j)).real();
    }
    return s;
}

double max_abs(const CplxMatrix& m)
{
    double largest = 0.0;
    for (const Cplx v : m)
        largest = std::max(largest, std::abs(v));
    return largest;
}

/// Columns [first, first + count) of C; columns past the end are zero.
CplxMatrix columns(const CplxMatrix& C, std::size_t first, std::size_t count)
{
    CplxMatrix out = xt::zeros<Cplx>({C.shape(0), count});
    const std::size_t available = std::min(count, C.shape(1) - first);
    for (std::size_t mu = 0; mu < C.shape(0); ++mu)
    {
        for (std::size_t o = 0; o < available; ++o)
            out(mu, o) = C(mu, first + o);
    }
    return out;
}

/// Σ_o f_o Re ⟨c_o|H|c_o⟩.
double band_energy(const CplxMatrix& H, const CplxMatrix& C, const std::vector<double>& occupation)
{
    const std::size_t nb = C.shape(0);
    double total = 0.0;
    for (std::size_t o = 0; o < C.shape(1); ++o)
    {
        if (!(std::abs(occupation[o]) > 1e-14))
            continue;
        double e = 0.0;
        for (std::size_t mu = 0; mu < nb; ++mu)
        {
            Cplx hc(0, 0);
            for (std::size_t nu = 0; nu < nb; ++nu)
                hc += H(mu, nu) * C(nu, o);
            e += (std::conj(C(mu, o)) * hc).real();
        }
        total += occupation[o] * e;
    }
    return total;
}

/// Löwdin orthonormalization that accepts a spin channel without orbitals.
CplxMatrix orthonormal(const CplxMatrix& C, const CplxMatrix& S)
{
    return C.shape(1) == 0 ? C : linalg::lowdin_orthonormalize_k(C, S);
}

class KpointScf
{
  public:
    KpointScf(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace);

    GpwResult run(const BlochGuess& guess, const ScfDrive& scf, const OtDrive& ot);

  private:
    /// The result fields of one spin channel.
    struct Published
    {
        std::vector<std::vector<double>>& energies;
        std::vector<CplxMatrix>& C;
        std::vector<std::vector<Cplx>>& C_occupied;
        std::vector<std::vector<double>>& occupations;
        std::vector<CplxMatrix>& P;
        std::vector<CplxMatrix>& H;
    };
    Published published_(int s)
    {
        if (s == 0)
            return {res_.eps_k, res_.C_k, res_.C_occ_k, res_.f_k, res_.P_k, res_.H_ks_k};
        return {res_.eps_k_beta, res_.C_k_beta, res_.C_occ_k_beta, res_.f_k_beta, res_.P_k_beta, res_.H_ks_k_beta};
    }

    void check_guess_(const std::vector<CplxMatrix>& guess, const char* name) const;
    void assemble_operators_();
    void orthogonalize_basis_();

    [[nodiscard]] CplxMatrix core_hamiltonian_(int ik) const { return T_[ik] + V_pseudo_[ik]; }
    [[nodiscard]] CplxMatrix filled_density_(const CplxMatrix& C, int s) const
    {
        return occupied_density_k(C, std::vector<double>(static_cast<std::size_t>(n_occ_[s]), degeneracy_));
    }
    [[nodiscard]] const std::vector<double>& potential_(int s) const
    {
        if (spins_ == 1)
            return ws_.veff;
        return s == 0 ? ws_.veff_a : ws_.veff_b;
    }

    [[nodiscard]] std::vector<double> density_on_grid_(const BlochMatrices& P) const;
    SpinBands fill_(const SpinBands& energies);
    double build_hamiltonian_(const SpinMatrices& P);
    double plus_u_energy_(const SpinMatrices& P);
    [[nodiscard]] CplxMatrix grid_matrix_(int s, int ik, const std::vector<std::vector<double>>& cells) const;
    [[nodiscard]] std::vector<std::vector<double>> potential_cells_(int s) const;
    [[nodiscard]] SpinMatrices all_hamiltonians_() const;

    void start_(const BlochGuess& guess);
    void start_thermal_();
    void start_cold_();
    void start_from_(const BlochGuess& guess);

    void evaluate_density_(const BlochGuess& guess);
    void mix_densities_(const ScfDrive& scf);
    double residual_norm_();
    void diagonalize_();
    void update_density_();
    void minimize_plus_u_(const OtDrive& ot);
    void minimize_(const OtDrive& ot);
    void refresh_occupations_();
    bool move_to_lowest_orbitals_();
    void density_of_orbitals_();
    OtResidual measure_gradient_(int iter);
    void search_direction_();
    [[nodiscard]] double trial_step_() const;
    void line_search_(double step);

    void store_mesh_();
    void store_orbitals_();
    void finish_();

    const GpwGeometry& geometry_;
    const GpwDft& cfg_;
    const IonicTerms& ions_;
    GpwWorkspace& ws_;
    KRanks ranks_ = KRanks::world();
    int nb_;
    int nk_;
    int spins_;         ///< Number of spin channels.
    double degeneracy_; ///< Electrons per filled orbital.
    int n_occ_[2] = {0, 0};
    std::vector<double> weights_;
    bool products_; ///< Whether the density uses the product grids.
    bool trace_;

    BlochMatrices S_;
    BlochMatrices T_;
    BlochMatrices V_pseudo_;
    std::vector<KOrth> orth_;
    int min_rank_ = 0; ///< Fewest independent basis directions of any k point.

    bool smear_;
    double width_ha_;
    double n_electrons_;
    double fermi_ = 0.0;
    double n_filled_ = 0.0;
    double entropy_ = 0.0;

    PlusUShells shells_;
    linalg::RealMatrix V_plus_u_[2];
    bool has_plus_u_potential_ = false;

    SpinMatrices P_;
    SpinMatrices H_;
    SpinMatrices C_; ///< All orbitals while mixing, the active ones in OT.
    SpinBands occupations_;

    // Mixing.
    std::vector<KDiis> diis_;
    SpinMatrices errors_;
    SpinBands energies_;

    // Orbital transformation.
    int n_active_[2] = {0, 0};
    SpinMatrices gradient_;
    SpinMatrices preconditioned_;
    SpinMatrices previous_preconditioned_;
    SpinMatrices direction_;
    double previous_norm_ = 1.0;
    bool has_direction_ = false;
    double stationary_energy_ = std::numeric_limits<double>::infinity(); ///< Lowest one that was left [Ha].
    bool hamiltonian_is_current_ = false;
    double slope_ = 0.0;
    double e_total_ = 0.0;
    double e_previous_ = 0.0;

    GpwResult res_;
};

KpointScf::KpointScf(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace)
    : geometry_(geometry), cfg_(cfg), ions_(ions), ws_(workspace), nb_(geometry.ao.nb()),
      nk_(static_cast<int>(geometry.kpoints.size())), spins_(cfg.is_uks() ? 2 : 1),
      degeneracy_(cfg.is_uks() ? 1.0 : 2.0),
      n_occ_{cfg.is_uks() ? cfg.n_alpha() : cfg.n_occ(), cfg.is_uks() ? cfg.n_beta() : 0},
      products_(!geometry.product_grid.levels.empty()),
      trace_(ATV::detail::environment("ATV_GPW_TRACE") != nullptr && ranks_.rank == 0),
      smear_(cfg.smearing() != ATV::electronic::Smearing::none),
      width_ha_(smear_ ? cfg.degauss() * 0.5 : 0.0), // Ry → Ha
      n_electrons_(degeneracy_ * n_occ_[0] + degeneracy_ * n_occ_[1]),
      shells_(plus_u_shells(geometry.atoms, cfg.plus_u()))
{
    weights_.reserve(geometry.kpoints.size());
    for (const electronic::KPoint& k : geometry.kpoints)
        weights_.push_back(k.weight);
    const auto spins = static_cast<std::size_t>(spins_);
    const auto nk = static_cast<std::size_t>(nk_);
    P_.assign(spins, BlochMatrices(nk));
    H_.assign(spins, BlochMatrices(nk));
    C_.assign(spins, BlochMatrices(nk));
    occupations_.assign(spins, std::vector<std::vector<double>>(nk));
    res_.n_kpts = nk_;
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
        ++res_.n_kpts_local;
}

GpwResult KpointScf::run(const BlochGuess& guess, const ScfDrive& scf, const OtDrive& ot)
{
    if (spins_ == 2 && (guess.P == nullptr) != (guess.P_beta == nullptr))
        throw std::invalid_argument("GPW k points: a density guess needs both spin channels");
    if (guess.P != nullptr)
        check_guess_(*guess.P, "guess_P_k");
    if (guess.P_beta != nullptr)
        check_guess_(*guess.P_beta, "guess_P_k_beta");

    assemble_operators_();
    if (cfg_.max_iter() == 0)
    {
        evaluate_density_(guess);
        return std::move(res_);
    }
    start_(guess);
    if (!cfg_.use_ot())
    {
        mix_densities_(scf);
    }
    else if (!shells_.empty() && !smear_)
    {
        minimize_plus_u_(ot);
    }
    else
    {
        minimize_(ot);
    }
    finish_();
    return std::move(res_);
}

void KpointScf::check_guess_(const std::vector<CplxMatrix>& guess, const char* name) const
{
    if (static_cast<int>(guess.size()) != nk_)
    {
        throw std::invalid_argument(std::string("GPW k points: ") + name + " has " + std::to_string(guess.size()) +
                                    " densities for " + std::to_string(nk_) + " k points");
    }
    const auto nb = static_cast<std::size_t>(nb_);
    for (std::size_t k = 0; k < guess.size(); ++k)
    {
        if (guess[k].shape(0) != nb || guess[k].shape(1) != nb)
        {
            throw std::invalid_argument(std::string("GPW k points: ") + name + "[" + std::to_string(k) +
                                        "] does not have the basis size " + std::to_string(nb_));
        }
    }
}

// ── Operators of the geometry ───────────────────────────────────────────────

void KpointScf::assemble_operators_()
{
    StageTimer timer("[gpw setup k]", ranks_.rank == 0);
    const auto& basis = geometry_.ao.basis;
    const auto& radii = geometry_.ao.radii;
    const int* images = geometry_.ao.mimg;
    const double* cell = geometry_.cell.data();
    const double eps = cfg_.local_pp_on_grid() ? 0 : cfg_.eps_default();
    build_overlap_kinetic_k(basis, radii, cell, images, kBuildScreen, geometry_.kpoints, S_, T_, eps);
    timer.mark("ST_k");
    V_pseudo_.assign(static_cast<std::size_t>(nk_), CplxMatrix(xt::zeros<Cplx>({nb_, nb_})));
    add_nonlocal_kb_k(V_pseudo_, basis, geometry_.atoms, radii, cell, images, kBuildScreen, geometry_.kpoints, eps);
    if (!cfg_.local_pp_on_grid())
        add_local_k(V_pseudo_, basis, geometry_.atoms, cell, geometry_.kpoints, eps);
    timer.mark("Vnl_k");
    orthogonalize_basis_();
    timer.mark("orth_k");
}

/// Drop the nearly dependent Bloch directions of each k point.
void KpointScf::orthogonalize_basis_()
{
    const int needed = std::max(n_occ_[0], n_occ_[1]);
    orth_.reserve(S_.size());
    min_rank_ = nb_;
    for (std::size_t k = 0; k < S_.size(); ++k)
    {
        orth_.emplace_back(S_[k], cfg_.lindep_threshold());
        const int rank = static_cast<int>(orth_.back().X.shape(1));
        min_rank_ = std::min(min_rank_, rank);
        if (needed > rank)
        {
            throw std::runtime_error("GPW k points: " + std::to_string(needed) + " occupied orbitals exceed the " +
                                     std::to_string(rank) + " independent basis directions at k point " +
                                     std::to_string(k));
        }
    }
}

// ── Density, occupations and Hamiltonian ────────────────────────────────────

/// Density of one spin channel summed over all k points.
std::vector<double> KpointScf::density_on_grid_(const BlochMatrices& P) const
{
    if (products_)
    {
        auto cells = build_bloch_density_stack(geometry_, P, static_cast<std::size_t>(ranks_.rank),
                                               static_cast<std::size_t>(ranks_.nprocs));
        for (auto& cell : cells)
            ranks_.sum(cell);
        return multigrid_collocate_rho_cells(geometry_.product_grid, geometry_.products, nb_, cells,
                                             cfg_.eps_default());
    }
    std::vector<double> rho(static_cast<std::size_t>(geometry_.grid.npts()), 0.0);
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
        collocate_density_k(geometry_.kbg, ik, P[ik], weights_[ik], rho);
    ranks_.sum(rho);
    return rho;
}

/// Occupations of the given spectrum with one Fermi level for all channels.
/// Updates the Fermi level, the electron count and the entropy.
SpinBands KpointScf::fill_(const SpinBands& energies)
{
    const auto kind = cfg_.smearing();
    const int order = cfg_.mp_order();
    std::vector<AccReal> spectrum;
    std::vector<AccReal> spectrum_weights;
    for (int ik = 0; ik < nk_; ++ik)
    {
        for (const auto& channel : energies)
        {
            spectrum.insert(spectrum.end(), channel[ik].begin(), channel[ik].end());
            spectrum_weights.insert(spectrum_weights.end(), channel[ik].size(), weights_[ik]);
        }
    }
    fermi_ = ATV::electronic::find_fermi_level(spectrum, spectrum_weights, n_electrons_, width_ha_, kind, order,
                                               degeneracy_);
    n_filled_ = 0.0;
    entropy_ = 0.0;
    SpinBands occupations(energies.size(), std::vector<std::vector<double>>(static_cast<std::size_t>(nk_)));
    for (int ik = 0; ik < nk_; ++ik)
    {
        for (std::size_t s = 0; s < energies.size(); ++s)
        {
            const std::vector<AccReal> bands(energies[s][ik].begin(), energies[s][ik].end());
            const std::vector<AccReal> w(bands.size(), weights_[ik]);
            const auto fill = ATV::electronic::fill_occupations(bands, w, fermi_, width_ha_, kind, order, degeneracy_);
            n_filled_ += fill.n_occ;
            entropy_ += fill.entropy;
            occupations[s][ik].assign(fill.occ.begin(), fill.occ.end());
        }
    }
    return occupations;
}

/// The potential of channel @p s on every image cell of the product grids, or
/// nothing when the grid holds the Bloch functions themselves.
std::vector<std::vector<double>> KpointScf::potential_cells_(int s) const
{
    if (!products_)
        return {};
    return multigrid_integrate_veff_cells(geometry_.product_grid, geometry_.products, nb_, potential_(s),
                                          cfg_.eps_default());
}

CplxMatrix KpointScf::grid_matrix_(int s, int ik, const std::vector<std::vector<double>>& cells) const
{
    return products_ ? phase_bloch_potential(nb_, cells, geometry_.bloch_cell_phases[ik])
                     : integrate_potential_k(geometry_.kbg, ik, potential_(s));
}

/// Fill the Hamiltonians and the energy terms at density @p P.
/// @return Total energy, or the free energy with smearing [Hartree].
double KpointScf::build_hamiltonian_(const SpinMatrices& P)
{
    StageTimer timer("[gpw prof k]", ranks_.rank == 0);
    const auto nonlocal = nonlocal_correlation(cfg_.dispersion());
    const std::vector<double> rho = density_on_grid_(P[0]);
    const std::vector<double> rho_beta = spins_ == 2 ? density_on_grid_(P[1]) : std::vector<double>{};
    timer.mark("collocate");
    double e_local = 0.0;
    const auto take = [&](auto& ks) {
        e_local = ks.e_locgrid;
        res_.e_es = ks.e_hartree - ions_.self_energy + ions_.overlap_energy;
        res_.e_xc = ks.e_xc;
        ws_.v_es = std::move(ks.v_es);
    };
    if (spins_ == 1)
    {
        auto ks = ks_grid_build_rks(geometry_.grid, rho, ions_.density, ions_.local_potential, cfg_.xc(),
                                    /*nonperiodic=*/false, nonlocal);
        take(ks);
        ws_.veff = std::move(ks.veff);
    }
    else
    {
        auto ks = ks_grid_build_uks(geometry_.grid, rho, rho_beta, ions_.density, ions_.local_potential, cfg_.xc(),
                                    /*nonperiodic=*/false, nonlocal);
        take(ks);
        ws_.veff_a = std::move(ks.veff_a);
        ws_.veff_b = std::move(ks.veff_b);
    }
    timer.mark("potential");

    std::vector<std::vector<double>> cells[2];
    for (int s = 0; s < spins_; ++s)
        cells[s] = potential_cells_(s);
    double one_electron[2] = {0.0, 0.0}; // kinetic, pseudopotential matrix
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
            H_[s][ik] = core_hamiltonian_(ik) + grid_matrix_(s, ik, cells[s]);
        const CplxMatrix sum = spins_ == 2 ? CplxMatrix(P[0][ik] + P[1][ik]) : CplxMatrix{};
        const CplxMatrix& total = spins_ == 2 ? sum : P[0][ik];
        one_electron[0] += weights_[ik] * trace(total, T_[ik]);
        one_electron[1] += weights_[ik] * trace(total, V_pseudo_[ik]);
    }
    ranks_.sum(one_electron);
    timer.mark("integrate");

    res_.e_dftu = shells_.empty() ? 0.0 : plus_u_energy_(P);
    res_.e_kinetic = one_electron[0];
    res_.e_nonlocal = 0.0;
    res_.e_loc_sr = one_electron[1] + e_local;
    res_.e_entropy = smear_ ? -width_ha_ * entropy_ : 0.0;
    const double e_ks = res_.e_kinetic + res_.e_loc_sr + res_.e_es + res_.e_xc + res_.e_dftu;
    return e_ks + res_.e_entropy;
}

/// Add the +U potential to the Hamiltonians and return its energy.
double KpointScf::plus_u_energy_(const SpinMatrices& P)
{
    const auto apply = [&](int s, const BlochMatrices& P_spin) {
        return apply_dft_plus_u_k(H_[s], P_spin, S_, weights_, ranks_.rank, ranks_.nprocs, ranks_.active, shells_.tags,
                                  shells_.z_of_atom, shells_.slots, shells_.z_keys, &V_plus_u_[s]);
    };
    has_plus_u_potential_ = true;
    if (spins_ == 2)
    {
        const double alpha = apply(0, P[0]);
        return alpha + apply(1, P[1]);
    }
    // A closed shell is two equal channels of half the density.
    BlochMatrices half(P[0].size());
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
        half[ik] = 0.5 * P[0][ik];
    return 2.0 * apply(0, half);
}

/// The Hamiltonians of the last potential at all k points, on every process.
SpinMatrices KpointScf::all_hamiltonians_() const
{
    SpinMatrices H(static_cast<std::size_t>(spins_), BlochMatrices(static_cast<std::size_t>(nk_)));
    for (int s = 0; s < spins_; ++s)
    {
        const auto cells = potential_cells_(s);
        for (int ik = 0; ik < nk_; ++ik)
        {
            H[s][ik] = core_hamiltonian_(ik) + grid_matrix_(s, ik, cells);
            if (has_plus_u_potential_)
                add_dftu_potential_cplx(H[s][ik], V_plus_u_[s], S_[ik]);
        }
    }
    return H;
}

// ── Initial density ─────────────────────────────────────────────────────────

void KpointScf::start_(const BlochGuess& guess)
{
    if (cfg_.use_ot())
    {
        // Smeared orbitals span the whole basis, so that the minimum is the
        // one of a full diagonalization.
        for (int s = 0; s < spins_; ++s)
        {
            n_active_[s] = smear_ ? min_rank_ : n_occ_[s];
            for (auto& f : occupations_[s])
                f.assign(static_cast<std::size_t>(n_active_[s]), degeneracy_);
        }
        if (std::max(n_active_[0], n_active_[1]) < 1)
            throw std::runtime_error("GPW k points: the orbital transformation needs at least one orbital");
    }
    if (guess.P != nullptr && !(cfg_.use_ot() && smear_))
    {
        start_from_(guess);
    }
    else if (smear_ && !cfg_.use_ot() && spins_ == 1)
    {
        start_thermal_();
    }
    else
    {
        // Two spin channels keep their own fillings here: one Fermi level for
        // equal Hamiltonians would remove the initial spin polarization.
        start_cold_();
    }
}

/// Fill the orbitals of the core Hamiltonian with one Fermi level. Integer
/// fillings can split a degenerate shell and start long charge oscillations.
void KpointScf::start_thermal_()
{
    SpinBands energies(1, std::vector<std::vector<double>>(static_cast<std::size_t>(nk_)));
    for_each_k(ranks_.rank, nk_, ranks_.nprocs,
               [&](int ik) { std::tie(energies[0][ik], P_[0][ik]) = diagonalize_k(core_hamiltonian_(ik), orth_[ik]); });
    ranks_.share(energies[0], static_cast<std::size_t>(nb_));
    const SpinBands f = fill_(energies);
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) { P_[0][ik] = occupied_density_k(P_[0][ik], f[0][ik]); });
}

/// Fill the lowest orbitals of the core Hamiltonian.
void KpointScf::start_cold_()
{
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) {
        const CplxMatrix C = diagonalize_k(core_hamiltonian_(ik), orth_[ik]).second;
        for (int s = 0; s < spins_; ++s)
        {
            P_[s][ik] = filled_density_(C, s);
            if (cfg_.use_ot())
                C_[s][ik] = orthonormal(columns(C, 0, static_cast<std::size_t>(n_active_[s])), S_[ik]);
        }
    });
}

/// Start from the given densities. The orbital transformation takes their most
/// occupied natural orbitals.
void KpointScf::start_from_(const BlochGuess& guess)
{
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) {
        for (int s = 0; s < spins_; ++s)
        {
            P_[s][ik] = (s == 0 ? *guess.P : *guess.P_beta)[ik];
            if (!cfg_.use_ot())
                continue;
            const CplxMatrix natural = natural_orbitals_k(P_[s][ik], S_[ik], orth_[ik]).second;
            const auto n = static_cast<std::size_t>(n_occ_[s]);
            // Occupations ascend, so the last columns are the occupied ones.
            C_[s][ik] = orthonormal(columns(natural, natural.shape(1) - n, n), S_[ik]);
        }
    });
}

// ── One evaluation at a given density ───────────────────────────────────────

/// Energy and Hamiltonians at the given densities, without a new density.
void KpointScf::evaluate_density_(const BlochGuess& guess)
{
    if (guess.P == nullptr)
        throw std::invalid_argument("GPW k points: max_iter == 0 evaluates a given density, so it needs a guess");
    if (cfg_.use_ot())
        throw std::invalid_argument("GPW k points: max_iter == 0 does not combine with the orbital transformation");
    if (smear_)
        throw std::invalid_argument("GPW k points: max_iter == 0 does not combine with smearing");
    P_[0] = *guess.P;
    if (spins_ == 2)
        P_[1] = *guess.P_beta;
    res_.e_total = build_hamiltonian_(P_);
    SpinMatrices H = all_hamiltonians_();
    store_mesh_();
    for (int s = 0; s < spins_; ++s)
    {
        const Published out = published_(s);
        out.H = std::move(H[s]);
        out.P = P_[s];
    }
    res_.S_k = S_;
    res_.converged = true;
    res_.iters = 0;
    finish_();
}

// ── Density mixing ──────────────────────────────────────────────────────────

void KpointScf::mix_densities_(const ScfDrive& scf)
{
    const bool use_diis = cfg_.diis_history() > 0;
    const auto nk = static_cast<std::size_t>(nk_);
    errors_.assign(H_.size(), BlochMatrices(nk));
    energies_.assign(H_.size(), std::vector<std::vector<double>>(nk));
    for (int s = 0; use_diis && s < spins_; ++s)
    {
        diis_.emplace_back(cfg_.diis_history(), weights_, [ranks = ranks_](double* values, int count) {
            ranks.sum({values, static_cast<std::size_t>(count)});
        });
    }
    scf(
        [&](double& e_total, double& residual, const double& previous_energy) {
            KsBuildStage::Op build = [&] {
                e_total = build_hamiltonian_(P_);
                res_.e_total = e_total;
                residual = residual_norm_();
                if (trace_)
                {
                    std::fprintf(stderr, "[gpw k] E=%.8f  dE=%.2e err=%.2e mu=%.6f Ne=%.6f (nk=%d spins=%d)\n", e_total,
                                 std::isnan(previous_energy) ? 0.0 : std::abs(e_total - previous_energy), residual,
                                 fermi_, smear_ ? n_filled_ : n_electrons_, nk_, spins_);
                }
            };
            MixStage::Op mix = [&] {
                for (std::size_t s = 0; s < diis_.size(); ++s)
                    H_[s] = diis_[s].step(H_[s], errors_[s]);
            };
            DiagonalizeStage::Op diagonalize = [&] { diagonalize_(); };
            DensityStage::Op density = [&] { update_density_(); };
            return std::make_tuple(std::move(build), std::move(mix), std::move(diagonalize), std::move(density));
        },
        res_);
}

/// Largest element of the commutators of H and P over all k points.
double KpointScf::residual_norm_()
{
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) {
        for (int s = 0; s < spins_; ++s)
            errors_[s][ik] = k_diis_error(H_[s][ik], P_[s][ik], S_[ik], orth_[ik].X);
    });
    double largest = 0.0;
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
            largest = std::max(largest, max_abs(errors_[s][ik]));
    }
    return ranks_.max(largest);
}

void KpointScf::diagonalize_()
{
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) {
        for (int s = 0; s < spins_; ++s)
            std::tie(energies_[s][ik], C_[s][ik]) = diagonalize_k(H_[s][ik], orth_[ik]);
    });
    for (int s = 0; smear_ && s < spins_; ++s)
        ranks_.share(energies_[s], static_cast<std::size_t>(nb_));
}

void KpointScf::update_density_()
{
    if (smear_)
        occupations_ = fill_(energies_);
    const bool use_diis = cfg_.diis_history() > 0;
    for_each_k(ranks_.rank, nk_, ranks_.nprocs, [&](int ik) {
        for (int s = 0; s < spins_; ++s)
        {
            CplxMatrix next =
                smear_ ? occupied_density_k(C_[s][ik], occupations_[s][ik]) : filled_density_(C_[s][ik], s);
            if (use_diis && shells_.empty())
            {
                P_[s][ik] = std::move(next);
                continue;
            }
            // With +U the potential depends on the occupations of single
            // shells, which the extrapolation of H alone lets oscillate.
            const double share = use_diis ? std::clamp(cfg_.mix_beta(), 0.15, 0.6) : cfg_.mix_beta();
            P_[s][ik] = (1.0 - share) * P_[s][ik] + share * next;
        }
    });
}

// ── Orbital transformation ──────────────────────────────────────────────────

/// Integer occupations with +U: minimize the band energy of a fixed
/// Hamiltonian, then rebuild it. The gradient of the total energy is not the
/// one of a fixed Hamiltonian here, which stalls a joint line search.
void KpointScf::minimize_plus_u_(const OtDrive& ot)
{
    constexpr double kInnerTolerance = 1e-7;
    constexpr int kInnerSteps = 80;
    ot(
        [&](int iter) -> OtResidual {
            density_of_orbitals_();
            e_total_ = build_hamiltonian_(P_);
            res_.iters = iter + 1;
            res_.e_total = e_total_;
            const double change = std::abs(e_total_ - e_previous_);
            if (trace_)
            {
                std::fprintf(stderr, "[gpw k OT+U %2d] E=%.8f  U=%.4f  dE=%.2e (nk=%d spins=%d)\n", iter, e_total_,
                             res_.e_dftu, change, nk_, spins_);
            }
            // The inner solves have their own limit; the energy decides.
            return {change, std::numeric_limits<double>::infinity()};
        },
        [&](int /*iter*/) {
            e_previous_ = e_total_;
            for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
            {
                for (int s = 0; s < spins_; ++s)
                {
                    if (n_active_[s] > 0)
                    {
                        C_[s][ik] =
                            ot_minimize_fixed_k(H_[s][ik], S_[ik], T_[ik], C_[s][ik], kInnerTolerance, kInnerSteps).C;
                    }
                }
            }
            density_of_orbitals_();
            return false;
        },
        res_);
}

/// Minimize the total (free) energy with one conjugate-gradient step for all
/// k points and spins per iteration.
void KpointScf::minimize_(const OtDrive& ot)
{
    previous_preconditioned_.assign(H_.size(), BlochMatrices(static_cast<std::size_t>(nk_)));
    direction_ = previous_preconditioned_;
    ot([&](int iter) { return measure_gradient_(iter); },
       [&](int /*iter*/) {
           e_previous_ = e_total_;
           search_direction_();
           line_search_(trial_step_());
           return false;
       },
       res_);
}

void KpointScf::density_of_orbitals_()
{
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
            P_[s][ik] = occupied_density_k(C_[s][ik], occupations_[s][ik]);
    }
}

/// Fill the eigenvectors of the Hamiltonian within the space of the orbitals
/// anew when the occupations are smeared. Equal occupations do not depend on
/// the choice of orbitals in that space.
void KpointScf::refresh_occupations_()
{
    if (!smear_)
        return;
    SpinBands energies(H_.size(), std::vector<std::vector<double>>(static_cast<std::size_t>(nk_)));
    for (int s = 0; s < spins_; ++s)
    {
        for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
        {
            // The conjugate directions belong to these orbitals.
            std::vector<CplxMatrix*> attached;
            if (has_direction_ && n_active_[s] > 0)
                attached = {&direction_[s][ik], &previous_preconditioned_[s][ik]};
            energies[s][ik] = diagonalize_subspace_k(C_[s][ik], H_[s][ik], S_[ik], attached);
        }
        ranks_.share(energies[s], static_cast<std::size_t>(n_active_[s]));
    }
    occupations_ = fill_(energies);
}

/// The gradient also vanishes when a lower orbital is empty that symmetry
/// keeps out of the occupied space, as the orbitals of the core Hamiltonian
/// can. Put the electrons into the lowest orbitals of the current Hamiltonian
/// then, unless an earlier move from such a state did not lower the energy.
/// @return Whether the orbitals changed.
bool KpointScf::move_to_lowest_orbitals_()
{
    constexpr double kExcess = 1e-6; // of the band energy of one k point [Ha]
    SpinMatrices lowest(H_.size(), BlochMatrices(static_cast<std::size_t>(nk_)));
    double excess = 0.0;
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
        {
            const auto n = static_cast<std::size_t>(n_active_[s]);
            if (n == 0)
                continue;
            const auto [energies, C] = diagonalize_k(H_[s][ik], orth_[ik]);
            const double bands =
                std::accumulate(energies.begin(), energies.begin() + static_cast<std::ptrdiff_t>(n), 0.0);
            excess = std::max(excess, band_energy(H_[s][ik], C_[s][ik], std::vector<double>(n, 1.0)) - bands);
            lowest[s][ik] = orthonormal(columns(C, 0, n), S_[ik]);
        }
    }
    if (ranks_.max(excess) < kExcess)
        return false;
    if (!(e_total_ < stationary_energy_ - cfg_.tol()))
    {
        ATV_WARN("GPW k points: the orbital transformation found no minimum with the lowest orbitals occupied");
        return false;
    }
    stationary_energy_ = e_total_;
    for (int s = 0; s < spins_; ++s)
    {
        if (n_active_[s] > 0)
            C_[s] = std::move(lowest[s]);
    }
    hamiltonian_is_current_ = false;
    has_direction_ = false;
    return true;
}

OtResidual KpointScf::measure_gradient_(int iter)
{
    density_of_orbitals_();
    // The accepted trial step of the previous iteration left H and the energy
    // of these orbitals.
    e_total_ = hamiltonian_is_current_ ? res_.e_total : build_hamiltonian_(P_);
    refresh_occupations_();
    if (smear_)
    {
        density_of_orbitals_();
        e_total_ = build_hamiltonian_(P_);
    }
    hamiltonian_is_current_ = true;
    res_.iters = iter + 1;
    res_.e_total = e_total_;

    double largest = 0.0;
    gradient_.assign(H_.size(), BlochMatrices(static_cast<std::size_t>(nk_)));
    preconditioned_ = gradient_;
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
        {
            if (n_active_[s] == 0)
                continue;
            const CplxMatrix& C = C_[s][ik];
            CplxMatrix& g = gradient_[s][ik];
            g = smear_ ? linalg::band_gradient_k(H_[s][ik], S_[ik], C, occupations_[s][ik])
                       : linalg::band_gradient_k(H_[s][ik], S_[ik], C, degeneracy_);
            largest = std::max(largest, max_abs(g));
            const OtPrecondSingleInverseK inverse(H_[s][ik], S_[ik], C);
            preconditioned_[s][ik] = linalg::s_tangent_k(C, S_[ik], inverse.apply(g));
        }
    }
    largest = ranks_.max(largest);
    if (trace_)
    {
        std::fprintf(stderr,
                     "[gpw k OT %2d] E=%.8f  T=%.4f loc=%.4f es=%.4f xc=%.4f  dE=%.2e gnorm=%.2e mu=%.6f (nk=%d "
                     "orbitals=%d/%d)\n",
                     iter, e_total_, res_.e_kinetic, res_.e_loc_sr, res_.e_es, res_.e_xc,
                     std::abs(e_total_ - e_previous_), largest, fermi_, nk_, n_active_[0], n_active_[1]);
    }
    // Fractional occupations and +U leave a floor in the projected gradient
    // while the energy is stable; after some steps the energy alone decides.
    const bool soft = smear_ || !shells_.empty();
    if (soft && iter > 15)
        return {largest, std::numeric_limits<double>::infinity()};
    const double limit = soft ? 5e-4 : 1e-5;
    if (!smear_ && largest < limit && move_to_lowest_orbitals_())
        return measure_gradient_(iter);
    return {largest, limit};
}

/// Polak-Ribière direction for all k points and spins together.
void KpointScf::search_direction_()
{
    double products[2] = {0.0, 0.0}; // numerator and norm
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
        {
            if (n_active_[s] == 0)
                continue;
            const CplxMatrix& g = gradient_[s][ik];
            const CplxMatrix& z = preconditioned_[s][ik];
            products[1] += weights_[ik] * inner(g, z);
            if (has_direction_)
                products[0] += weights_[ik] * inner(g, z - previous_preconditioned_[s][ik]);
        }
    }
    ranks_.sum(products);
    const double beta =
        (!has_direction_ || !(previous_norm_ > 0.0)) ? 0.0 : std::max(0.0, products[0] / previous_norm_);
    previous_norm_ = products[1] > 1e-300 ? products[1] : 1.0;

    slope_ = 0.0;
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
        {
            if (n_active_[s] == 0)
                continue;
            const CplxMatrix& g = gradient_[s][ik];
            CplxMatrix& z = preconditioned_[s][ik];
            CplxMatrix& d = direction_[s][ik];
            d = has_direction_ ? linalg::s_tangent_k(C_[s][ik], S_[ik], -z + beta * d) : CplxMatrix(-z);
            double slope = inner(g, d);
            if (slope >= 0.0)
            {
                d = -z;
                slope = inner(g, d);
            }
            slope_ += weights_[ik] * slope;
            previous_preconditioned_[s][ik] = std::move(z);
        }
    }
    ranks_.sum({&slope_, 1});
    has_direction_ = true;
}

/// Minimum of the parabola through the band energy of the fixed Hamiltonians.
double KpointScf::trial_step_() const
{
    double band[2] = {0.0, 0.0}; // at the orbitals, after a full step
    for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
    {
        for (int s = 0; s < spins_; ++s)
        {
            if (n_active_[s] == 0)
                continue;
            const CplxMatrix& H = H_[s][ik];
            const CplxMatrix& C = C_[s][ik];
            const auto& f = occupations_[s][ik];
            band[0] += weights_[ik] * band_energy(H, C, f);
            band[1] += weights_[ik] * band_energy(H, ot_parameterize_k(C, direction_[s][ik], S_[ik]), f);
        }
    }
    ranks_.sum(band);
    const double curvature = 2.0 * (band[1] - band[0] - slope_);
    double step = curvature > 1e-300 ? -slope_ / curvature : 1.0;
    if (!(step > 0.0))
        step = 1.0;
    return std::min(step, 2.0);
}

/// Shorten the step until the total energy decreases enough, then move there.
/// The last trial leaves its Hamiltonians and energy in place.
void KpointScf::line_search_(double step)
{
    constexpr double kDecrease = 1e-4;
    constexpr int kTrials = 50;
    SpinMatrices C(C_);
    for (int trial = 0;; ++trial)
    {
        for (int ik = ranks_.rank; ik < nk_; ik += ranks_.nprocs)
        {
            for (int s = 0; s < spins_; ++s)
            {
                if (n_active_[s] > 0)
                {
                    C[s][ik] = linalg::lowdin_orthonormalize_k(
                        ot_parameterize_k(C_[s][ik], step * direction_[s][ik], S_[ik]), S_[ik]);
                }
                P_[s][ik] = occupied_density_k(C[s][ik], occupations_[s][ik]);
            }
        }
        const double e = build_hamiltonian_(P_);
        if (e <= e_total_ + kDecrease * step * slope_ || trial + 1 == kTrials)
        {
            e_total_ = e;
            res_.e_total = e;
            C_ = std::move(C);
            return;
        }
        const double excess = e - e_total_ - slope_ * step;
        const double shorter = excess > 1e-300 ? -slope_ * step * step / (2.0 * excess) : 0.5 * step;
        step = std::min(std::max(shorter, 0.1 * step), 0.5 * step);
    }
}

// ── Result ──────────────────────────────────────────────────────────────────

void KpointScf::store_mesh_()
{
    for (const electronic::KPoint& k : geometry_.kpoints)
        res_.k_frac.push_back({k.frac[0], k.frac[1], k.frac[2]});
    res_.k_weights = weights_;
}

/// Orbitals and densities of the final potential at all k points, on every
/// process.
void KpointScf::store_orbitals_()
{
    const SpinMatrices H = all_hamiltonians_();
    SpinBands energies(H.size(), std::vector<std::vector<double>>(static_cast<std::size_t>(nk_)));
    store_mesh_();
    for (int s = 0; s < spins_; ++s)
    {
        const Published out = published_(s);
        for (int ik = 0; ik < nk_; ++ik)
        {
            auto [levels, C] = diagonalize_k(H[s][ik], orth_[ik]);
            energies[s][ik] = std::move(levels);
            out.C.push_back(std::move(C));
        }
    }
    const SpinBands f = smear_ ? fill_(energies) : SpinBands{};
    for (int s = 0; s < spins_; ++s)
    {
        const Published out = published_(s);
        for (int ik = 0; ik < nk_; ++ik)
        {
            const CplxMatrix occupied = columns(out.C[ik], 0, static_cast<std::size_t>(n_occ_[s]));
            out.C_occupied.emplace_back(occupied.begin(), occupied.end());
            out.P.push_back(smear_ ? occupied_density_k(out.C[ik], f[s][ik]) : filled_density_(out.C[ik], s));
        }
        out.energies = std::move(energies[s]);
        if (smear_)
            out.occupations = f[s];
    }
}

/// Publish the state, its dispersion and what the forces need.
void KpointScf::finish_()
{
    if (cfg_.max_iter() > 0 && !potential_(0).empty())
        store_orbitals_();
    if (spins_ == 2)
    {
        const double sz = 0.5 * (n_occ_[0] - n_occ_[1]);
        res_.s2 = sz * (sz + 1.0) + n_occ_[1];
    }
    res_.e_fermi = smear_ ? fermi_ : 0.0;
    res_.e_entropy = smear_ ? -width_ha_ * entropy_ : 0.0;
    res_.n_elec_occ = smear_ ? n_filled_ : n_electrons_;

    const auto total_density = [&] {
        std::vector<double> rho = density_on_grid_(P_[0]);
        if (spins_ == 2)
        {
            const std::vector<double> beta = density_on_grid_(P_[1]);
            for (std::size_t g = 0; g < rho.size(); ++g)
                rho[g] += beta[g];
        }
        return rho;
    };
    res_.e_disp = ions_.dispersion;
    if (const auto nonlocal = nonlocal_correlation(cfg_.dispersion()))
    {
        res_.e_disp = nonlocal_vdw_on_grid(geometry_.grid, total_density(), *nonlocal, /*potential=*/false).energy;
    }
    else if (needs_volumes(cfg_.dispersion()))
    {
        res_.e_disp = hirshfeld_dispersion_energy(geometry_.grid, total_density(), geometry_.atoms, /*periodic=*/true,
                                                  cfg_.dispersion(), res_.volume_ratios);
    }
    res_.e_total += res_.e_disp;

    // The forces of a closed shell read the density that built the last
    // Hamiltonian only when it is converged; smeared Bloch tables rebuild it
    // from the orbitals. Two spin channels always read it, and an unconverged
    // solve gives them the density of its final orbitals.
    if (spins_ == 1 && (!res_.converged || cfg_.max_iter() == 0 || (smear_ && !products_)))
        return;
    if (!res_.converged)
    {
        ws_.accepted_P_k = res_.P_k;
        ws_.accepted_P_k_beta = res_.P_k_beta;
        return;
    }
    for (int s = 0; s < spins_; ++s)
    {
        ranks_.share(P_[s], static_cast<std::size_t>(nb_));
        (s == 0 ? ws_.accepted_P_k : ws_.accepted_P_k_beta) = std::move(P_[s]);
    }
}

} // namespace

GpwResult solve_kpoints(const GpwGeometry& geometry, const GpwDft& cfg, const IonicTerms& ions, GpwWorkspace& workspace,
                        const BlochGuess& guess, const ScfDrive& scf, const OtDrive& ot)
{
    return KpointScf(geometry, cfg, ions, workspace).run(guess, scf, ot);
}

} // namespace ATV::cpu::gpw::internal
