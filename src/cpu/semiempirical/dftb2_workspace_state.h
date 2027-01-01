/// @file src/cpu/semiempirical/dftb2_workspace_state.h
/// @brief Persistent DFTB2 state and workspace member declarations.
#pragma once

#include "dftb2_gbsa.h"
#include "dftb2_hamiltonian.h"
#include "dftb2_onsite.h"
#include "dftb2_pairs.h"
#include "dftb2_scc.h"
#include "dftb2_scf.h"
#include "dftb2_trial_charges.h"

#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <vector>

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Retained iterates in the Anderson charge mixer (dimensionless).
inline constexpr int kSccMixDepth = 6;

} // namespace ATV::cpu::semiempirical::internal::dftb2

namespace ATV::cpu::semiempirical
{

struct DFTB2::Workspace
{
    using Base = cpu::Driver<ATV::scc::Phase>;
    DFTB2* owner;
    explicit Workspace(DFTB2& method);

    std::optional<GBSA> solvent;
    internal::dftb2::ReactionField reaction;
    double e_gb = 0., e_surface = 0.;
    void add_solvation(const Frame& frame, bool want_forces, bool want_stress);

    gpw::AtmWorkspace atm;
    gpw::D3PeriodicWorkspace periodic_d3;
    const dispersion::D3Params* dispersion_params = nullptr;
    void prepare_dispersion(const Frame& frame);
    double finish_dispersion(Frame& f, bool want_forces, bool want_stress, const LaunchContext* context);
    double add_d3(Frame& f, const DftbD3& d3, bool want_forces, bool want_stress, const LaunchContext* image_ctx);

    std::optional<internal::Gfn1Filling> filling;
    std::optional<internal::Dftb2Filling> periodic_filling;
    internal::dftb2::TrialCharges trial;
    // Standalone geometry and potentials must survive the caller changing its Frame.
    std::optional<Frame> band_frame;
    std::vector<double> band_charge_ev, band_spin_ev;
    void freeze_bands(const Frame& frame, const internal::GammaLattice& gamma);

    std::vector<double> scaled;
    std::vector<double> spin_occupations;
    double spin_entropy = 0;
    int pairs = -1;             // Alpha electrons per cell, including unpaired electrons.
    double electron_count = 0.; // Accepted result, independent of the next basis preparation.

    // Preparation can reject a frame before launch, but it never replaces a converged density.
    class Preparation
    {
      public:
        explicit Preparation(Workspace& workspace) : workspace_(workspace) {}
        ~Preparation()
        {
            if (std::uncaught_exceptions() > exceptions_)
            {
                workspace_.electron_count = 0.;
            }
        }
        Preparation(const Preparation&) = delete;
        Preparation& operator=(const Preparation&) = delete;

      private:
        Workspace& workspace_;
        int exceptions_ = std::uncaught_exceptions();
    };

    template <class Lookup>
    void prepare_filling(const Frame& frame, Lookup lookup);

    // The parts of the charge loop, see dftb2_workspace_scf.h.
    class GammaSpace;
    class BlochSpace;
    class PackedBlochSpace;
    class SiteVariables;
    class BlockVariables;
    class Scf;
    internal::dftb2::ScfBasis basis;
    void prepare_scf_basis(std::span<const int> first, std::span<const double> valence, bool spins);
    void prepare_mio(const internal::dftb2::MioSystem& system, bool spins);
    void store_populations(bool displaced, std::vector<double>& atomic_dq, std::vector<double>& atomic_spin);
    static std::array<double, 6> stress_of(const std::array<double, 6>& strain, const Box& box);

    std::array<std::vector<AccReal>, 3> force;
    std::array<std::vector<StorageReal>, 3> probe_positions;
    void copy_positions(const Frame& frame);
    [[nodiscard]] double hubbard_energy(const Frame& f, const std::vector<double>& dq) const;
    [[nodiscard]] double hubbard_field(const Frame& f, const std::vector<double>& dq);
    void hubbard_forces(const Frame& f, Runtime* host, const PairList* neighbors = nullptr);
    void require_finite(bool want_forces, bool want_stress) const;

    std::vector<int> predictor_species;
    std::vector<double> shell_in, shell_out;
    // Charge sites and spin sites need not have the same resolution.
    std::vector<int> charge_offsets;
    std::vector<double> reference, hubbard, shell_dq;
    [[nodiscard]] std::size_t charge_count() const
    {
        return owner->shell_resolved_scc_ ? reference.size() : spin_species.size();
    }
    // Fixed slots of [charge fluctuations, active spins], newest weight first.
    std::vector<double> weights, history, prediction, accepted;
    std::size_t next = 0, recorded = 0;
    void prepare_predictor();
    /// Extrapolate the charge guess from the recorded states.
    void predict();
    /// Keep the converged state of this launch.
    void accept(const std::vector<double>& dq, const std::vector<double>& spins);
    /// Add the kept state to the history, corrected if it had a guess.
    void record(bool predicted);

    std::optional<internal::ShellSpin> shells;
    double residual = 0, tolerance = 0;
    int budget = -1;
    std::array<internal::SccStep, 5> stages;
    internal::SccResidual criterion;

    struct LcDensity
    {
        std::vector<int> offsets, element, seen;
        std::vector<double> reference, input, output;
        linalg::RealMatrix gamma, long_range, delta, product, exchange;
    };
    std::optional<LcDensity> lc;
    void prepare_lc(const Frame& frame);
    double assemble_lc(const Frame& frame, const LaunchContext* mounted, const PairList& list, LcDensity& state);
    void forces_lc(const Frame& frame, const LaunchContext& context, LcDensity& state);
    double launch_lc(const Frame& frame, const LaunchContext* context, internal::dftb2::EnergyTerms& terms,
                     Runtime* host, bool forces, bool stress);

    std::optional<internal::dftb2::OnsiteBlocks> onsite;
    // Independent thermal spin populations introduce additional slowly
    // relaxing modes. Retain more charge/spin residuals for their coupled
    // Anderson solve. The mixer drops linearly dependent history itself.
    internal::ChargeMixer mixer{
        0.3, owner->multiplicity_ > 1 && owner->electronic_temperature_ > 0 ? 24 : internal::dftb2::kSccMixDepth};
    void set_residual(double value) { residual = value; }

    template <class Shift, class Diagonalize, class Charges, class Accept, class Mix>
    SccOutcome solve(Runtime* host, int max_iter, double tol, Shift&& shift, Diagonalize&& diagonalize,
                     Charges&& charges, Accept&& accept, Mix&& mix);

    // Gamma-point scientific buffers survive geometries and SCC iterations.
    // H0 and S are rebuilt for each geometry. Only the dimensions of
    // the scratch matrices and solvers matter when atoms change order.
    int gamma_atoms = 0;
    linalg::RealMatrix H0, S, H, Hb, P, Pb;
    std::unique_ptr<internal::FactoredOrbitals> eigen;
    linalg::RealVector eps, eps_beta;
    std::vector<double> ps_diag, ps_diag_beta, shift_a, shift_b;
    std::vector<double> mix_in, mix_out;
    void prepare_gamma(int n_at, int n_ao, bool unrestricted);

    std::vector<const basis_data::Dftb3obElement*> elements_3ob;
    std::vector<int> offsets_3ob;
    std::array<std::vector<double>, 3> coordinates_3ob;
    std::optional<internal::GammaLattice> gamma_3ob;
    [[nodiscard]] const basis_data::Dftb3obElement& sk_element(int z) const
    {
        const auto* tables = owner->imported_set();
        return tables ? tables->element(z) : internal::element_3ob(z);
    }
    linalg::RealMatrix block_h, block_s;
    std::optional<internal::ForceScratch3ob> force_3ob;
    std::vector<double> dV; // Potential of the mio +U response for each atom.
    static Box cell_in_angstrom(const Frame& frame);
    std::optional<internal::Dftb3KMesh> mesh_3ob;
    void prepare_mesh_3ob(const Box& box);
    void prepare_3ob(const Frame& frame);
    void prepare_force(const Frame& frame);
    double assemble_periodic_3ob(const internal::DftbImages& images);
    /// Fill H0 [eV] and S, or the mesh in Hartree. Return the repulsive energy [eV].
    double assemble_3ob(const internal::DftbImages* images, const PairList* molecule = nullptr);
    double launch_3ob(const cpu::Frame& f, bool with_forces, bool with_stress, const double* guess,
                      const internal::dftb2::ScfOutput& out, Runtime* host, const internal::DftbImages* images,
                      const PairList* molecule = nullptr);

    bool has_d_shell = false;
    std::vector<int> spin_species;
    std::vector<double> atomic_w;
    void prepare_spin(const Frame& frame);
    void prepare_basis(const Frame& frame);

    /// @param guess     Charges, then spins, of the sites, or null.
    /// @param positions Displaced coordinates of a probe, or null. A probe leaves the results of @p f alone.
    double launch_mio(const cpu::Frame& f, bool with_forces, bool with_stress, const double* guess,
                      const internal::dftb2::ScfOutput& out, Runtime* host = nullptr,
                      const PairList* neighbors = nullptr,
                      const std::array<std::vector<StorageReal>, 3>* positions = nullptr);
};

} // namespace ATV::cpu::semiempirical
