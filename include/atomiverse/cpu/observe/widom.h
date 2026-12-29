/// @file cpu/observe/widom.h
/// @brief Widom test-particle insertion estimator for μ_ex (classical NVT).
///
/// Accumulates the Boltzmann factor of a ghost particle that never enters
/// the host Markov chain:
///
///   μ_ex = −k_B T ln ⟨exp(−β ΔU)⟩
///
/// where the average is over (host configurations × uniform insertion sites)
/// and ΔU is the interaction of the test particle with the host only.
///
/// Single-rank shifted LJ (scalar or mixed host) or hard-sphere ΔU.
/// Snapshot / conditional estimator — average Boltzmann factors, never
/// average per-insertion μ values (Jensen bias).
///
/// Refs: Widom, J. Chem. Phys. 39, 2808 (1963), DOI 10.1063/1.1734110;
///       Frenkel & Smit, Understanding Molecular Simulation, §7.2.1.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "atomiverse/core/observe/internal/widom_grid.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

#ifdef ATV_HAS_MC
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif

namespace ATV
{
namespace cuda
{
class Widom;
}
namespace cpu
{

#ifdef ATV_HAS_MC
class NearestPairs;
#endif

/// @brief Test-particle interaction model for Widom ΔU.
enum class WidomPotential
{
    /// Cut-and-shifted LJ 12-6 (same V_shift convention as PairLJCut).
    lj_cut,
    /// Hard sphere: ΔU = ∞ on overlap (r < σ), else 0.
    hard_sphere,
};

/// @brief Widom insertion Observer — Frame-immutable free-energy estimator.
///
/// Bind scalar models at MD or MC `end_of_step` (default), or call `sample(frame)` once on a
/// fixed host. Standalone snapshots use reduced LJ units with k_B = 1.
/// A driver sets the run unit system at build time.
class Widom : public Observer
{
  public:
    /// @brief Construct a cut-and-shifted LJ Widom estimator.
    /// @param temperature_K Finite, strictly positive host temperature [temperature].
    /// @param epsilon_ev LJ ε [energy].
    /// @param sigma_a LJ σ [length].
    /// @param cutoff_a Cutoff [length].
    /// @param n_trials Ghost insertions per launch/sample.
    /// @param seed RNG seed.
    Widom(double temperature_K, double epsilon_ev, double sigma_a, double cutoff_a, int n_trials = 1000,
          std::uint64_t seed = 1);

    /// @brief Construct a hard-sphere Widom estimator.
    /// @param temperature_K Finite, strictly positive host temperature [temperature].
    /// @param diameter_a Hard-sphere diameter σ [length].
    /// @param n_trials Ghost insertions per launch/sample.
    /// @param seed RNG seed.
    /// @param tag Must be WidomPotential::hard_sphere.
    Widom(double temperature_K, double diameter_a, int n_trials, std::uint64_t seed, WidomPotential tag);

#ifdef ATV_HAS_MC
    /// @brief Construct a snapshot-only shifted LJ estimator for one probe in a mixture.
    /// @param temperature Finite, strictly positive reduced temperature, with kB = 1.
    /// @param probe_type Nonnegative type of the inserted particle.
    /// @param coeffs Explicit symmetric probe-host rows in reduced LJ units, one per host type.
    /// @param cutoff Default interaction radius [reduced length].
    /// @param n_trials Uniform trials per sample without explicit sites.
    /// @param seed MT19937-64 seed.
    Widom(double temperature, int probe_type, const std::vector<LJTypeCoeff>& coeffs, double cutoff,
          int n_trials = 1000, std::uint64_t seed = 1);

    /// @brief Identify the inserted species in a mixture.
    /// @return Probe force-field type.
    /// @throws std::logic_error for scalar models.
    [[nodiscard]] int probe_type() const;
    /// @brief Inspect the explicit probe-host interactions in reduced LJ units.
    /// @return Rows in input order, preserving unset cutoffs and explicit overrides.
    /// @throws std::logic_error for scalar models.
    [[nodiscard]] const std::vector<LJTypeCoeff>& coeffs() const;

    /// @brief Register a dedicated full-list provider for typed snapshots.
    /// @param neighbor List covering all pair cutoffs without its skin [reduced length].
    void set_neighbor(NeighborList<> neighbor);

    /// @brief Accumulate one trial per site without advancing the random sequence.
    /// @param host Complete typed host in a periodic orthorhombic LJ box.
    /// @param sites Nonempty position Frame in the same box and units.
    void sample(const Frame& host, const Frame& sites);

    /// @return Last typed insertion energies in site order [reduced energy].
    [[nodiscard]] const std::vector<double>& trial_energies() const;
    /// @return Last typed insertion weights in site order [dimensionless].
    [[nodiscard]] const std::vector<double>& trial_weights() const;
    /// @return Last forces on the probe [reduced force], NaNs at repulsive coincidences.
    [[nodiscard]] const std::vector<std::array<double, 3>>& trial_forces() const;
#endif

    /// @return Host temperature [temperature].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Ghost insertions per sample.
    [[nodiscard]] int n_trials() const { return n_trials_; }
    /// @return Seed of the insertion positions.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// @return Interaction of the ghost particle.
    [[nodiscard]] WidomPotential potential() const { return potential_; }
    /// @throws std::logic_error for typed LJ.
    /// @return LJ well depth [energy], 0 for a hard sphere.
    [[nodiscard]] double epsilon() const;
    /// @throws std::logic_error for typed LJ.
    /// @return LJ σ or hard-sphere diameter [length].
    [[nodiscard]] double sigma() const;
    /// @return LJ cutoff or hard-sphere diameter [length].
    [[nodiscard]] double cutoff() const { return cutoff_; }

    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "widom"; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Prefer explicit bind for dual MD/MC; defaults cover MD end_of_step.
        // Sampling: users also `on(sampling::Phase::end_of_step).add_ref(*this)`.
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +50)};
    }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Sample insertions on a host Frame without a full Driver.
    /// @param frame Host configuration (positions + box); not modified.
    void sample(const Frame& frame);

    /// @brief Clear totals and restart the seeded insertion sequence.
    void reset();

    /// @brief Excess chemical potential μ_ex [energy].
    /// @return −kT ln⟨e^{−βΔU}⟩; NaN until a finite insertion energy is sampled.
    [[nodiscard]] double mu_ex() const;

    /// @brief Running average ⟨exp(−β ΔU)⟩ (dimensionless).
    /// @return Mean weight or zero before sampling. Finite energies can give
    ///         zero or infinity by rounding without affecting mu_ex().
    [[nodiscard]] double boltzmann_avg() const;

    /// @brief Number of ghost insertions accumulated so far.
    /// @return Attempts since reset, including overlaps.
    [[nodiscard]] long long n_insertions() const { return n_insertions_; }

  private:
    // Share the snapshot RNG and running statistics.
    friend class cuda::Widom;
    double boltz_ = 1.0; ///< The run's boltz, cached at build().
    void validate_params_() const;
    void validate_snapshot_(const Frame& frame) const;
    void accumulate_frame_(const Frame& frame, bool snapshot);

#ifdef ATV_HAS_MC
    struct Interaction
    {
        double four_epsilon, sigma6, cutoff_sq, shift;
    };
    struct Trials
    {
        std::vector<double> energies, weights;
        std::vector<std::array<double, 3>> forces;
    };
    struct Mixture
    {
        int probe_type;
        std::vector<LJTypeCoeff> coeffs;
        std::unordered_map<int, Interaction> rows;
        double reach = 0;
        std::optional<NeighborList<>> neighbor;
        Trials last;
    };
    std::optional<Mixture> mixture_;
    void sample_mixture_(Mixture& model, const Frame& host, const Frame* sites);
    static void evaluate_sites_(const NearestPairs& neighbors, const std::vector<const Interaction*>& pairs, int start,
                                int size, Trials& batch);
    [[nodiscard]] const Mixture& typed_model_() const;
#endif

    double temperature_;
    int n_trials_;
    std::uint64_t seed_;
    WidomPotential potential_;
    double epsilon_;
    double sigma_;
    double cutoff_;
    double v_shift_ = 0; ///< Hard LJ at cutoff [energy].
    std::mt19937_64 rng_{1};
    long long n_insertions_ = 0;
    observe::internal::WidomWeights weights_{};
};

} // namespace cpu
} // namespace ATV
