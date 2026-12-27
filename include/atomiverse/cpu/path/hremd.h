/// @file cpu/path/hremd.h
/// @brief Hamiltonian REMD — replica exchange on a λ ladder at fixed T.
#pragma once

#include "atomiverse/core/unit_system.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Hamiltonian REMD: outer exchange loop + per-replica MD programs.
///
/// Exchange uses the fixed-T Hamiltonian criterion with dual energy
/// evaluation U_i(x_j), U_j(x_i) on adjacent λ pairs. Sibling of `Remd`
/// (temperature ladder); does not replace it. No `HRemdConfig` bag.
///
/// ## Every replica is thermostatted, and that is not optional
///
/// The exchange test
/// `P = min(1, exp[−β((U_i(x_j) + U_j(x_i)) − (U_i(x_i) + U_j(x_j)))])`
/// is the Metropolis rule for swapping configurations between two systems that
/// are each sampling the **canonical** ensemble at the same β with different
/// Hamiltonians. Replicas integrated at constant energy sample nothing of the
/// sort: each holds whatever energy its initial velocity draw gave it, β is a
/// constant rather than a property of a distribution, and the acceptance ratio
/// measures nothing. This is the same defect `Remd` carried — see its class
/// comment — and it is worth stating twice because the two ladders fail
/// identically and silently, with a plausible-looking acceptance ratio.
///
/// So `HRemd` attaches a CSVR thermostat (Bussi–Donadio–Parrinello, *J. Chem.
/// Phys.* **126**, 014101 (2007)) at `temperature` to every replica;
/// `thermostat_tau` is its coupling time.
class HRemd {
  public:
    /// @brief Distinct λ values, size ≥ 2.
    std::vector<double> lambdas;
    /// @brief Fixed T [K] for all replicas.
    double temperature = 300.0;
    /// @brief LAMMPS `units` of every replica program (default lj); the
    ///        temperatures, `dt` and the exchange test are in this style.
    units::UnitSystem units = units::UnitSystem::lj();
    /// @brief Nested MD timestep [style time].
    double dt = 1.0;
    /// @brief Nested MD steps between exchange rounds.
    int steps_per_exchange = 10;
    /// @brief Master seed.
    std::uint64_t seed = 1;
    /// @brief CSVR coupling time [style time] for the per-replica thermostat.
    ///        Must be > 0; the canonical ensemble every replica has to sample
    ///        for the exchange rule to mean anything depends on it.
    double thermostat_tau = 100.0;

    /// @brief Construct a fixed-temperature ladder.
    /// @param lambdas Distinct λ values, size ≥ 2.
    /// @param temperature Fixed T [K] (> 0).
    /// @param dt Nested MD timestep [style time].
    /// @param steps_per_exchange Nested MD steps between exchanges (≥ 1).
    /// @param seed Master RNG seed.
    explicit HRemd(std::vector<double> lambdas, double temperature = 300.0,
                   double dt = 1.0, int steps_per_exchange = 10,
                   std::uint64_t seed = 1);

    /// @brief Program builder: register forces for one λ (e.g. PairLJSoft).
    using ProgramBuilder = void (*)(cpu::md::MD& md, double lambda, void* user);
    /// @brief Install the per-slot program before the first run.
    /// @param builder Registers the Hamiltonian for the supplied λ.
    /// @param user Borrowed callback data.
    void set_program_builder(ProgramBuilder builder, void* user = nullptr);

    /// @brief Required potential U(λ) on any replica in run energy units.
    using EnergyFn = double (*)(const cpu::Frame& frame, double lambda,
                                void* user);
    /// @brief Supply the same Hamiltonian as the program builder.
    /// @param fn Evaluator for both local and exchanged coordinates.
    /// @param user Borrowed callback data, valid throughout all runs.
    void set_energy_fn(EnergyFn fn, void* user = nullptr);

    /// @brief Propagate replicas and attempt alternating adjacent exchanges.
    /// @param frame Initial state with finite positive masses for every atom.
    /// Continuation requires the same atom count and tags in any order.
    /// Incompatible output is rejected before any replica advances.
    /// Receives slot-zero coordinates in caller tag
    /// order and their potential under lambdas[0] in kEnergy (run units).
    /// @param n_exchanges Number of rounds, starting on even edges.
    void run(cpu::Frame& frame, int n_exchanges);

    /// @return Cumulative number of attempted pair exchanges.
    int exchange_attempts() const { return attempts_; }
    /// @return Cumulative number of accepted pair exchanges.
    int exchange_accepts() const { return accepts_; }

  private:
    void ensure_built_(cpu::Frame& frame);
    void propagate_();

    ProgramBuilder builder_ = nullptr;
    void* builder_user_ = nullptr;
    EnergyFn energy_fn_ = nullptr;
    void* energy_user_ = nullptr;
    std::unique_ptr<IdentityReplication> expansion_;
    std::unique_ptr<ReplicaSet> band_;
    std::vector<std::unique_ptr<cpu::md::MD>> programs_;
    std::mt19937_64 exchange_rng_;
    bool built_ = false;
    int attempts_ = 0;
    int accepts_ = 0;
};

} // namespace path
} // namespace cpu
} // namespace ATV
