/// @file cpu/path/hremd.h
/// @brief Hamiltonian REMD — replica exchange on a λ ladder at fixed T.
#pragma once

#include "atomiverse/core/unit_system.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string_view>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu::path
{

/// @brief Hamiltonian REMD: outer exchange loop + per-replica MD programs.
///
/// Exchange uses the fixed-T Hamiltonian criterion with dual energy
/// evaluation U_i(x_j), U_j(x_i) on adjacent λ pairs. Sibling of `Remd`
/// (temperature ladder); does not replace it.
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
/// `set_thermostat_tau` sets its coupling time.
class HRemd
{
  public:
    /// @brief Construct a fixed-temperature ladder.
    /// @param lambdas Distinct λ values, size ≥ 2.
    /// @param temperature Fixed T [K] (> 0).
    /// @param dt Nested MD timestep [style time].
    /// @param steps_per_exchange Nested MD steps between exchanges (≥ 1).
    /// @param seed Master RNG seed.
    explicit HRemd(std::vector<double> lambdas, double temperature = 300.0, double dt = 1.0,
                   BigInt steps_per_exchange = 10, std::uint64_t seed = 1);

    /// @brief Choose the unit style of every replica program (default lj). The
    ///        temperatures, `dt` and the exchange test are in this style.
    /// @param style Unit style name.
    /// @throws std::logic_error after the first run.
    void set_units(std::string_view style);
    /// @brief Choose the CSVR coupling time of the thermostat of each replica.
    /// @param tau Coupling time [style time] (> 0, default 100).
    /// @throws std::invalid_argument when tau is out of range.
    /// @throws std::logic_error after the first run.
    void set_thermostat_tau(double tau);

    /// @return λ of each replica.
    [[nodiscard]] const std::vector<double>& lambdas() const { return lambdas_; }
    /// @return Temperature of every replica [style temperature].
    [[nodiscard]] double temperature() const { return temperature_; }
    /// @return Unit style of the replica programs.
    [[nodiscard]] const units::UnitSystem& units() const { return units_; }
    /// @return MD timestep [style time].
    [[nodiscard]] double dt() const { return dt_; }
    /// @return MD steps between exchange rounds.
    [[nodiscard]] BigInt steps_per_exchange() const { return steps_per_exchange_; }
    /// @return Master seed.
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// @return CSVR coupling time [style time].
    [[nodiscard]] double thermostat_tau() const { return thermostat_tau_; }

    /// @brief Program builder: register forces for one λ (e.g. PairLJSoft).
    using ProgramBuilder = void (*)(cpu::md::MD& md, double lambda, void* user);
    /// @brief Install the per-slot program before the first run.
    /// @param builder Registers the Hamiltonian for the supplied λ.
    /// @param user Borrowed callback data.
    void set_program_builder(ProgramBuilder builder, void* user = nullptr);

    /// @brief Required potential U(λ) on any replica in run energy units.
    using EnergyFn = double (*)(const cpu::Frame& frame, double lambda, void* user);
    /// @brief Supply the same Hamiltonian as the program builder.
    /// @param fn Evaluator for both local and exchanged coordinates.
    /// @param user Borrowed callback data, valid throughout all runs.
    void set_energy_fn(EnergyFn fn, void* user = nullptr);

    /// @brief Propagate replicas and attempt alternating adjacent exchanges.
    /// @param frame Initial state with finite positive masses for every atom.
    /// Continuation requires the same atom count and tags in any order.
    /// Incompatible output is rejected before any replica advances.
    /// Receives slot-zero coordinates in caller tag
    /// order and their potential under lambdas()[0] in kEnergy (run units).
    /// @param n_exchanges Number of rounds, starting on even edges.
    void run(cpu::Frame& frame, BigInt n_exchanges);

    /// @return Cumulative number of attempted pair exchanges.
    [[nodiscard]] BigInt exchange_attempts() const { return attempts_; }
    /// @return Cumulative number of accepted pair exchanges.
    [[nodiscard]] BigInt exchange_accepts() const { return accepts_; }

  private:
    void ensure_built_(cpu::Frame& frame);
    void propagate_();

    std::vector<double> lambdas_;
    double temperature_;
    double dt_;
    BigInt steps_per_exchange_;
    std::uint64_t seed_;
    double thermostat_tau_ = 100.0;
    units::UnitSystem units_ = units::UnitSystem::lj();

    ProgramBuilder builder_ = nullptr;
    void* builder_user_ = nullptr;
    EnergyFn energy_fn_ = nullptr;
    void* energy_user_ = nullptr;
    std::unique_ptr<IdentityReplication> expansion_;
    std::unique_ptr<ReplicaSet> band_;
    std::vector<std::unique_ptr<cpu::md::MD>> programs_;
    std::mt19937_64 exchange_rng_;
    bool built_ = false;
    BigInt attempts_ = 0;
    BigInt accepts_ = 0;
};

} // namespace ATV::cpu::path
