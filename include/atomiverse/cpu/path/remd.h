/// @file cpu/path/remd.h
/// @brief REMD — replica-exchange MD preset over IdentityReplication.
///
/// Per-replica owned MD trees (no Component::clone). Budget-terminating.
/// Exchange on even/odd adjacent pairs; collapse to lowest-T slot.
#pragma once

#include "atomiverse/core/unit_system.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV {
namespace cpu {
namespace path {

/// @brief Simple REMD driver: outer exchange loop + per-replica MD programs.
///
/// Not a new Driver category — a method preset that owns N `cpu::md::MD`
/// instances and a `ReplicaSet`. Parameters are constructor arguments /
/// public members — no `RemdConfig` bag.
///
/// ## Every replica is thermostatted, and that is not optional
///
/// The Sugita–Okamoto exchange test
/// `P = min(1, exp[(β_i − β_j)(U_i − U_j)])` is the Metropolis rule for
/// swapping configurations between two systems that are each sampling the
/// **canonical** ensemble at their own β. Replicas integrated at constant
/// energy sample nothing of the sort: they hold whatever energy their initial
/// velocity draw gave them, `β_i` is a label on a slot rather than a property
/// of a distribution, and the acceptance ratio measures nothing. (Concretely,
/// with an NVE ladder every replica of a small system drifts to the same
/// potential energy, `(β_i − β_j)(U_i − U_j)` loses its sign structure and the
/// exchange accepts *everything*.)
///
/// So `Remd` attaches a CSVR thermostat (Bussi–Donadio–Parrinello, *J. Chem.
/// Phys.* **126**, 014101 (2007)) at `temperatures[i]` to replica `i` — the
/// standard REMD choice, canonical-correct and gentle on the dynamics.
/// `thermostat_tau` is its coupling time.
class Remd {
  public:
    /// @brief Strictly increasing temperature ladder [style temperature], size ≥ 2.
    std::vector<double> temperatures;
    /// @brief LAMMPS `units` of every replica program (default lj); the
    ///        temperatures, `dt` and the exchange test are in this style.
    units::UnitSystem units = units::UnitSystem::lj();
    /// @brief Nested MD timestep [style time].
    double dt = 1.0;
    /// @brief Nested MD steps between exchange rounds.
    int steps_per_exchange = 10;
    /// @brief Master seed (deterministic streams).
    std::uint64_t seed = 1;
    /// @brief CSVR coupling time [style time] for the per-replica thermostat.
    ///        Must be > 0; the canonical ensemble at each slot depends on it.
    double thermostat_tau = 100.0;

    /// @brief Construct a temperature ladder with independent replica streams.
    /// @param temperatures Strictly increasing T [style temperature], size ≥ 2.
    /// @param dt Nested MD timestep [style time].
    /// @param steps_per_exchange Nested MD steps between exchanges (≥ 1).
    /// @param seed Master RNG seed.
    explicit Remd(std::vector<double> temperatures, double dt = 1.0,
                  int steps_per_exchange = 10, std::uint64_t seed = 1);

    /// @brief Install the force program builder: called once per replica at setup
    /// with the replica temperature. Must register pair/neighbor/etc. on `md`.
    using ProgramBuilder = void (*)(cpu::md::MD& md, double temperature,
                                    void* user);
    /// @brief Set the callback that installs forces before the first run.
    /// @param builder Callback invoked for each replica.
    /// @param user Borrowed callback data.
    void set_program_builder(ProgramBuilder builder, void* user = nullptr);

    /// @brief Expand, build N MD programs, run `n_exchanges` rounds, collapse to T0.
    /// @param frame Initial system, receives cold geometry and serializable metadata.
    /// @param n_exchanges Positive number of exchange rounds.
    void run(cpu::Frame& frame, int n_exchanges);

    /// @brief Count proposed swaps.
    /// @return Total attempts since construction.
    int exchange_attempts() const { return attempts_; }
    /// @brief Count accepted swaps.
    /// @return Total accepts since construction.
    int exchange_accepts() const { return accepts_; }

  private:
    void ensure_built_(cpu::Frame& frame);
    void propagate_();
    void exchange_round_(bool even_edges);

    ProgramBuilder builder_ = nullptr;
    void* builder_user_ = nullptr;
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
