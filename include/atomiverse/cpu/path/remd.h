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
#include <string_view>
#include <vector>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/cpu/replica/replica_set.h"

namespace ATV::cpu::path
{

/// @brief Simple REMD driver: outer exchange loop + per-replica MD programs.
///
/// Owns N `cpu::md::MD` instances and a `ReplicaSet`. The constructor takes the ladder and its
/// schedule.
///
/// ## Thermostat
///
/// The Sugita–Okamoto exchange test
/// `P = min(1, exp[(β_i − β_j)(U_i − U_j)])` is the Metropolis rule for
/// swapping configurations between two systems that are each sampling the
/// **canonical** ensemble at their own β. It is meaningless for replicas at constant energy: a small
/// system then drifts to the same potential energy in every slot and accepts every exchange.
///
/// `Remd` therefore attaches a CSVR thermostat (Bussi–Donadio–Parrinello, *J. Chem. Phys.* **126**,
/// 014101 (2007)) at `temperatures[i]` to replica `i`.
/// `set_thermostat_tau` sets its coupling time.
class Remd
{
  public:
    /// @brief Construct a temperature ladder with independent replica streams.
    /// @param temperatures Strictly increasing T [style temperature], size ≥ 2.
    /// @param dt Nested MD timestep [style time].
    /// @param steps_per_exchange Nested MD steps between exchanges (≥ 1).
    /// @param seed Master RNG seed.
    explicit Remd(std::vector<double> temperatures, double dt = 1.0, BigInt steps_per_exchange = 10,
                  std::uint64_t seed = 1);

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

    /// @return Temperature ladder [style temperature].
    [[nodiscard]] const std::vector<double>& temperatures() const { return temperatures_; }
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

    /// @brief Install the force program builder: called once per replica at setup
    /// with the replica temperature. Must register pair/neighbor/etc. on `md`.
    using ProgramBuilder = void (*)(cpu::md::MD& md, double temperature, void* user);
    /// @brief Set the callback that installs forces before the first run.
    /// @param builder Callback invoked for each replica.
    /// @param user Borrowed callback data.
    /// @throws std::logic_error after the first run.
    void set_program_builder(ProgramBuilder builder, void* user = nullptr);

    /// @brief Expand, build N MD programs, run `n_exchanges` rounds, collapse to T0.
    /// Subsequent calls continue the same programs, random streams and even/odd schedule.
    /// @param frame Initial system, receives cold geometry and serializable metadata.
    /// @param n_exchanges Positive number of exchange rounds.
    void run(cpu::Frame& frame, BigInt n_exchanges);

    /// @brief Inspect a replica after a successful run, in original atom order.
    /// @param index Zero-based temperature slot, coldest first.
    /// @return Detached physical state in run units, including forces and rescaled velocities.
    /// @throws std::out_of_range without a completed run or for an invalid index.
    [[nodiscard]] cpu::Frame replica(int index) const;

    /// @brief Track configurations through accepted exchanges.
    /// @return Original walker at each temperature slot, initially the identity.
    [[nodiscard]] const std::vector<int>& assignment() const { return assignment_; }

    /// @brief Count proposed swaps.
    /// @return Total attempts since construction.
    [[nodiscard]] BigInt exchange_attempts() const { return attempts_; }
    /// @brief Count accepted swaps.
    /// @return Total accepts since construction.
    [[nodiscard]] BigInt exchange_accepts() const { return accepts_; }

  private:
    void ensure_built_(cpu::Frame& frame);
    void propagate_();
    void exchange_round_();

    std::vector<double> temperatures_;
    double dt_;
    BigInt steps_per_exchange_;
    std::uint64_t seed_;
    double thermostat_tau_ = 100.0;
    units::UnitSystem units_ = units::UnitSystem::lj();

    ProgramBuilder builder_ = nullptr;
    void* builder_user_ = nullptr;
    std::unique_ptr<IdentityReplication> expansion_;
    std::unique_ptr<ReplicaSet> band_;
    std::vector<std::unique_ptr<cpu::md::MD>> programs_;
    std::mt19937_64 exchange_rng_;
    std::vector<TagInt> initial_tags_;
    std::vector<int> assignment_;
    bool built_ = false;
    bool completed_ = false;
    bool even_edges_ = true;
    BigInt attempts_ = 0;
    BigInt accepts_ = 0;
};

} // namespace ATV::cpu::path
