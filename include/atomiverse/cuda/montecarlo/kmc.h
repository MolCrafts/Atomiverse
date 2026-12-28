/// @file cuda/montecarlo/kmc.h
/// @brief Continuous-time Markov chains on an immutable transition graph.
#pragma once
#include "atomiverse/cpu/montecarlo/kinetic.h"
#include <memory>

namespace ATV::cuda::mc {
/// @brief Direct kinetic Monte Carlo with independent Philox streams by lane.
class KMC final {
  public:
    /// @brief One transition (original row, destination, wait and clock in ps).
    struct Record {
        std::int64_t id, state;
        double wait, time;
    };
    /// @brief Start a new set of streams.
    /// @param seed Philox key.
    explicit KMC(std::uint64_t seed = 0);
    ~KMC();
    /// @brief Upload the model before the first run.
    /// @param event Transition table with absolute rates in inverse ps.
    /// @return This driver.
    KMC& set_event(const cpu::mc::StateTransitions& event);
    /// @brief Select Gillespie direct sampling.
    /// @param selector Direct selection whose distribution is sampled by prefix search.
    /// @return This driver.
    KMC& set_selector(const cpu::mc::LinearEventSelector& selector);
    /// @brief Advance one chain, optionally recording every transition.
    /// @param frame State and clock in ps.
    /// @param n_events Maximum number of events.
    /// @param history Optional output, replaced on each call.
    /// @return Executed event count.
    BigInt run(cpu::Frame& frame, BigInt n_events,
               std::vector<Record>* history = nullptr);
    /// @brief Advance independent chains. Preserve lane order across calls.
    /// @param frames State and clock in ps per trajectory.
    /// @param n_events Maximum events per trajectory.
    /// @return Executed event counts in input order.
    std::vector<BigInt> run_ensemble(std::span<cpu::Frame> frames,
                                     BigInt n_events);

  private:
    struct Graph;
    std::unique_ptr<Graph> graph_;
    std::uint64_t seed_;
    bool direct_ = false;
    std::vector<std::uint64_t> offsets_;
    std::vector<BigInt> advance(std::span<cpu::Frame>, BigInt,
                                std::vector<Record>*);
};
} // namespace ATV::cuda::mc
