/// @file cuda/potentials/pair_dpd.cuh
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "atomiverse/cuda/component/timestep_protocol.cuh"
#include "atomiverse/cuda/potentials/pair.cuh"

namespace ATV::cuda
{

/// @brief Single-GPU Groot–Warren thermostat with conservative energy virial.
class PairDpd : public Pair, public TimestepConsumer
{
  public:
    /// @brief Use one amplitude for all pairs.
    /// @param a Conservative amplitude [force].
    /// @param gamma Friction [energy time / length²].
    /// @param temperature Target temperature [run units].
    /// @param cutoff Interaction radius [length].
    /// @param dt Single-point timestep [time]. MD supplies its own timestep.
    /// @param seed Random stream seed [dimensionless].
    PairDpd(double a, double gamma, double temperature, double cutoff, double dt, std::uint64_t seed = 1);
    /// @brief Use a finite symmetric matrix indexed by force-field type.
    /// @param matrix Pair amplitudes [force].
    /// @param gamma Friction [energy time / length²].
    /// @param temperature Target temperature [run units].
    /// @param cutoff Interaction radius [length].
    /// @param dt Single-point timestep [time].
    /// @param seed Random stream seed [dimensionless].
    PairDpd(const std::vector<std::vector<double>>& matrix, double gamma, double temperature, double cutoff, double dt,
            std::uint64_t seed = 1);
    ~PairDpd() override;
    PairDpd(const PairDpd&) = delete;
    PairDpd& operator=(const PairDpd&) = delete;
    PairDpd(PairDpd&&) noexcept;
    PairDpd& operator=(PairDpd&&) noexcept;

    /// @brief Offset the tag-keyed stream for a restarted driver.
    /// @param step Signed offset [steps].
    void set_step(BigInt step);
    /// @brief Read the latest packed neighbor count after a run (synchronizes).
    /// @return Number of 32 by 32 tiles.
    [[nodiscard]] int packed_tiles() const;
    [[nodiscard]] std::string name() const override { return "dpd"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Identify the stream arguments captured by the tile kernel.
    /// @return Revision used by the graph and initial force caches.
    [[nodiscard]] std::uint64_t graph_epoch() const override { return epoch_; }
    TimestepConsumer* as_timestep_consumer() override { return this; }
    [[nodiscard]] bool timestep_required() const override { return false; }
    void set_timestep(double dt) override;
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    void set_noise_scale(double scale);
    std::uint64_t epoch_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
