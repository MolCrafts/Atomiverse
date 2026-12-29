#pragma once
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda::electrodes
{
/// @brief Applied-potential work on the current owned charges.
class ChargingWork : public Potential
{
  public:
    /// @brief Register the applied potentials.
    /// @param types Electrode type IDs.
    /// @param potentials Corresponding potentials [run potential].
    ChargingWork(std::vector<int> types, std::vector<double> potentials);
    ~ChargingWork() override;
    ChargingWork(const ChargingWork&) = delete;
    ChargingWork& operator=(const ChargingWork&) = delete;
    ChargingWork& operator=(ChargingWork&&) = delete;
    ChargingWork(ChargingWork&&) noexcept;
    [[nodiscard]] std::string name() const override { return "charging_work"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    /// @brief Read the last retrieved work.
    /// @return Negative potential times charge summed over electrodes [run energy].
    [[nodiscard]] double last_work() const { return last_; }

  private:
    std::vector<int> types_;
    std::vector<double> volts_;
    double last_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda::electrodes
