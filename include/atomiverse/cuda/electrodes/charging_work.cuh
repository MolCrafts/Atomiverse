#pragma once
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda::electrodes {
/// @brief Applied-potential work on the current owned charges.
class ChargingWork : public Potential {
  public:
    /// @brief Register the applied potentials.
    /// @param types Electrode type IDs.
    /// @param potentials Corresponding potentials [run potential].
    ChargingWork(std::vector<int> types, std::vector<double> potentials);
    ~ChargingWork() override;
    ChargingWork(ChargingWork&&) noexcept;
    std::string name() const override { return "charging_work"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    /// @brief Read the last retrieved work.
    /// @return Negative potential times charge summed over electrodes [run energy].
    double last_work() const { return last_; }

  private:
    std::vector<int> types_;
    std::vector<double> volts_;
    double last_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda::electrodes
