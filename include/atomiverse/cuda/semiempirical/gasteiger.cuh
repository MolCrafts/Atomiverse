#pragma once
#include "atomiverse/cuda/component/component.cuh"
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical
{
/// @brief PEOE charges [run units] on an explicit-bond Frame with GAS type IDs
/// from cpu::semiempirical::GasteigerCharges::type_id.
class GasteigerCharges final : public Component
{
  public:
    [[nodiscard]] std::string name() const override { return "gasteiger"; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    /// @brief Prepare adjacency and scratch for one molecular graph.
    /// @param ctx Frame with GAS type IDs and explicit bonds.
    void build(const BuildContext& ctx) override;
    /// @brief Equalize from the GAS seeds and publish per-atom charges.
    /// @param ctx Evaluation step with the destination Frame.
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    int blocks_ = 0;
    thrust::device_vector<unsigned char> types_;
    thrust::device_vector<std::size_t> offsets_, neighbors_;
    thrust::device_vector<double> scratch_;
};
} // namespace ATV::cuda::semiempirical
