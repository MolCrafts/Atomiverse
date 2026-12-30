#pragma once
#include "atomiverse/core/semiempirical/internal/gasteiger.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::semiempirical
{
/// @brief PEOE charges [run units] for a GAS-typed Frame with explicit bonds.
class GasteigerCharges final : public Component
{
  public:
    /// @brief Resolve a GAS label for kAtom_type.
    /// @param label GAS atom type name.
    /// @return Zero-based parameter index.
    static int type_id(const std::string& label) { return ATV::semiempirical::internal::gas_type(label); }
    [[nodiscard]] std::string name() const override { return "gasteiger"; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Prepare adjacency and scratch for one molecular graph.
    /// @param ctx Frame with GAS type IDs and explicit bonds.
    void build(const BuildContext& ctx) override;
    /// @brief Equalize from the GAS seeds and publish per-atom charges.
    /// @param ctx Evaluation step with the destination Frame.
    void launch(const LaunchContext& ctx) override;

  private:
    ATV::semiempirical::internal::GasGraph graph_;
    std::vector<double> q_, chi_;
};
} // namespace ATV::cpu::semiempirical
