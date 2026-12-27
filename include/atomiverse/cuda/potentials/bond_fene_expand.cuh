#pragma once
#include "atomiverse/core/internal/fene_expand.h"
#include "atomiverse/cuda/potentials/bond.cuh"

namespace ATV::python {
struct FeneExpandBinding;
}

namespace ATV::cuda {
/// @brief Expanded FENE spring and repulsive core at signed r - delta.
class BondFeneExpand final : public Bond {
  public:
    /// @brief Supply one coefficient of each kind per bond type.
    /// @param K Positive stiffness [energy/length²].
    /// @param R0 Positive extension scale [length].
    /// @param epsilon Nonnegative core energy [energy].
    /// @param sigma Positive LJ diameter [length].
    /// @param delta Signed radial offset [length].
    BondFeneExpand(std::vector<double> K, std::vector<double> R0,
                   std::vector<double> epsilon, std::vector<double> sigma,
                   std::vector<double> delta);

    /// @brief Component identifier.
    /// @return The expanded FENE style name.
    std::string name() const override { return "fene_expand_bond"; }

    /// @brief The launch uses only preallocated storage.
    /// @return True.
    bool graph_capturable() const override { return true; }
    /// @brief Upload the coefficient table and initialize the clamp indicator.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Report a clamped bond once per run.
    /// @param ctx Retrieval context.
    void on_retrieve(const BuildContext& ctx) override;
    /// @brief Release device storage.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    friend struct ATV::python::FeneExpandBinding;
    using Row = ATV::internal::FeneExpandCoeff;
    explicit BondFeneExpand(const std::vector<Row>& rows) : coeffs_(rows) {}
    void compute(const LaunchContext& ctx) override;
    std::vector<Row> coeffs_;
    Row* rows_ = nullptr;
    int* clamped_ = nullptr;
};
} // namespace ATV::cuda
