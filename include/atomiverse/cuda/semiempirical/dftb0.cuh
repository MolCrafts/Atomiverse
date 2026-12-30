#pragma once
#include "atomiverse/cuda/component/semiempirical.cuh"
#include <memory>

namespace ATV::cuda::semiempirical
{
/// @brief Neutral, closed-shell non-SCC DFTB with mio-1-1 H/C/N/O parameters.
/// Standalone calls convert Frame units. Attached evaluations use metal units.
class DFTB0 final : public Semiempirical
{
  public:
    /// @brief Construct an idle method.
    DFTB0();
    ~DFTB0() override;
    [[nodiscard]] std::string name() const override { return "dftb0"; }
    void build(const BuildContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    struct Workspace;
    std::unique_ptr<Workspace> work_;
};
} // namespace ATV::cuda::semiempirical
