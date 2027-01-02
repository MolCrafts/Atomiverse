/// @file cuda/semiempirical/ipea.cuh
#pragma once
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/semiempirical.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include "atomiverse/semiempirical/scc_controls.h"
#include <memory>

namespace ATV::cuda::semiempirical
{
namespace internal
{
struct Gfn1Workspace;
}

/// @brief Isolated IPEA-xTB free energy and analytic forces at 300 K.
/// Register a neighbor list covering every intramolecular distance.
class IPEA final : public Semiempirical,
                   public NeighborConsumer,
                   public cuda::driver::internal::InputGeometry,
                   public ATV::semiempirical::SccControls
{
  public:
    /// @brief Ground state of a closed-shell H/C/N/O molecule.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (one).
    explicit IPEA(int charge = 0, int multiplicity = 1);
    IPEA(IPEA&&) noexcept;
    IPEA(const IPEA&) = delete;
    IPEA& operator=(const IPEA&) = delete;
    ~IPEA() override;

    /// @return Net molecular charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @return Spin multiplicity 2S+1.
    [[nodiscard]] int multiplicity() const { return 1; }
    /// @return Maximum accepted shell population residual [e].
    [[nodiscard]] double last_scc_residual() const { return residual_; }
    [[nodiscard]] std::string name() const override { return "ipea"; }
    [[nodiscard]] bool graph_capturable() const override { return false; }
    [[nodiscard]] double neighbor_cutoff() const override { return 0; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    InputGeometry* as_input_geometry() override { return this; }
    void upload_geometry(std::span<const Position> positions, double angstrom_per_unit) override;
    void require_changeable_() const override;
    void invalidate_results() noexcept override;
    void on_controls_changed_() override { invalidate_results(); }
    std::unique_ptr<internal::Gfn1Workspace> work_;
    int charge_;
    double residual_ = 0;
};
} // namespace ATV::cuda::semiempirical
