/// @file cuda/semiempirical/dftb2.cuh
/// @brief Molecular self-consistent-charge density-functional tight binding.
#pragma once

#include "atomiverse/cpu/semiempirical/dftb_sk_set.h"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/semiempirical.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include "atomiverse/semiempirical/scc_controls.h"
#include <limits>
#include <memory>

namespace ATV::cuda::semiempirical
{
/// @brief Closed-shell H/C/N/O SCC-DFTB at zero temperature (Elstner et al., 1998).
/// In a driver, register a NeighborList covering the entire molecule.
class DFTB2 final : public Semiempirical,
                    public NeighborConsumer,
                    public cuda::driver::internal::InputGeometry,
                    public ATV::semiempirical::SccControls
{
  public:
    /// @param sk_set Built-in mio or 3ob parameters.
    /// @param charge Net molecular charge [e].
    explicit DFTB2(cpu::semiempirical::DftbSkSet sk_set, int charge = 0);
    ~DFTB2() override;
    /// @return Net molecular charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @return Slater-Koster parameter set.
    [[nodiscard]] cpu::semiempirical::DftbSkSet sk_set() const { return sk_set_; }
    /// @return Largest absolute charge change [e] at convergence.
    [[nodiscard]] double last_scc_residual() const { return residual_; }
    [[nodiscard]] std::string name() const override { return "dftb2"; }
    [[nodiscard]] bool graph_capturable() const override { return false; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @return No fixed short-range cutoff. Every molecular partner is required.
    [[nodiscard]] double neighbor_cutoff() const override { return 0.; }
    void invalidate_results() noexcept override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void on_retrieve(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    InputGeometry* as_input_geometry() override { return this; }
    void upload_geometry(std::span<const Position> positions, double angstrom_per_unit) override;
    void require_changeable_() const override;
    void on_controls_changed_() override { invalidate_results(); }
    struct Workspace;
    std::unique_ptr<Workspace> work_;
    cpu::semiempirical::DftbSkSet sk_set_;
    int charge_;
    double residual_ = std::numeric_limits<double>::quiet_NaN();
};
} // namespace ATV::cuda::semiempirical
