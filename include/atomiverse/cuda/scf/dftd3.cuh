/// @file cuda/scf/dftd3.cuh
/// @brief Isolated two-body D3(BJ) correction.
#pragma once
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <string>

namespace ATV::cuda::scf
{
/// @brief Geometry-only D3(BJ) Potential for elemental Z=1..103.
/// Add once beside the electronic evaluator. Uses the run's physical units,
/// supplies no ATM term or stress. Register a NeighborList with positive
/// skin covering both cutoffs (32 Å for PBE). Use an orthorhombic cell
/// with each edge longer than twice the search radius. Along each axis
/// twice the maximum displacement from atom zero plus the search radius
/// must fit inside the cell.
class D3BJ final : public cuda::Potential, public NeighborConsumer
{
  public:
    /// @brief Construct with PBE defaults and hard cutoffs.
    /// @param s6 C6 scale (dimensionless).
    /// @param s8 C8 scale (dimensionless).
    /// @param a1 BJ radius scale (dimensionless).
    /// @param a2 BJ offset [Bohr].
    /// @param cn_cutoff Coordination cutoff [Bohr].
    /// @param pair_cutoff Two-body cutoff [Bohr].
    explicit D3BJ(double s6 = 1, double s8 = 0.7875, double a1 = 0.4289, double a2 = 4.4407, double cn_cutoff = 40,
                  double pair_cutoff = 60);
    D3BJ(const D3BJ&) = delete;
    D3BJ& operator=(const D3BJ&) = delete;
    ~D3BJ() override;
    D3BJ(D3BJ&&) noexcept;

    /// @brief Component name. @return "d3bj".
    [[nodiscard]] std::string name() const override { return "d3bj"; }
    /// @brief Require a full cluster list. @return This consumer.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Required interaction radius. @return Radius in Å.
    [[nodiscard]] double neighbor_cutoff() const override;
    /// @brief Prepare storage and conversions. @param ctx Parent setup.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate energy and requested forces. @param ctx Parent execution.
    void launch(const LaunchContext& ctx) override;
    /// @brief Release device storage. @param ctx Parent teardown.
    void destroy(const DestroyContext& ctx) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const double s6_, s8_, a1_, a2_, cn_cutoff_, pair_cutoff_;
};
} // namespace ATV::cuda::scf
