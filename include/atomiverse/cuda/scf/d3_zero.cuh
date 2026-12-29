/// @file cuda/scf/d3_zero.cuh
/// @brief Isolated two-body D3(0) correction.
#pragma once
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include <memory>
#include <string>

namespace ATV::cuda::scf
{
/// @brief Geometry-only D3(0) Potential for elemental Z=1..103.
/// Add once beside the electronic evaluator. Uses the run's physical units,
/// supplies no ATM term or stress. Register a NeighborList with positive
/// skin covering both cutoffs (32 Å for PBE). Use an orthorhombic cell
/// with each edge longer than twice the search radius. Along each axis
/// twice the maximum displacement from atom zero plus the search radius
/// must fit inside the cell.
class D3Zero final : public cuda::Potential, public NeighborConsumer
{
  public:
    /// @brief Construct with PBE defaults and hard cutoffs.
    /// @param s6 C6 scale (dimensionless).
    /// @param s8 C8 scale (dimensionless).
    /// @param rs6 Sixth-order radius scale (dimensionless).
    /// @param rs8 Eighth-order radius scale (dimensionless).
    /// @param cn_cutoff Coordination cutoff [Bohr].
    /// @param pair_cutoff Two-body cutoff [Bohr].
    explicit D3Zero(double s6 = 1, double s8 = 0.722, double rs6 = 1.217, double rs8 = 1, double cn_cutoff = 40,
                    double pair_cutoff = 60);
    D3Zero(const D3Zero&) = delete;
    D3Zero& operator=(const D3Zero&) = delete;
    ~D3Zero() override;
    D3Zero(D3Zero&&) noexcept;

    /// @brief Component name. @return "d3zero".
    [[nodiscard]] std::string name() const override { return "d3zero"; }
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
    const double s6_, s8_, rs6_, rs8_, cn_cutoff_, pair_cutoff_;
};
} // namespace ATV::cuda::scf
