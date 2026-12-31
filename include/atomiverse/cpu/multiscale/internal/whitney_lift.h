/// @file cpu/multiscale/internal/whitney_lift.h
/// @brief Minimum Whitney norm for a prescribed anti-plane curl on a planar disk.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/defect_mesh.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Reusable zero-boundary lift. Each instance owns its mesh data and solve workspace.
class WhitneyLift
{
  public:
    /// @param mesh Validated oriented triangulation. It may be destroyed after construction.
    explicit WhitneyLift(const DefectMesh& mesh);

    /// @brief Minimize the integrated squared Whitney field with the given face circulations.
    /// The caller has exclusive use of this instance. Output changes only on success.
    /// @param curl Zero-sum face integrals in mesh order [Burgers periods].
    /// @param edges Canonical edge integrals [Burgers periods], without periodic reduction.
    /// @return Squared Whitney norm [Burgers periods squared].
    /// @throws std::invalid_argument For invalid dimensions or incompatible, nonfinite or unresolved data.
    [[nodiscard]] double solve(std::span<const double> curl, std::span<double> edges);

  private:
    struct Cell
    {
        std::array<int, 3> node, edge;
        std::array<std::array<long double, 2>, 3> gradient;
        long double rotation;
    };

    struct Branch
    {
        int child, parent, edge, sign;
    };

    struct Coupling
    {
        int i, j;
        long double value;
    };

    struct Equation
    {
        long double diagonal, residual, potential, direction, product;
    };

    long double assemble(std::span<const double> curl, long double scale);
    void project();

    std::vector<std::array<int, 2>> edges_;
    std::vector<Cell> cells_;
    std::vector<Branch> tree_;
    std::vector<int> interior_;
    std::vector<Coupling> couplings_;
    std::vector<Equation> equations_;
    std::vector<long double> subtree_, field_;
    std::vector<double> result_;
};

} // namespace ATV::cpu::multiscale::internal
