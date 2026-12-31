/// @file cpu/multiscale/internal/eam_difference.h
/// @brief Preloaded difference between a finite EAM cluster and its isolated lower part.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/remap_energy.h"
#include "atomiverse/cpu/multiscale/internal/weighted_eam.h"

namespace ATV::cpu::multiscale::internal
{

class CompensatedSum;

/// @brief Two nonperiodic clusters with a common lower configuration and fixed site order.
class EAMDifference
{
  public:
    /// @param potential Single-element analytic EAM.
    /// @param reference Lower reference positions R [Angstrom], at least two sites, copied on construction.
    /// @param upper_count Positive number of upper sites, at most 4096 sites in total.
    /// @param cutoff Strict interaction range [Angstrom].
    /// @param width Quintic switching width as in WeightedEAM [Angstrom], zero for a hard cutoff.
    /// @param capacity Positive maximum number of unordered pairs inside the cutoff in any one cluster.
    /// @param rule Keep the reference forces fixed or rotate them with the lower bonds.
    /// @throws std::invalid_argument For invalid geometry, parameters, insufficient capacity or overflow.
    EAMDifference(EAMPotential potential, std::span<const Vec3> reference, int upper_count, double cutoff, double width,
                  int capacity, Preload rule = Preload::Linear);

    /// @brief Return the projected reference Hessian minus the curvature already in the preload.
    /// The linear rule uses the full Hessian. The objective rule subtracts the geometric
    /// term with the same frozen bond coefficients as evaluate(). No stability check is made.
    /// @param weights Signed displacement map, one row per lower site in row-major order.
    /// @param nodes Number of mapped nodes, in [1, 256].
    /// @return Row-major matrix in interleaved nodal xyz order [eV/Angstrom²].
    /// @throws std::invalid_argument For invalid maps, a hard cutoff, zero density or overflow.
    [[nodiscard]] std::vector<double> slow_stiffness(std::span<const double> weights, std::size_t nodes) const;

    /// @brief Resolve the potential terms of an instantaneous change of representation.
    /// @param original Original lower positions in reference order [Angstrom].
    /// @param displacement Reconstructed lower displacements from the reference [Angstrom].
    /// @param upper Unchanged upper positions [Angstrom].
    /// @return Four absolute energies, signed reference work and the separate quadratic preload energy [eV].
    /// @throws std::invalid_argument For invalid dimensions, geometry, capacity or overflow.
    [[nodiscard]] RemapPotential remap(std::span<const Vec3> original, std::span<const Vec3> displacement,
                                       std::span<const Vec3> upper);

    /// @brief Evaluate both clusters at y = R + d using the workspace owned by this instance.
    /// @param displacement Lower displacements d [Angstrom].
    /// @param upper Absolute upper positions x [Angstrom].
    /// @param forces Negative gradient [eV/Angstrom], lower then upper, overwritten only on success. May alias inputs.
    /// @return E(y, x) - E(y) - F(R) dot d + V2 [eV]. The isolated reference sets F(R).
    /// V2 vanishes for a linear preload. The objective rule adds the signed geometric stiffness term.
    /// @throws std::invalid_argument For invalid sizes, geometry, insufficient capacity or overflow.
    [[nodiscard]] double evaluate(std::span<const Vec3> displacement, std::span<const Vec3> upper,
                                  std::span<Vec3> forces);

  private:
    [[nodiscard]] std::span<SiteBond> bonds(std::span<const Vec3> positions);

    void objective(std::span<const Vec3> displacement, CompensatedSum& work, CompensatedSum& geometric);

    struct ReferenceBond
    {
        int neighbor;
        double alpha;
    };
    struct LowerChange
    {
        long double density, slope;
        std::array<long double, 3> force;
    };
    WeightedEAM full_, lower_;
    EAMPotential potential_;
    double cutoff_, width_, cutoff_squared_, shift_, reference_energy_;
    std::vector<LowerChange> change_;
    Preload rule_;
    std::vector<std::vector<ReferenceBond>> reference_bonds_;
    std::vector<Vec3> reference_, preload_, positions_;
    std::vector<double> weights_;
    std::vector<EAMSite> sites_, isolated_;
    std::vector<SiteBond> pairs_;
};

} // namespace ATV::cpu::multiscale::internal
