/// @file cpu/multiscale/internal/weighted_eam.h
/// @brief Analytic embedded-atom site energies and continuous energy transfer.
#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "atomiverse/cpu/multiscale/internal/site_pairs.h"
#include "atomiverse/cpu/potentials/eam_potential.h"

namespace ATV::cpu::multiscale::internal
{

struct EAMSite
{
    double density{}; ///< Unweighted electron density [1].
    double energy{};  ///< Unweighted embedding energy plus half the incident pair energy [eV].
    Vec3 force;       ///< Negative gradient of the weighted potential [eV/Angstrom].
    Vec3 current;     ///< Coefficient of this site's velocity in the inward power [eV/Angstrom].
};

struct EAMPartition
{
    double energy;                ///< Weighted potential energy [eV].
    std::array<double, 6> virial; ///< Weighted virial [eV] in xx, yy, zz, xy, xz, yz order.
};

/// @brief Evaluate a fixed material partition on a complete physical half list.
class WeightedEAM
{
  public:
    /// @param potential Single-element analytic EAM.
    /// @param count Number of sites, in [2, 4096].
    /// @param cutoff Positive interaction range [Angstrom].
    /// @param width Quintic switching width in [cutoff / 4096, cutoff] [Angstrom]. Zero uses the native hard cutoff.
    /// @throws std::invalid_argument For invalid sizes, ranges or overflow.
    WeightedEAM(EAMPotential potential, int count, double cutoff, double width);

    /// @brief Evaluate site quantities using the workspace owned by this instance.
    /// The current assumes unweighted dynamics and fixed weights between cutoff events.
    /// It excludes discrete jumps in the embedding energy at a hard cutoff.
    /// @param bonds Unique i < j pairs in lexicographic order, including any skin [Angstrom].
    /// @param weights One material fraction in [0, 1] per site.
    /// @param sites One result per site, overwritten only on success.
    /// @return Weighted potential energy and virial.
    /// @throws std::invalid_argument For invalid inputs or numerical overflow.
    [[nodiscard]] EAMPartition evaluate(std::span<const SiteBond> bonds, std::span<const double> weights,
                                        std::span<EAMSite> sites);

  private:
    struct DensityTerm
    {
        double r2, density, half_weight, shifted_pair;
    };
    struct ForceTerm
    {
        double nx, ny, nz, force, current_i, current_j;
        bool active;
    };

    EAMPotential potential_;
    double cutoff_;
    double width_;
    double shift_;
    std::vector<EAMSite> scratch_;
    std::vector<double> derivative_;
    std::vector<DensityTerm> density_block_;
    std::vector<ForceTerm> force_block_;
};

/// @brief Project the Hessian of a nonperiodic Sutton–Chen cluster onto nodal displacements.
/// All sites contribute to the energy, including those with a zero displacement row.
/// This static assembly does not require positive definiteness or remove rigid modes.
/// @param potential Single-element analytic EAM.
/// @param reference Positions of 2 to 4096 sites [Angstrom].
/// @param weights Signed displacement map H, one row per site in row-major order.
/// @param free_nodes Number of columns of H, in [1, 256].
/// @param cutoff Positive interaction range [Angstrom].
/// @param width Quintic switching width in [cutoff / 4096, cutoff] [Angstrom].
/// @return Dense row-major Hessian in interleaved nodal xyz order [eV/Angstrom²].
/// @throws std::invalid_argument For invalid inputs, zero site density or overflow.
[[nodiscard]] std::vector<double> projected_stiffness(EAMPotential potential, std::span<const Vec3> reference,
                                                      std::span<const double> weights, std::size_t free_nodes,
                                                      double cutoff, double width);

/// @brief Check a projected elastic operator before using it for an isolated Verlet step.
/// The caller supplies H and K from the same projection. Check column independence and
/// positive definiteness after diagonal scaling, with a margin of 64 d double epsilons
/// for each normalized matrix of order d. Require step² sum_j |K_ij| < 4 M_(i/3).
/// This sufficient bound does not cover a split integrator or a temperature update.
/// @param weights Row-major displacement map H for 2 to 4096 sites, at least as many sites as free nodes.
/// @param stiffness Exactly symmetric row-major K in interleaved free-node xyz order [eV/Angstrom²].
/// @param free_mass One positive lumped mass per free node, 1 to 256 entries [eV fs²/Angstrom²].
/// @param step Positive elastic time step [fs].
/// @throws std::invalid_argument For invalid inputs, unresolved directions or failure of the strict bound.
void check_projected_step(std::span<const double> weights, std::span<const double> stiffness,
                          std::span<const double> free_mass, double step);

/// @brief Check the projected stiffness K and slow part S of an objective preload split.
/// Supply free blocks from the same projection, with the layout and units of check_projected_step.
/// Both must pass that check at the macro step. Also require S − 64 d ε D to be positive definite,
/// where d is the free dimension, ε is double precision epsilon and D repeats each node's
/// tr(K_aa) + |tr(K_aa − S_aa)| across xyz. This guards against apparent stiffness from cancellation.
/// Unresolved pivots can reject very soft positive modes near this margin.
/// This static check does not certify the stability of the coupled time integration.
/// @throws std::invalid_argument For invalid inputs, unresolved modes or failure of either step bound.
void check_projected_split(std::span<const double> weights, std::span<const double> stiffness,
                           std::span<const double> slow, std::span<const double> free_mass, double step);

} // namespace ATV::cpu::multiscale::internal
