/// @file cpu/potentials/coul_long.h
/// @brief Real-space screened Coulomb (LAMMPS `pair_style coul/long`) — CPU.
///
/// The short-range half of an Ewald/PME split. Evaluates
///
///   E_real = qqrd2e · Σ_{i<j} q_i q_j · erfc(α r_ij) / r_ij
///
/// over the neighbor list, where α is the Ewald splitting parameter shared
/// with the reciprocal-space `KSpaceEwald` / `KSpacePME` component.
///
/// For a special pair inside the cutoff, replace erfc(αr) by erfc(αr) − (1 − s)
/// (Amber/GAFF: `set_special_bonds(0.0, 0.0, 0.5)`). Reciprocal + self terms
/// are unchanged (LAMMPS convention).
#pragma once

#include <array>
#include <span>

#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/role.h"
#include "atomiverse/cpu/component/curvature_protocol.h"
#include "atomiverse/cpu/component/long_range_protocol.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/pair_curvature.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/cpu/potentials/special_scale.h"

namespace ATV {
namespace cpu {

/// @brief Real-space screened Coulomb force/energy (Ewald/PME real part).
///
/// **Curvature** (`CurvatureSource`): with \(g = \operatorname{erfc}(\alpha
/// r)/r\), \(c = 2\alpha/\sqrt\pi\), \(E = e^{-\alpha^2 r^2}\):
/// \(g' = -\operatorname{erfc}/r^2 - cE/r\),
/// \(g'' = 2\operatorname{erfc}/r^3 + 2cE/r^2 + 2\alpha^2 cE\), Laplacian
/// \(L = g'' + 2g'/r = 2\alpha^2 c E\) (not zero: only the bare
/// \(1/r\) is harmonic) and \(L' = -4\alpha^4 c\,r E\). A special-bond
/// remainder \(-(1-s)/r\) adds its Hessian and no Laplacian. Threaded and
/// batched as the force walk (`md::CurvatureLoop`; erfc and \(E\) from
/// `ewald_erfc.h`).
class CoulLong : public cpu::Potential,
                 public cpu::NeighborConsumer,
                 public cpu::LongRangeParticipant,
                 public cpu::CurvatureSource {
  public:
    /// @brief Real-space Coulomb reads the neighbour charge.
    /// @return This style's ghost declarations.
    static constexpr std::array kGhosts = {
        GhostField::read_stable(kAtom_charge, "CoulLong"),
    };
    std::span<const GhostField> declare_ghosts() const override {
        return kGhosts;
    }

    /// @param alpha  Ewald splitting parameter α [1/Å]. Must match the
    ///               reciprocal-space component.
    /// @param cutoff Real-space cutoff [Å]. The neighbor list must be built
    ///               with a cutoff ≥ this value.
    CoulLong(double alpha, double cutoff);

    std::string name() const override { return "coul/long"; }
    const NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }
    const LongRangeParticipant* as_long_range_participant() const override {
        return this;
    }
    LongRangeContract long_range_contract() const override {
        return {LongRangeRole::RealSpace, alpha_, cutoff_, AccReal(0)};
    }

    CurvatureSource* as_curvature_source() override { return this; }
    void add_curvature(const LaunchContext& ctx,
                       const CurvatureRows& rows) override;

    AccReal neighbor_cutoff() const override { return cutoff_; }
    AccReal pair_cutoff() const { return cutoff_; }

    /// @brief Real-space special-bonds weights (LAMMPS special_bonds).
    /// @param s12 1-2 scale (zero still subtracts the bare interaction).
    /// @param s13 1-3 scale.
    /// @param s14 1-4 scale (Amber/GAFF: 0.5).
    CoulLong& set_special_bonds(double s12, double s13, double s14) &;
    CoulLong set_special_bonds(double s12, double s13, double s14) &&;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    double alpha_;
    double cutoff_, cutoff_sq_;
    double s12_ = 1.0, s13_ = 1.0, s14_ = 1.0;
    bool any_special_ = false;
    md::SpecialScaleTable special_;
    unsigned long long special_version_ = 0;

    md::PairLoop loop_; ///< shared CPU pair walk (cached row partition)
    md::CurvatureLoop curvature_; ///< its curvature twin (`add_curvature`)
};

} // namespace cpu
} // namespace ATV
