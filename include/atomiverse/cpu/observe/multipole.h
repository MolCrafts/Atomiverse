/// @file cpu/observe/multipole.h
/// @brief MultipoleObserver — molecular dipole and traceless quadrupole from
///        a converged mean-field wavefunction.
///
/// Observer kind (FrameImmutable|Deferred): consumes the sibling method's
/// `scf::MeanFieldOutputs` (SlaterDeterminant + shells + optional c2s),
/// rebuilds the multipole one-electron integrals about the center of nuclear
/// charge, and writes:
///
///   - `frame.meta.get(kDipole)`          dipole [run charge·length], (x,y,z)
///   - `frame.meta.get(kQuadrupole)`      traceless Buckingham quadrupole
///                                        [run charge·length²], packed xx,xy,xz,yy,yz,zz
///   - `frame.meta.get(kMultipoleOrigin)` expansion origin [run length]
///
/// μ = Σ_A Z_A R_A − Tr(P·r); Θ_ab = ½Σ q (3 r_a r_b − r² δ_ab). The origin
/// convention (center of nuclear charge) is reported with the numbers —
/// dipoles of charged systems and quadrupoles of dipolar systems are
/// origin-bound (μ′ = μ − q_tot·d under a shift d). Szabo & Ostlund,
/// properties; integrals per Obara & Saika, J. Chem. Phys. 84, 3963 (1986).
///
/// No default bindings: bind at the host driver's end-of-step phase, like
/// `OrbitalInfoObserver`. Integrals are private scratch — never on Frame.
#pragma once

#include <array>

#include "atomiverse/cpu/component/observer.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

namespace ATV::cpu
{

/// @brief Dipole + traceless quadrupole observer over MeanFieldOutputs.
class MultipoleObserver : public Observer
{
  public:
    /// @brief Wire to a mean-field method's shared outputs.
    /// @param handle The method's `result_handle()` (determinant + shells +
    ///        c2s); values are read at launch time, after the method ran.
    explicit MultipoleObserver(scf::MeanFieldOutputs handle);

    /// @brief Component identifier.
    /// @return "multipole_observer".
    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "multipole_observer"; }

    /// @brief Prepare conversions and storage for the next publication.
    /// @param ctx Build context with the run units.
    void build(const BuildContext& ctx) override;

    /// @brief Compute μ/Θ from the current determinant and write frame.meta.
    /// @param ctx Launch context with the current geometry.
    void launch(const LaunchContext& ctx) override;

    /// @brief Dipole from the last launch [a.u., e·Bohr].
    /// @return (x,y,z) components.
    [[nodiscard]] std::array<double, 3> dipole_au() const { return dipole_au_; }

    /// @brief Dipole from the last launch [Debye].
    /// @return (x,y,z) components.
    [[nodiscard]] std::array<double, 3> dipole_debye() const;

    /// @brief Traceless quadrupole from the last launch [D·Å].
    /// @return Packed xx,xy,xz,yy,yz,zz.
    [[nodiscard]] std::array<double, 6> quadrupole_buckingham() const;

    /// @brief Expansion origin from the last launch [Å].
    /// @return (x,y,z), center of nuclear charge.
    [[nodiscard]] std::array<double, 3> origin_angstrom() const { return origin_ang_; }

  private:
    void prepare_(const units::PhysicalUnits& /*run*/);
    units::Conversion position_to_bohr_, dipole_to_run_, quadrupole_to_run_, origin_to_run_;
    scf::MeanFieldOutputs handle_;
    MetaMap pending_;
    static constexpr std::size_t width = scf::kMaxNCartOrbital;
    std::array<double, 10 * width * width> moments_{};
    std::array<double, width * width> density_{};
    std::array<double, 3> dipole_au_{};
    std::array<double, 6> quad_au_{}; // traceless, [e·Bohr²]
    std::array<double, 3> origin_ang_{};
};

} // namespace ATV::cpu
