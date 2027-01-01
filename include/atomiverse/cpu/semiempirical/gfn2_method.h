#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/semiempirical/scc_controls.h"

namespace ATV::cpu::semiempirical
{

/// @brief GFN2-xTB energy and analytic nuclear forces for H/C/N/O/F/P/S
///        (Bannwarth, Ehlert, Grimme, JCTC 2019).
///
/// Molecular energy with integer occupations at 0 K: STO-*n*G valence basis, CN'-shifted H⁰
/// (double-exponential CN), shell-resolved isotropic SCC, on-site
/// third-order, anisotropic electrostatics (charge–dipole, dipole–dipole,
/// charge–quadrupole) + dipole/quadrupole AXC on cumulative atomic
/// multipoles of every atom, screened repulsion and self-consistent D4
/// (C6 scaled by the SCC charges). AES and D4 enter the Fock as
/// \f$\partial E/\partial P\f$, so the converged energy is stationary in
/// the density and the analytic gradient is its exact derivative
/// (Hellmann–Feynman + Pulay with frozen-\f$P\f$ multipole chains). Parameters
/// are static in-tree tables. The SCC tolerance also bounds the change of the
/// atomic dipoles [e·Bohr] and quadrupoles [e·Bohr²]. Units: energy [eV], positions [Å], forces [eV/Å].
///
/// Standalone calls supply their own full neighbor list. On a driver, the
/// interaction cutoff in run units must cover all unwrapped molecular pairs
/// at every geometry. Use positive skin at equality or give the cutoff
/// extra margin. Lattice mode requires a reach of 50 Bohr.
/// @code
///   cpu::semiempirical::GFN2 gfn2;
///   gfn2.calc_forces(frame);
///   eval.set_neighbor(cpu::NeighborList<>{4.0, 0.3}); // molecule shorter than 4 Å in metal units
///   eval.on(evaluate::Phase::evaluate).add(std::move(gfn2));
///   // FD Hessian of the analytic G: cpu::vib::Hessian + on(vib::Phase::force).
/// @endcode
class GFN2 : public cpu::Semiempirical,
             public cpu::QmEvaluator,
             public cpu::NeighborConsumer,
             public ATV::semiempirical::SccControls
{
  public:
    /// @brief GFN2-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless). The alpha and beta
    ///        populations differ by multiplicity − 1.
    /// @param boundary Isolated cluster or neutral three-dimensional singlet lattice at Gamma.
    /// @param spin_scale Finite, dimensionless shell spin coupling. Zero shares spatial orbitals.
    /// @throws std::invalid_argument for invalid multiplicity or scale, or a lattice
    ///         with charge, unpaired electrons or nonzero spin coupling.
    explicit GFN2(int charge = 0, int multiplicity = 1, DftbBoundary boundary = DftbBoundary::cluster,
                  double spin_scale = 0.);

    /// @brief Replace the collinear spin interaction without changing the multiplicity.
    /// @param scale Finite, dimensionless multiplier of the shell spin constants.
    ///        One gives the full interaction. Zero restores shared spatial orbitals.
    /// @throws std::invalid_argument for a nonfinite scale or nonzero lattice coupling.
    /// @throws std::logic_error if switching orbital layouts between build and destroy.
    void set_spin_polarization(double scale);

    /// @brief Scale of the collinear spin interaction on isolated molecules.
    /// @return Dimensionless multiplier of the shell spin constants.
    [[nodiscard]] double spin_scale() const { return spin_scale_; }

    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }

    /// @brief Boundary treatment of the Hamiltonian.
    /// @return Cluster or lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }

    /// @brief Evaluate the periodic virial, preserving the input forces.
    /// @param frame Geometry in run units. Receives energy, charges and extensive virial.
    /// @return Compression-positive tensor stress in Frame pressure units, xx, yy, zz, xy, xz, yz.
    std::array<double, 6> calc_stress(Frame& frame);

#include "gfn2/lattice.inc"

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }

    /// @brief Replace the static electric field relative to the input coordinate origin.
    /// @param field Finite Cartesian components [Eh/(e·Bohr)]. Zero removes the field.
    /// @throws std::invalid_argument for nonfinite components or a nonzero field on a lattice.
    void set_electric_field(const std::array<double, 3>& field);

    /// @brief Uniform electric field in the laboratory frame.
    /// @return Cartesian components [Eh/(e·Bohr)], initially zero.
    [[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

#include "gfn2/evaluator.inc"

    /// @brief Last SCC residual (populations and multipoles).
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

#include "gfn2/scc_workspace.inc"
};

} // namespace ATV::cpu::semiempirical
