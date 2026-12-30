#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/core/scf/rt_td.h"
#include <variant>

namespace ATV::cpu
{
class Frame;
namespace scf
{
class RHF;
class UHF;
/// @brief Real-time TDHF after a length-gauge impulse at fixed nuclei.
/// Use converged, field-free molecular RHF or UHF in vacuum with integral Aufbau
/// occupations, direct Coulomb and exact exchange. RI, X2C, ECPs, ghost atoms,
/// embedded charges and solvent are unsupported.
/// The reference max_memory_mb (4000 MB by default) covers the dense ERIs, complex
/// work matrices, samples and saved densities. Set it before run(), for
/// example to 22000 MB for the 30-water STO-3G replay.
class RTTDHF
{
  public:
    /// @brief Configure exponential midpoint propagation.
    /// @param reference Borrowed molecular RHF, run anew for each Frame.
    /// @param timestep Step length [atomic time units].
    /// @param steps Number of full steps.
    /// @param kick Integrated electric field [atomic units], electron potential +E·r.
    /// @param frozen Keep the initial canonical Fock operator fixed.
    /// @param stride Steps between complex density snapshots.
    RTTDHF(RHF& reference, double timestep, BigInt steps, std::array<double, 3> kick, bool frozen = false,
           BigInt stride = 1);
    /// @brief Propagate both spin channels with a shared Coulomb potential.
    /// @param reference Borrowed molecular UHF, run anew for each Frame.
    /// @param timestep Step length [atomic time units].
    /// @param steps Number of full steps.
    /// @param kick Common integrated field [atomic units], electron potential +E·r.
    /// @param frozen Keep the initial canonical spin Focks fixed.
    /// @param stride Steps between spin-summed AO density snapshots.
    RTTDHF(UHF& reference, double timestep, BigInt steps, std::array<double, 3> kick, bool frozen = false,
           BigInt stride = 1);
    /// @brief Solve HF and propagate the occupied orbitals.
    /// Reference preparation caps the gradient tolerance at 1e-12 Hartree
    /// and restores the borrowed setting on return or exception.
    /// @param frame Molecular geometry in run units. Retains ground-state HF results.
    /// @throws std::length_error If the estimated trajectory and workspace exceed the reference memory budget.
    /// @return Dipole, invariant and density history in atomic units.
    ATV::scf::RTTrajectory run(Frame& frame) const;

  private:
    std::variant<RHF*, UHF*> reference_;
    ATV::scf::internal::RTImpulse impulse_;
};
} // namespace scf
} // namespace ATV::cpu
