#pragma once
#include "atomiverse/core/precision.h"
#include "atomiverse/core/scf/rt_td.h"

namespace ATV::cpu {
class Frame;
}
namespace ATV::cuda::scf {
class RHF;
/// @brief Closed-shell real-time TDHF after a length-gauge impulse at fixed nuclei.
class RTTDHF {
  public:
    /// @brief Configure exponential midpoint propagation.
    /// @param reference Borrowed molecular RHF, run anew for each Frame.
    /// @param timestep Step length [atomic time units].
    /// @param steps Number of full steps.
    /// @param kick Integrated electric field [atomic units], electron potential +E·r.
    /// @param frozen Keep the initial canonical Fock operator fixed.
    /// @param stride Steps between complex density snapshots.
    RTTDHF(RHF& reference, double timestep, BigInt steps,
           std::array<double, 3> kick, bool frozen = false, BigInt stride = 1);
    /// @brief Solve RHF and propagate the occupied orbitals.
    /// @param frame Molecular geometry in run units. Retains ground-state RHF results.
    /// @return Dipole, invariant and density history in atomic units.
    ATV::scf::RTTrajectory run(cpu::Frame& frame) const;

  private:
    RHF& reference_;
    double dt_;
    BigInt steps_;
    std::array<double, 3> kick_;
    bool frozen_;
    BigInt stride_;
};
} // namespace ATV::cuda::scf
