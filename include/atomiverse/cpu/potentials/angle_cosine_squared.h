/// @file cpu/potentials/angle_cosine_squared.h
/// @brief LAMMPS cosine/squared angle potential.
/// Port of src/MOLECULE/angle_cosine_squared.cpp (coeff and compute) and
/// src/angle.cpp (ev_tally), c7ae612a9497437412cb787b78769570f48653dd.
/// Copyright (2003) Sandia Corporation. GNU General Public License.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/angle.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {

/// @brief Per-type energy K (cos θ − cos θ₀)² on Frame angle triples.
/// Nonzero collinear arms have zero force. A zero-length arm is invalid.
class AngleCosineSquared : public Angle {
  public:
    /// @brief Store one finite coefficient pair per zero-based type.
    /// @param K Stiffnesses in run energy units.
    /// @param theta0 Equilibrium angles in radians.
    /// @throws std::invalid_argument for empty, unequal or nonfinite tables.
    AngleCosineSquared(std::vector<double> K, std::vector<double> theta0);

    /// @brief Identify the angle style.
    /// @return Component name.
    std::string name() const override { return "cosine_squared_angle"; }

    /// @brief Reserve force scratch.
    /// @param ctx Frame and execution services.
    void build(const BuildContext& ctx) override;
    /// @brief Release resolved tuples and report missing partners.
    /// @param ctx Execution services.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> K_, cos0_;
    md::DropTally drops_;
    md::BondedTupleCache cache_;
};

} // namespace cpu
} // namespace ATV
