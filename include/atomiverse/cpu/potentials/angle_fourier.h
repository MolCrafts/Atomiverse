/// @brief Fourier bending on two minimum-image legs.
/// Port of LAMMPS src/EXTRA-MOLECULE/angle_fourier.cpp and src/angle.cpp
/// (c7ae612a9497437412cb787b78769570f48653dd). Copyright (2003) Sandia Corporation. GNU GPL.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV {
namespace cpu {

/// @brief Per-type K(C0 + C1 cos θ + C2 cos 2θ) on Frame angles.
/// Both legs from the central atom must have nonzero length.
class AngleFourier : public Potential {
  public:
    /// @brief Specify equally sized tables indexed by zero-based angle type.
    /// @param K Energy scale [run energy units].
    /// @param C0 Constant term [dimensionless].
    /// @param C1 First harmonic [dimensionless].
    /// @param C2 Second harmonic [dimensionless].
    /// @throws std::invalid_argument for empty, unequal or nonfinite tables.
    AngleFourier(const std::vector<double>& K, const std::vector<double>& C0,
                 const std::vector<double>& C1, const std::vector<double>& C2);
    /// @brief Inspect the validated coefficients in zero-based angle type order.
    /// @return Borrowed rows with scale in run energy units and dimensionless c0, c1, c2.
    const auto& rows() const noexcept { return coeffs_; }

    /// @brief Identify the component.
    /// @return Style name.
    std::string name() const override { return "fourier_angle"; }

    /// @brief Reserve tuples and force buffers.
    /// @param ctx Build context.
    void build(const BuildContext& ctx) override;
    /// @brief Release the tuple cache.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief Report angle work as bonded interactions.
    /// @return The bonded profiling category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief Select the angle level for rRESPA.
    /// @return The angle force term.
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::angle;
    }
    /// @brief The angle depends only on geometry.
    /// @return True for every trial.
    bool trial_invariant() const override { return true; }

    /// @brief Accumulate angle energy and requested forces and virial.
    /// @param ctx Launch context.
    /// @throws std::runtime_error on an angle type outside `[0, K.size())`
    /// or a zero-length minimum-image leg.
    void launch(const LaunchContext& ctx) final;

  private:
    struct Coefficients {
        double scale, c0, c1, c2;
    };
    std::vector<Coefficients> coeffs_;
    md::DropTally drops_;
    /// @brief Resolved-tuple cache; rebuilt on migration / halo full rebuild.
    md::BondedTupleCache cache_;
};

} // namespace cpu
} // namespace ATV
