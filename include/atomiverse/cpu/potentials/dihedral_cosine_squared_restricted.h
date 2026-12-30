#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"

namespace ATV::cpu
{
/// @brief Restricted torsion K(cos φ − cos φ₀)² / sin² φ (Bulacu et al., JCTC 9, 3282–3292, 2013).
///
/// Use noncollinear adjacent bonds and avoid planar torsions. Undefined planes
/// and zero denominators raise a run error. Adjacent bond angle sines are bounded
/// below by 0.001 in the torsion cosine c and its Cartesian projection. When the
/// bound applies, the denominator 1 − c² can be positive even for a planar torsion.
class DihedralCosineSquaredRestricted final : public Dihedral
{
  public:
    /// @brief Supply matching finite tables indexed by raw dihedral type.
    /// @param K Amplitudes [run energy units], with no extra half factor.
    /// @param phi0 Reference angles [rad].
    DihedralCosineSquaredRestricted(std::vector<double> K, std::vector<double> phi0);
    /// @brief Read the amplitude table.
    /// @return Amplitudes [run energy units].
    [[nodiscard]] const std::vector<double>& K() const { return k_; }
    /// @brief Read the reference angles.
    /// @return Angles [rad].
    [[nodiscard]] const std::vector<double>& phi0() const { return phi0_; }
    /// @brief Identify the evaluator.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "cosine_squared_restricted_dihedral"; }
    /// @brief Request tag lookup for the three partners of each owner.
    /// @return True.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    /// @brief Read positions and tags and return forces to owners.
    /// @return The engine halo fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override { return base_fields::kEngine; }
    /// @brief Reserve resolved tuples and per-thread force storage.
    /// @param ctx Setup frame and runtime.
    void build(const BuildContext& ctx) override;
    /// @brief Release the tuple cache.
    /// @param ctx Teardown frame and runtime.
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    std::vector<double> k_, phi0_, cos0_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
