#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"

namespace ATV::cpu
{
/// @brief Exponential shifted-cosine torsion with h = (1 + cos(φ − φ₀))/2.
/// Energy is −umin expm1(a h)/expm1(a), continuously extended to −umin h at a = 0.
/// Each adjacent bond pair must define a plane. Cis and trans are allowed.
class DihedralCosineShiftExp final : public Dihedral
{
  public:
    /// @brief Supply matching nonempty finite tables indexed by zero-based dihedral type.
    /// @param umin Negative of the energy at the reference phase [run energy units].
    /// @param phi0 Reference phases [rad].
    /// @param a Shape parameters [dimensionless].
    DihedralCosineShiftExp(std::vector<double> umin, std::vector<double> phi0, std::vector<double> a);
    /// @brief Read the depth table.
    /// @return Depths [run energy units].
    [[nodiscard]] const std::vector<double>& umin() const { return umin_; }
    /// @brief Read the reference phases.
    /// @return Phases [rad].
    [[nodiscard]] const std::vector<double>& phi0() const { return phi0_; }
    /// @brief Read the shape table.
    /// @return Dimensionless shapes.
    [[nodiscard]] const std::vector<double>& a() const { return a_; }
    /// @brief Identify the evaluator.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "cosine_shift_exp_dihedral"; }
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
    struct Coeff
    {
        double cosine, sine, shape, depth, inv_denominator;
    };
    std::vector<double> umin_, phi0_, a_;
    std::vector<Coeff> coeffs_;
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
