#pragma once

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/dihedral.h"

#include <array>
#include <vector>

namespace ATV::cpu
{
/// @brief One product C (u − cos K(φ − a)) (v − cos L(α − b)) (w − cos M(β − c)).
struct SphericalTerm
{
    double C;       ///< Amplitude [run energy units].
    double K, a, u; ///< Signed torsion multiplier, shift [rad] and offset.
    double L, b, v; ///< First bend multiplier, shift [rad] and offset.
    double M, c, w; ///< Second bend multiplier, shift [rad] and offset.
};

/// @brief Coupled torsion and two adjacent bends on each ordered dihedral.
/// The torsion spans [0, 2π), the interior bends [0, π]. Both planes must be defined.
class DihedralSpherical final : public Dihedral
{
  public:
    /// @brief Prepare the angular factors for each dihedral type.
    /// @param terms Finite product terms indexed by zero-based type. Only unused rows may be empty.
    explicit DihedralSpherical(std::vector<std::vector<SphericalTerm>> terms);
    /// @brief Read the original coefficients.
    /// @return Product terms by type, with shifts in radians.
    [[nodiscard]] const std::vector<std::vector<SphericalTerm>>& terms() const { return terms_; }
    /// @brief Identify the evaluator.
    /// @return Component name.
    [[nodiscard]] std::string name() const override { return "spherical_dihedral"; }
    /// @brief Resolve the three partners of the local owner by tag.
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
    struct Factor
    {
        double multiplier{}, shift{}, offset{};
        double cosine = 0, sine = 0;
        int harmonic = -1;
    };
    struct Product
    {
        double amplitude{};
        std::array<Factor, 3> factors;
    };
    void compute(const LaunchContext& ctx) override;
    std::vector<std::vector<SphericalTerm>> terms_;
    std::vector<Product> products_;
    std::vector<std::size_t> offsets_{0};
    md::BondedTupleCache cache_;
};
} // namespace ATV::cpu
