#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/potentials/bonded_cache.h"
#include "atomiverse/cpu/potentials/improper.h"
#include <string_view>

namespace ATV::cpu
{

/// @brief Out-of-plane potential for ordered I,J,K,L tuples stored on J.
/// Measures IL relative to plane IJK without permutation averaging.
/// Length, plane-normal magnitude and absolute signed cosine have 0.001 floors.
class ImproperUmbrella final : public Improper
{
  public:
    /// @brief Construct from coefficients indexed by improper type.
    /// @param K     Force constants per improper type [run energy units].
    /// @param w0  Equilibrium improper angles per type [radians].
    ImproperUmbrella(std::vector<double> K, std::vector<double> w0);

    /// @brief Read the original force constants.
    /// @return K by type in run energy units.
    [[nodiscard]] const std::vector<double>& K() const { return K_; }
    /// @brief Read the equilibrium angles.
    /// @return w0 by type in radians.
    [[nodiscard]] const std::vector<double>& w0() const { return w0_; }

    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr GhostField fields[]{GhostField::read_each_step(kAtom_x, "ImproperUmbrella"),
                                             GhostField::read_each_step(kAtom_y, "ImproperUmbrella"),
                                             GhostField::read_each_step(kAtom_z, "ImproperUmbrella"),
                                             GhostField::reduce_to_owner(kAtom_fx, "ImproperUmbrella"),
                                             GhostField::reduce_to_owner(kAtom_fy, "ImproperUmbrella"),
                                             GhostField::reduce_to_owner(kAtom_fz, "ImproperUmbrella")};
        return fields;
    }

    [[nodiscard]] std::string name() const override { return "umbrella_improper"; }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    std::string_view resolve(const LaunchContext& ctx);
    void compute(const LaunchContext& ctx) override;

    struct Coeff
    {
        double scale, cosine;
        bool planar;
    };
    std::vector<Coeff> coeff_;

    std::vector<double> K_, w0_;
    md::BondedTupleCache cache_;
};

} // namespace ATV::cpu
