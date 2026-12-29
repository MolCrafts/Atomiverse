#pragma once

#include <array>
#include <optional>

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace ATV::cpu
{

/// @brief Hard-cut Coulomb interaction between Slater charge distributions.
/// Uses the approximation of González-Melchor et al., J. Chem. Phys. 125, 224107 (2006).
class PairCoulSlaterCut final : public PairPotential
{
  public:
    /// @brief Set the two lengths shared by all atom types.
    /// @param decay_length Positive charge decay length [run length].
    /// @param cutoff Positive exclusive cutoff [run length].
    PairCoulSlaterCut(double decay_length, double cutoff);

    /// @return Charge decay length [run length].
    [[nodiscard]] double decay_length() const { return decay_length_; }
    /// @return Exclusive pair cutoff [run length].
    [[nodiscard]] double cutoff() const { return pair_cutoff(); }

    /// @brief Read the configured shell weights.
    /// @return Dimensionless 1–2, 1–3 and 1–4 factors, in that order.
    [[nodiscard]] std::array<double, 3> special_bonds() const { return weights_; }
    /// @brief Read the explicit Coulomb override.
    /// @return Constant [energy length / charge²], or no value when using run units.
    [[nodiscard]] std::optional<double> coulomb_constant() const { return coulomb_; }

    /// @brief Scale the complete screened interaction within each bonded shell.
    /// @param s12 Dimensionless 1–2 weight in [0,1].
    /// @param s13 Dimensionless 1–3 weight in [0,1].
    /// @param s14 Dimensionless 1–4 weight in [0,1].
    /// @throws std::logic_error if a live run owns the resolved interaction.
    void set_special_bonds(double s12, double s13, double s14);
    /// @brief Override the run's Coulomb constant, including any dielectric divisor.
    /// @param k Positive constant [energy length / charge²].
    /// @throws std::logic_error if a live run owns the resolved interaction.
    void set_coulomb_constant(double k);

    [[nodiscard]] std::string name() const override { return "coul/slater/cut"; }
    [[nodiscard]] bool trial_invariant() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields{GhostField::read_stable(kAtom_charge, "PairCoulSlaterCut")};
        return fields;
    }

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;

    double decay_length_;
    std::array<double, 3> weights_{1, 1, 1};
    std::optional<double> coulomb_;
    std::optional<double> resolved_constant_;
    internal::SpecialPairRows special_;
    md::PairLoop loop_;
};
} // namespace ATV::cpu
