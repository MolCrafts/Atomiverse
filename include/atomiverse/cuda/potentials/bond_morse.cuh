#pragma once
#include "atomiverse/core/internal/bond_morse.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::python {
struct BondMorseBinding;
}

namespace ATV::cuda {

/// @brief Unshifted Morse bonds, U = D0 (1 - exp(-alpha (r - r0)))².
/// Each zero-based Frame bond type selects one row. Coincident endpoints
/// retain U(0) and exert zero force.
class BondMorse final : public Potential {
  public:
    /// @brief Supply equally sized, nonempty tables of finite positive values.
    /// @param D0 Dissociation energies [run energy].
    /// @param alpha Inverse widths [1/run length].
    /// @param r0 Equilibrium lengths [run length].
    BondMorse(std::vector<double> D0, std::vector<double> alpha,
              std::vector<double> r0);

    /// @brief Component identifier.
    /// @return The Morse style name.
    std::string name() const override { return "morse_bond"; }

    /// @brief Classify this style for profiling.
    /// @return The bonded category.
    ProfileCategory profile_category() const override {
        return ProfileCategory::bond;
    }
    /// @brief Select the rRESPA level.
    /// @return The bond term.
    std::optional<ATV::md::RespaTerm> respa_term() const override {
        return ATV::md::RespaTerm::bond;
    }
    /// @brief Evaluate Morse bonds.
    /// @param ctx Current step and requested tallies.
    void launch(const LaunchContext& ctx) override;
    /// @brief The launch uses only preallocated storage.
    /// @return True.
    bool graph_capturable() const override { return true; }
    /// @brief Upload the coefficient table.
    /// @param ctx Setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Release device storage.
    /// @param ctx Teardown context.
    void destroy(const DestroyContext& ctx) override;

  private:
    friend struct ATV::python::BondMorseBinding;
    using Row = ATV::internal::BondMorseCoeff;
    explicit BondMorse(const std::vector<Row>& rows) : coeffs_(rows) {}
    std::vector<Row> coeffs_;
    Row* rows_ = nullptr;
};
} // namespace ATV::cuda
