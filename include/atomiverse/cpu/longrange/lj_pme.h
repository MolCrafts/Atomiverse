#pragma once
#include "atomiverse/core/lj_pme.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include <array>
#include <memory>

namespace ATV::cpu
{
/// @brief Periodic 12-6 LJ with PPPM dispersion on one orthorhombic or triclinic cell.
/// Fixed particle types and topology. The cell may change between force calls.
class PairLJPME final : public PairPotential
{
  public:
    /// @brief Resolve typed LJ interactions and select the contribution to publish.
    /// @param rows Diagonal and optional explicit cross rows in run units.
    /// @param cutoff Common unshifted real cutoff [length], below half every face height.
    /// @param alpha Dispersion splitting parameter [inverse length].
    /// @param mesh Fixed FFT dimensions [points].
    /// @param order Centered assignment order [3..7].
    /// @param mix Sigma mixing rule. Epsilon mixes geometrically.
    /// @param part Full interaction or either additive part.
    /// @param special LJ weights for 1–2, 1–3 and 1–4 pairs [dimensionless].
    PairLJPME(const std::vector<LJTypeCoeff>& rows, double cutoff, double alpha, std::array<int, 3> mesh, int order = 5,
              longrange::LJMix mix = longrange::LJMix::geometric, longrange::LJPart part = longrange::LJPart::full,
              std::array<double, 3> special = {1, 1, 1});
    PairLJPME(PairLJPME&&) noexcept;
    PairLJPME& operator=(PairLJPME&&) = delete;
    PairLJPME(const PairLJPME&) = delete;
    PairLJPME& operator=(const PairLJPME&) = delete;
    ~PairLJPME() override;
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override
    {
        return longrange::internal::lj_respa_term(part_);
    }
    [[nodiscard]] std::string name() const override { return "lj/pme"; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields = {GhostField::read_stable(kAtom_type, "PairLJPME")};
        return fields;
    }
    void build(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    void compute(const LaunchContext& /*ctx*/) override;
    struct State;
    LJTypeTable table_;
    bool cross_;
    double alpha_;
    std::array<int, 3> mesh_;
    int order_;
    longrange::LJMix mix_;
    longrange::LJPart part_;
    std::array<double, 3> special_;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cpu
