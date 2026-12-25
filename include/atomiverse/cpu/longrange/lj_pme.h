#pragma once
#include "atomiverse/core/lj_pme.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <memory>

namespace ATV::cpu {
/// @brief Periodic 12-6 LJ with PPPM dispersion on one orthorhombic cell.
/// Fixed particle types and topology. The cell may change between force calls.
class PairLJPME final : public Potential, public NeighborConsumer {
  public:
    /// @brief Resolve typed LJ interactions and select the contribution to publish.
    /// @param rows Diagonal and optional explicit cross rows in run units.
    /// @param cutoff Common unshifted real cutoff [length], below half each edge.
    /// @param alpha Dispersion splitting parameter [inverse length].
    /// @param mesh Fixed FFT dimensions [points].
    /// @param order Centered assignment order [3..7].
    /// @param mix Sigma mixing rule. Epsilon mixes geometrically.
    /// @param part Full interaction or either additive part.
    /// @param special LJ weights for 1–2, 1–3 and 1–4 pairs [dimensionless].
    PairLJPME(std::vector<LJTypeCoeff> rows, double cutoff, double alpha,
              std::array<int, 3> mesh, int order = 5,
              longrange::LJMix mix = longrange::LJMix::geometric,
              longrange::LJPart part = longrange::LJPart::full,
              std::array<double, 3> special = {1, 1, 1});
    PairLJPME(PairLJPME&&) noexcept;
    ~PairLJPME() override;
    std::string name() const override { return "lj/pme"; }
    const NeighborConsumer* as_neighbor_consumer() const override {
        return this;
    }
    AccReal neighbor_cutoff() const override { return table_.cutoff(); }
    std::span<const GhostField> declare_ghosts() const override {
        static constexpr std::array fields = {
            GhostField::read_stable(kAtom_type, "PairLJPME")};
        return fields;
    }
    void build(const BuildContext&) override;
    void launch(const LaunchContext&) override;
    void destroy(const DestroyContext&) override;

  private:
    struct State;
    LJTypeTable table_;
    double alpha_;
    std::array<int, 3> mesh_;
    int order_;
    longrange::LJMix mix_;
    longrange::LJPart part_;
    std::array<double, 3> special_;
    bool cross_ = false;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cpu
