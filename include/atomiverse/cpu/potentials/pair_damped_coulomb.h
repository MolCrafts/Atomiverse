#pragma once

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/potentials/internal/damped_coulomb.h"

namespace ATV::cpu
{
namespace internal
{

template <bool DSF>
class DampedPair final : public Potential, public NeighborConsumer
{
  public:
    /// @brief Standalone damped electrostatics with no reciprocal solver.
    /// @param alpha Nonnegative damping [inverse run length].
    /// @param cutoff Positive truncation radius [run length].
    DampedPair(double alpha, double cutoff) : cutoff_(cutoff), law_(alpha, cutoff) {}
    /// @brief Damped shifted force Coulomb pair style.
    /// @return Style identifier.
    [[nodiscard]] std::string name() const override { return DSF ? "coul/dsf" : "coul/wolf"; }
    /// @brief No trial-dependent state.
    /// @return True.
    [[nodiscard]] bool trial_invariant() const override { return true; }
    /// @brief Read neighbor charges at stable freshness.
    /// @return Required ghost fields.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        static constexpr std::array fields{GhostField::read_stable(kAtom_charge, DSF ? "PairCoulDSF" : "PairCoulWolf")};
        return fields;
    }
    /// @brief Subtract the unweighted fraction of bare Coulomb inside the cutoff.
    /// @param s12 1–2 weight in [0,1].
    /// @param s13 1–3 weight in [0,1].
    /// @param s14 1–4 weight in [0,1].
    /// @return This evaluator.
    DampedPair& set_special_bonds(double s12, double s13, double s14) &;
    /// @brief Configure a temporary with the same dimensionless shell weights.
    /// @param s12 1–2 weight.
    /// @param s13 1–3 weight.
    /// @param s14 1–4 weight.
    /// @return Configured evaluator.
    DampedPair set_special_bonds(double s12, double s13, double s14) &&
    {
        set_special_bonds(s12, s13, s14);
        return std::move(*this);
    }
    /// @brief Override the run constant, including any dielectric divisor.
    /// @param k Positive constant [energy length / charge²].
    /// @return This evaluator.
    DampedPair& set_coulomb_constant(double k) &;
    /// @brief Schedule this force at the pair level.
    /// @return Pair term for rRESPA.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::pair; }
    /// @brief Request a neighbor list.
    /// @return This evaluator's neighbor requirements.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief Interaction radius.
    /// @return Cutoff in run length units.
    [[nodiscard]] AccReal pair_cutoff() const { return cutoff_; }
    /// @brief Required neighbor coverage.
    /// @return Cutoff in run length units.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return pair_cutoff(); }
    void launch(const LaunchContext& ctx) override;
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& /*ctx*/) override { loop_.reset(); }

  private:
    AccReal cutoff_;
    potentials::internal::DampedCoulomb<DSF> law_;
    std::array<double, 3> excluded_{};
    md::PairLoop loop_;
};
} // namespace internal
/// @brief Damped shifted force Coulomb with polynomial screening.
using PairCoulDSF = internal::DampedPair<true>;
/// @brief Wolf Coulomb with independent energy and force shifts.
using PairCoulWolf = internal::DampedPair<false>;
} // namespace ATV::cpu
