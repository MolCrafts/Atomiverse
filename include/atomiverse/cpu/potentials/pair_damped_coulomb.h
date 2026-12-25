#pragma once

#include "atomiverse/cpu/component/pair_evaluator.h"
#include "atomiverse/cpu/potentials/pair_loop.h"
#include "atomiverse/potentials/internal/damped_coulomb.h"

namespace ATV::cpu {
namespace internal {

template <bool DSF>
class DampedPair final : public PairPotential {
  public:
    /// @brief Standalone damped electrostatics with no reciprocal solver.
    /// @param alpha Nonnegative damping [inverse run length].
    /// @param cutoff Positive truncation radius [run length].
    DampedPair(double alpha, double cutoff)
        : PairPotential(cutoff), law_(alpha, cutoff) {}
    /// @brief LAMMPS pair style.
    /// @return Style identifier.
    std::string name() const override { return DSF ? "coul/dsf" : "coul/wolf"; }
    /// @brief No trial-dependent state.
    /// @return True.
    bool trial_invariant() const override { return true; }
    /// @brief Read neighbor charges at stable freshness.
    /// @return Required ghost fields.
    std::span<const GhostField> declare_ghosts() const override {
        static constexpr std::array fields{GhostField::read_stable(
            kAtom_charge, DSF ? "PairCoulDSF" : "PairCoulWolf")};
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
    DampedPair set_special_bonds(double s12, double s13, double s14) && {
        set_special_bonds(s12, s13, s14);
        return std::move(*this);
    }
    /// @brief Override the run constant, including any dielectric divisor.
    /// @param k Positive constant [energy length / charge²].
    /// @return This evaluator.
    DampedPair& set_coulomb_constant(double k) &;
    void build(const BuildContext& ctx) override { loop_.build(ctx); }
    void destroy(const DestroyContext&) override { loop_.reset(); }

  private:
    void compute(const LaunchContext& ctx) override;
    potentials::internal::DampedCoulomb<DSF> law_;
    double constant_ = 0;
    std::array<double, 3> excluded_{};
    md::PairLoop loop_;
};
} // namespace internal
/// @brief Damped shifted force Coulomb with LAMMPS polynomial screening.
using PairCoulDSF = internal::DampedPair<true>;
/// @brief Wolf Coulomb with independent energy and force shifts.
using PairCoulWolf = internal::DampedPair<false>;
} // namespace ATV::cpu
