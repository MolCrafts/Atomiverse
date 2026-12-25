#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>

namespace ATV::cuda {
namespace internal {
template <bool DSF>
class DampedPair final : public Pair {
  public:
    /// @brief Standalone damped electrostatics on cluster tiles.
    /// @param alpha Nonnegative damping [inverse run length].
    /// @param cutoff Positive truncation radius [run length].
    DampedPair(double alpha, double cutoff);
    ~DampedPair() override;
    DampedPair(DampedPair&&) noexcept;
    DampedPair& operator=(DampedPair&&) noexcept;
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
    std::string name() const override { return DSF ? "coul/dsf" : "coul/wolf"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void invalidate_inputs(InputChange changes,
                           const BuildContext& ctx) override;
    void destroy(const DestroyContext&) override;

  private:
    void compute(const LaunchContext& ctx) override;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace internal
/// @brief Damped shifted force Coulomb with LAMMPS polynomial screening.
using PairCoulDSF = internal::DampedPair<true>;
/// @brief Wolf Coulomb with independent energy and force shifts.
using PairCoulWolf = internal::DampedPair<false>;
} // namespace ATV::cuda
