/// @file cuda/potentials/pair_coul_cut.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>
#include <string>

namespace ATV::cuda {

/// @brief Truncated Coulomb on the neighbor list's cluster tiles.
class PairCoulCut : public Pair {
  public:
    /// @brief Construct with parameters in the run's units.
    /// @param cutoff  Interaction cutoff on raw r [Å].
    explicit PairCoulCut(double cutoff);
    /// @brief Override the run's Coulomb constant.
    /// @param k Positive constant [energy length / charge²].
    /// @return This evaluator.
    PairCoulCut& set_coulomb_constant(double k) &;
    PairCoulCut set_coulomb_constant(double k) &&;
    /// @brief Scale nearest bond shells before build. Defaults to unity.
    /// @param s12 Dimensionless weight at one bond.
    /// @param s13 Dimensionless weight at two bonds.
    /// @param s14 Dimensionless weight at three bonds.
    /// @return This evaluator.
    PairCoulCut& set_special_bonds(double s12, double s13, double s14) &;
    PairCoulCut set_special_bonds(double s12, double s13, double s14) &&;
    ~PairCoulCut() override;
    PairCoulCut(PairCoulCut&&) noexcept;
    PairCoulCut& operator=(PairCoulCut&&) noexcept;

    std::string name() const override { return "coul/cut"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext&) override;

    void invalidate_inputs(InputChange changes,
                           const BuildContext& ctx) override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    friend class Backend;
    bool excludes_14() const;
    double constant_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ATV::cuda
