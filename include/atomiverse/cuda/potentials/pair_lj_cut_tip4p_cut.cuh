/// @file cuda/potentials/pair_lj_cut_tip4p_cut.cuh
#pragma once

#include "atomiverse/cuda/potentials/pair.cuh"
#include <memory>

namespace ATV::cuda {
/// @brief Single-GPU shifted O–O LJ and implicit TIP4P cutoff electrostatics.
/// Oxygen tag t requires hydrogens with tags t+1 and t+2.
class PairLJCutTip4pCut : public Pair {
  public:
    /// @brief Specify the equilibrium geometry and pair parameters in run units.
    /// @param type_O Oxygen type.
    /// @param type_H Hydrogen type.
    /// @param qdist Equilibrium O–M distance [length].
    /// @param r_oh Equilibrium O–H distance [length].
    /// @param theta_hoh Equilibrium H–O–H angle [rad].
    /// @param epsilon_OO Well depth [energy].
    /// @param sigma_OO Collision diameter [length].
    /// @param cut_lj LJ cutoff [length].
    /// @param cut_coul Coulomb cutoff [length], defaults to cut_lj if nonpositive.
    PairLJCutTip4pCut(int type_O, int type_H, double qdist, double r_oh,
                      double theta_hoh, double epsilon_OO, double sigma_OO,
                      double cut_lj, double cut_coul = -1);
    ~PairLJCutTip4pCut() override;
    PairLJCutTip4pCut(PairLJCutTip4pCut&&) noexcept;
    PairLJCutTip4pCut& operator=(PairLJCutTip4pCut&&) noexcept;

    /// @brief Scale both terms by bond shell.
    /// @param s12 One-bond weight [dimensionless].
    /// @param s13 Two-bond weight [dimensionless].
    /// @param s14 Three-bond weight [dimensionless].
    /// @return This evaluator.
    PairLJCutTip4pCut& set_special_bonds(double s12, double s13, double s14) &;
    PairLJCutTip4pCut set_special_bonds(double s12, double s13, double s14) &&;
    /// @brief M-site scale.
    /// @return Fraction of the O to H-midpoint displacement.
    double alpha() const { return alpha_; }
    /// @brief Equilibrium charge displacement.
    /// @return O–M distance [length].
    double qdist() const { return qdist_; }

    std::string name() const override { return "lj/cut/tip4p/cut"; }
    bool graph_capturable() const override { return true; }
    void build(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    void invalidate_inputs(InputChange, const BuildContext&) override;

  protected:
    void compute(const LaunchContext&) override;

  private:
    int oxygen_, hydrogen_;
    double qdist_, alpha_, epsilon_, sigma_, lj_, coul_;
    double s12_ = 1, s13_ = 1, s14_ = 1;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda
