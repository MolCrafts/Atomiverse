/// @file cpu/finite_element/j2_plasticity.h
/// @brief Incremental equilibrium with associative von Mises plastic flow.
#pragma once

#include <memory>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/linear_solver.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem
{

/// @brief Small-strain solid with yield strength Y + H α. Each call solves
/// one load increment. All path-dependent state belongs to the Frame.
class J2Plasticity
{
  public:
    /// @brief Choose the material and Newton stopping rule.
    /// @param youngs_modulus Positive elastic modulus E [Pa].
    /// @param poisson_ratio Poisson ratio in (-1, 0.5).
    /// @param yield_stress Initial yield strength Y [Pa], positive.
    /// @param hardening_modulus Positive slope H of strength against equivalent plastic strain [Pa].
    /// @param tol Strict upper bound on the scaled free force residual, positive.
    /// @param max_iter Positive limit on Newton corrections per increment.
    J2Plasticity(double youngs_modulus, double poisson_ratio, double yield_stress, double hardening_modulus,
                 double tol = 1e-12, int max_iter = 30);

    /// @brief Read the elastic modulus. @return E [Pa].
    [[nodiscard]] double youngs_modulus() const { return youngs_modulus_; }
    /// @brief Read the lateral contraction ratio. @return Dimensionless Poisson ratio.
    [[nodiscard]] double poisson_ratio() const { return poisson_ratio_; }
    /// @brief Read the initial strength. @return Y [Pa].
    [[nodiscard]] double yield_stress() const { return yield_stress_; }
    /// @brief Read the hardening slope. @return H [Pa].
    [[nodiscard]] double hardening_modulus() const { return hardening_modulus_; }
    /// @brief Read the equilibrium tolerance. @return Dimensionless residual threshold.
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Read the iteration limit. @return Maximum number of corrections.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Set the displacement interpolation.
    /// @param element A three-dimensional element with standard strain.
    void set_element(std::shared_ptr<const Element> element);
    /// @brief Set the solver for the reduced tangent equations.
    /// @param linear_solver A solver for symmetric positive-definite systems.
    void set_linear_solver(std::shared_ptr<const LinearSolver> linear_solver);

    /// @brief Equilibrate total loads and prescribed displacements, then
    /// commit free displacements, plastic strain, equivalent strain and stress.
    /// @param frame Elasticity mesh plus block j2, one row per point in element
    /// order. Supply float64 plastic_{xx,yy,zz,xy,yz,xz} (tensor shear) and
    /// equivalent_plastic_strain. Start with zeros. Stress outputs use stress_
    /// with the same suffixes [Pa]. Keep point order fixed across increments.
    /// @return Free force imbalance norm divided by the free load norm,
    /// or by Y times volume to the power 2/3 at zero free load.
    /// @throws std::exception On invalid input, solve failure or exhausted
    /// corrections. The increment remains uncommitted.
    double run(Frame& frame) const;

  private:
    double youngs_modulus_, poisson_ratio_, yield_stress_, hardening_modulus_, tol_;
    int max_iter_;
    std::shared_ptr<const Element> element_;
    std::shared_ptr<const LinearSolver> linear_solver_;
};

} // namespace ATV::cpu::fem
