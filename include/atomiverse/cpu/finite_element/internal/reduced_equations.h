/// @file cpu/finite_element/internal/reduced_equations.h
/// @brief Static equations with prescribed values eliminated.
#pragma once

#include <map>
#include <span>
#include <vector>

#include "atomiverse/cpu/finite_element/static_problem.h"

namespace ATV::cpu::fem::internal
{

/// The bare stiffness and the reduced equations for one solve. Keep the
/// former for strain energy and support forces after adding springs.
class ReducedEquations
{
  public:
    ReducedEquations(const StaticProblem& problem, const Frame& frame);

    /// Add k/2 (offset - sum w_i u_i)^2 on one component of a validated row.
    void add_spring(std::span<const int> nodes, std::span<const double> weights, std::size_t axis, double k,
                    double offset);
    double solve();
    double solve_contact(Frame& frame, const RigidPlane& plane);
    void scatter(Frame& frame) const;

    [[nodiscard]] const linalg::RealVector& values() const { return values_; }
    [[nodiscard]] linalg::RealVector internal_forces() const { return whole_.multiply(values_); }

  private:
    const StaticProblem& problem_;
    std::span<const Unknown> fields_;
    std::vector<int> equation_;
    SparseMatrix whole_;
    linalg::RealVector values_;
    SparseMatrix reduced_{{}};
    std::vector<std::map<int, double>> rows_;
    linalg::RealVector rhs_;
};

} // namespace ATV::cpu::fem::internal
