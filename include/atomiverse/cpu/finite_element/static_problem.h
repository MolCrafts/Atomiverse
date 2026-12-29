/// @file cpu/finite_element/static_problem.h
/// @brief Joins a mesh, an `Element`, a `WeakForm` and a `LinearSolver`:
///        K u = f.
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/linear_solver.h"
#include "atomiverse/cpu/finite_element/rigid_plane.h"
#include "atomiverse/cpu/finite_element/weak_form.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::fem
{

/// @brief A linear static problem on the mesh of a Frame (see mesh.h).
///
/// @code
/// StaticProblem problem;
/// problem.set_element(std::make_shared<QuadraticTetrahedron>());
/// problem.set_weak_form(std::make_shared<Elasticity>(70e9, 0.33));
/// problem.set_linear_solver(std::make_shared<BandCholesky>());
/// problem.run(frame);
/// @endcode
class StaticProblem
{
  public:
    /// @param tol Largest ‖f − K u‖ / ‖f‖ accepted from a solver, positive. A
    ///            direct solver can return numbers for a body that is free to
    ///            rotate; their residual gives them away.
    /// @throws std::invalid_argument if it is not positive.
    explicit StaticProblem(double tol = 1e-6);

    /// @param element The shape functions; not null.
    void set_element(std::shared_ptr<const Element> element);
    /// @param weak_form The unknowns and the integrand; not null.
    void set_weak_form(std::shared_ptr<const WeakForm> weak_form);
    /// @param linear_solver The solver of K u = f; not null.
    void set_linear_solver(std::shared_ptr<const LinearSolver> linear_solver);

    /// @brief Enable frictionless contact on nodes marked by contact_candidate.
    /// @param plane Obstacle for 3D Elasticity or an x-normal plane for AxialBar.
    ///              Pass std::nullopt to disable contact.
    void set_contact(std::optional<RigidPlane> plane) { contact_ = std::move(plane); }

    /// @brief Read the optional obstacle.
    /// @return The current plane, empty by default.
    [[nodiscard]] const std::optional<RigidPlane>& contact() const { return contact_; }

    /// @return The unknowns of the weak form.
    /// @throws std::logic_error without a weak form.
    [[nodiscard]] std::span<const Unknown> unknowns() const;

    /// @brief Solve for every unknown that is not held and write it to the
    ///        Frame. Held unknowns keep the value the Frame gives them.
    /// @param frame The mesh, with the columns of every unknown.
    /// @return ‖f − K u‖ / ‖f‖ of the reduced system, computed here and not by
    ///         the solver. With contact, the maximum scaled equilibrium, force
    ///         balance, penetration, tension and complementarity error instead.
    ///         This also writes kContactResults. Supports must stabilize the open body.
    /// @throws std::logic_error if a part is missing.
    /// @throws std::invalid_argument for an unusable mesh.
    /// @throws std::runtime_error if the residual exceeds the tolerance.
    double run(Frame& frame) const;

  private:
    struct System
    {
        SparseMatrix k;
        linalg::RealVector f;
        std::optional<SparseMatrix> whole;
    };
    [[nodiscard]] System assemble_(const Frame& frame, const std::vector<int>& equation) const;

    double solve_contact_(Frame& frame, const std::vector<int>& equation, const System& system) const;

    std::optional<RigidPlane> contact_;
    double tol_;
    std::shared_ptr<const Element> element_;
    std::shared_ptr<const WeakForm> weak_form_;
    std::shared_ptr<const LinearSolver> linear_solver_;
};

} // namespace ATV::cpu::fem
