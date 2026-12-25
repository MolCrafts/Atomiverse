/// @file static_problem.h
/// @brief Joins a mesh, an `Element`, a `WeakForm` and a `LinearSolver`: K u = f.
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "element.h"
#include "linear_solver.h"
#include "weak_form.h"

namespace fem_example {

/// @brief A linear static problem on the mesh of a Frame.
class StaticProblem {
  public:
    /// @param tol Largest ‖f − K u‖ / ‖f‖ accepted from a solver. A
    ///                     direct solver can return numbers for a body that
    ///                     is free to rotate; their residual gives them away.
    explicit StaticProblem(double tol = 1e-6) : tol_(tol) {}

    void set_element(std::shared_ptr<const Element> element) {
        if (!element)
            throw std::invalid_argument("StaticProblem needs an element");
        element_ = std::move(element);
    }
    void set_weak_form(std::shared_ptr<const WeakForm> weak_form) {
        if (!weak_form)
            throw std::invalid_argument("StaticProblem needs a weak form");
        weak_form_ = std::move(weak_form);
    }
    void set_linear_solver(std::shared_ptr<const LinearSolver> linear_solver) {
        if (!linear_solver)
            throw std::invalid_argument("StaticProblem needs a linear solver");
        linear_solver_ = std::move(linear_solver);
    }

    /// @brief Solve for every unknown that is not held and write it to the
    ///        Frame. Held unknowns keep the value the Frame gives them.
    /// @return ‖f − K u‖ / ‖f‖ of the reduced system, computed here and not
    ///         by the solver.
    double run(ATV::cpu::Frame& frame) const {
        if (!element_ || !weak_form_ || !linear_solver_)
            throw std::logic_error(
                "StaticProblem: call set_element, "
                "set_weak_form and set_linear_solver before run");
        const auto unknowns = weak_form_->unknowns();
        const std::vector<int> equation = number_equations(frame, unknowns);
        const auto [k, f] = assemble(frame, unknowns, equation);
        const Vector u = linear_solver_->solve(k, f);
        const double residual = relative_residual(k, u, f);
        if (!(residual <= tol_))
            throw std::runtime_error("the solver left a relative residual of "
                                     + std::to_string(residual)
                                     + "; check that enough unknowns are held");
        for (std::size_t i = 0; i < unknowns.size(); ++i) {
            const auto value = frame.span(unknowns[i].value);
            for (int n = 0; n < frame.block("nodes").rows(); ++n)
                if (const int row = equation[n * unknowns.size() + i]; row >= 0)
                    value[n] = u(row);
        }
        return residual;
    }

  private:
    struct System {
        SparseMatrix k;
        Vector f;
    };

    /// Equation of each unknown, or -1 where it is held.
    static std::vector<int>
    number_equations(const ATV::cpu::Frame& frame,
                     std::span<const Unknown> unknowns) {
        const int nodes = frame.block("nodes").rows();
        std::vector<int> equation(nodes * unknowns.size(), -1);
        std::vector<int> held(unknowns.size(), 0);
        int next = 0;
        for (int n = 0; n < nodes; ++n)
            for (std::size_t i = 0; i < unknowns.size(); ++i)
                if (frame.span(unknowns[i].held)[n] != 0)
                    ++held[i];
                else
                    equation[n * unknowns.size() + i] = next++;
        for (std::size_t i = 0; i < unknowns.size(); ++i)
            if (held[i] == 0)
                throw std::invalid_argument(
                    std::string("no node holds '") + unknowns[i].value.key
                    + "', so the solution is not unique; set '"
                    + unknowns[i].held.key + "' to 1 on at least one node");
        return equation;
    }

    /// Reduced system: known values move to the right-hand side.
    System assemble(const ATV::cpu::Frame& frame,
                    std::span<const Unknown> unknowns,
                    const std::vector<int>& equation) const {
        const int width = static_cast<int>(unknowns.size());
        const int nodes = frame.block("nodes").rows();
        std::size_t equations = 0;
        for (const int row : equation)
            equations += row >= 0;
        std::vector<std::map<int, double>> rows(equations);
        Vector f = xt::zeros<double>({equations});
        std::vector<Real> value(equation.size());
        for (int i = 0; i < width; ++i)
            for (int n = 0; n < nodes; ++n) {
                value[n * width + i] = frame.span(unknowns[i].value)[n];
                if (const int row = equation[n * width + i]; row >= 0)
                    f(row) = frame.span(unknowns[i].load)[n];
            }

        const auto element_nodes = frame.span(kElementNodes);
        const int element_size = static_cast<int>(element_->nodes().size());
        if (element_nodes.cols() != element_size)
            throw std::invalid_argument(
                "the mesh has " + std::to_string(element_nodes.cols())
                + " nodes per element, but the element has "
                + std::to_string(element_size));
        const int size = element_size * width;
        std::vector<double> matrix(size * size);
        std::vector<bool> used(nodes, false);
        for (int e = 0; e < frame.block("elements").rows(); ++e) {
            std::fill(matrix.begin(), matrix.end(), 0.0);
            integrate(frame, *element_, e,
                      [&](std::span<const Vec> gradient, double volume) {
                          weak_form_->add(gradient, volume, matrix);
                      });
            const auto global = [&](int local) {
                return element_nodes(e, local / width) * width + local % width;
            };
            for (int r = 0; r < size; ++r) {
                used[element_nodes(e, r / width)] = true;
                const int row = equation[global(r)];
                if (row < 0)
                    continue;
                for (int c = 0; c < size; ++c) {
                    const double entry = matrix[r * size + c];
                    if (const int column = equation[global(c)]; column >= 0)
                        rows[row][column] += entry;
                    else
                        f(row) -= entry * value[global(c)];
                }
            }
        }
        for (int n = 0; n < nodes; ++n)
            if (!used[n])
                throw std::invalid_argument("node " + std::to_string(n)
                                            + " belongs to no element");
        return {SparseMatrix(rows), f};
    }

    static double relative_residual(const SparseMatrix& k, const Vector& u,
                                    const Vector& f) {
        const Vector ku = k * u;
        double residual = 0, norm = 0;
        for (std::size_t i = 0; i < f.size(); ++i) {
            residual += (f(i) - ku(i)) * (f(i) - ku(i));
            norm += f(i) * f(i);
        }
        return norm > 0 ? std::sqrt(residual / norm) : std::sqrt(residual);
    }

    double tol_;
    std::shared_ptr<const Element> element_;
    std::shared_ptr<const WeakForm> weak_form_;
    std::shared_ptr<const LinearSolver> linear_solver_;
};

} // namespace fem_example
