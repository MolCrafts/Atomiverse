#include "atomiverse/cpu/finite_element/static_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <xtensor/generators/xbuilder.hpp>

namespace ATV::cpu::fem {

namespace {

/// Equation of each unknown, or -1 where it is held.
std::vector<int> number_equations(const Frame& frame,
                                  std::span<const Unknown> unknowns) {
    const std::size_t nodes = frame.block("nodes").rows();
    const std::size_t width = unknowns.size();
    std::vector<int> equation(nodes * width, -1);
    for (std::size_t i = 0; i < width; ++i) {
        const auto held = frame.span(unknowns[i].held);
        bool any = false;
        for (std::size_t n = 0; n < nodes; ++n) {
            any = any || held[n] != 0;
            equation[n * width + i] = held[n] != 0 ? -1 : 0;
        }
        if (!any)
            throw std::invalid_argument(
                std::string("no node holds '") + unknowns[i].value.key
                + "', so the solution is not unique; set '"
                + unknowns[i].held.key + "' to 1 on at least one node");
    }
    // Node by node, so that the bandwidth follows the node numbers.
    int next = 0;
    for (int& row : equation)
        if (row == 0)
            row = next++;
    return equation;
}

double relative_residual(const SparseMatrix& k, const linalg::RealVector& u,
                         const linalg::RealVector& f) {
    const linalg::RealVector ku = k.multiply(u);
    double residual = 0, norm = 0;
    for (std::size_t i = 0; i < f.size(); ++i) {
        residual += (f(i) - ku(i)) * (f(i) - ku(i));
        norm += f(i) * f(i);
    }
    return norm > 0 ? std::sqrt(residual / norm) : std::sqrt(residual);
}

} // namespace

StaticProblem::StaticProblem(double tol) : tol_(tol) {
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("StaticProblem needs a positive tolerance");
}

void StaticProblem::set_element(std::shared_ptr<const Element> element) {
    if (!element)
        throw std::invalid_argument(
            "StaticProblem::set_element requires an element");
    element_ = std::move(element);
}

void StaticProblem::set_weak_form(std::shared_ptr<const WeakForm> weak_form) {
    if (!weak_form)
        throw std::invalid_argument(
            "StaticProblem::set_weak_form requires a weak form");
    weak_form_ = std::move(weak_form);
}

void StaticProblem::set_linear_solver(
    std::shared_ptr<const LinearSolver> linear_solver) {
    if (!linear_solver)
        throw std::invalid_argument(
            "StaticProblem::set_linear_solver requires a linear solver");
    linear_solver_ = std::move(linear_solver);
}

std::span<const Unknown> StaticProblem::unknowns() const {
    if (!weak_form_)
        throw std::logic_error("StaticProblem: call set_weak_form first");
    return weak_form_->unknowns();
}

double StaticProblem::run(Frame& frame) const {
    if (!element_ || !weak_form_ || !linear_solver_)
        throw std::logic_error("StaticProblem: call set_element, set_weak_form "
                               "and set_linear_solver before run");
    const auto unknowns = weak_form_->unknowns();
    const std::vector<int> equation = number_equations(frame, unknowns);
    const auto [k, f] = assemble_(frame, equation);
    const linalg::RealVector u = linear_solver_->solve(k, f);
    const double residual = relative_residual(k, u, f);
    if (!(residual <= tol_))
        throw std::runtime_error(
            "StaticProblem: the solver left a relative residual of "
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

/// The reduced system: held values move to the right-hand side.
StaticProblem::System
StaticProblem::assemble_(const Frame& frame,
                         const std::vector<int>& equation) const {
    const auto unknowns = weak_form_->unknowns();
    const int width = static_cast<int>(unknowns.size());
    const int nodes = frame.block("nodes").rows();
    const std::size_t equations = std::count_if(
        equation.begin(), equation.end(), [](int row) { return row >= 0; });
    std::vector<std::map<int, double>> rows(equations);
    linalg::RealVector f = xt::zeros<double>({equations});
    std::vector<double> value(equation.size());
    for (int i = 0; i < width; ++i) {
        const auto values = frame.span(unknowns[i].value);
        const auto loads = frame.span(unknowns[i].load);
        for (int n = 0; n < nodes; ++n) {
            value[n * width + i] = values[n];
            if (const int row = equation[n * width + i]; row >= 0)
                f(row) = loads[n];
        }
    }

    const auto x = frame.span(kNodePosition[0]);
    const auto y = frame.span(kNodePosition[1]);
    const auto z = frame.span(kNodePosition[2]);
    const auto element_nodes = frame.span(kElementNodes);
    const int element_size = static_cast<int>(element_->nodes().size());
    if (element_nodes.cols() != element_size)
        throw std::invalid_argument("StaticProblem: the mesh has "
                                    + std::to_string(element_nodes.cols())
                                    + " nodes per element, but the element has "
                                    + std::to_string(element_size));
    const int size = element_size * width;
    std::vector<double> matrix(size * size);
    std::vector<Vec3> position(element_size);
    std::vector<bool> used(nodes, false);
    for (int e = 0; e < frame.block("elements").rows(); ++e) {
        const std::string where = "StaticProblem: element " + std::to_string(e);
        for (int a = 0; a < element_size; ++a) {
            const int n = element_nodes(e, a);
            if (n < 0 || n >= nodes)
                throw std::invalid_argument(
                    where + " names node " + std::to_string(n)
                    + ", but the mesh has " + std::to_string(nodes) + " nodes");
            position[a] = {x[n], y[n], z[n]};
            used[n] = true;
        }
        std::fill(matrix.begin(), matrix.end(), 0.0);
        if (!integrate(*element_, position,
                       [&](std::span<const Vec3> gradient, double volume) {
                           weak_form_->add(gradient, volume, matrix);
                       }))
            throw std::invalid_argument(
                where
                + " is flat or inverted; order its nodes so that its volume "
                  "is positive");
        const auto global = [&](int local) {
            return element_nodes(e, local / width) * width + local % width;
        };
        for (int r = 0; r < size; ++r) {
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
            throw std::invalid_argument("StaticProblem: node "
                                        + std::to_string(n)
                                        + " belongs to no element");
    return {SparseMatrix(rows), std::move(f)};
}

} // namespace ATV::cpu::fem
