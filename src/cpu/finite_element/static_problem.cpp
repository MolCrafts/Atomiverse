#include "atomiverse/cpu/finite_element/static_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "atomiverse/cpu/finite_element/internal/number_equations.h"
#include "atomiverse/cpu/finite_element/internal/reduced_equations.h"

namespace ATV::cpu::fem
{

std::vector<int> internal::number_equations(const Frame& frame, std::span<const Unknown> unknowns)
{
    const std::size_t nodes = frame.block("nodes").rows();
    const std::size_t width = unknowns.size();
    if (nodes && width > std::numeric_limits<int>::max() / nodes)
        throw std::invalid_argument("finite elements: too many nodal components for equation indices");
    std::vector<int> equation(nodes * width, -1);
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto held = frame.span(unknowns[i].held);
        if (held.cols() != 1)
            throw std::invalid_argument("finite elements: supply one hold flag per node and component");
        bool any = false;
        for (std::size_t n = 0; n < nodes; ++n)
        {
            any = any || held[n] != 0;
            equation[n * width + i] = held[n] != 0 ? -1 : 0;
        }
        if (!any)
        {
            throw std::invalid_argument(std::string("no node holds '") + unknowns[i].value.key +
                                        "', so the solution is not unique; set '" + unknowns[i].held.key +
                                        "' to 1 on at least one node");
        }
    }
    // Node by node, so that the bandwidth follows the node numbers.
    int next = 0;
    for (int& row : equation)
    {
        if (row == 0)
            row = next++;
    }
    return equation;
}

namespace
{

double relative_residual(const SparseMatrix& k, const linalg::RealVector& u, const linalg::RealVector& f)
{
    const linalg::RealVector ku = k.multiply(u);
    double residual = 0;
    double norm = 0;
    for (std::size_t i = 0; i < f.size(); ++i)
    {
        residual += (f(i) - ku(i)) * (f(i) - ku(i));
        norm += f(i) * f(i);
    }
    return norm > 0 ? std::sqrt(residual / norm) : std::sqrt(residual);
}

} // namespace

StaticProblem::StaticProblem(double tol) : tol_(tol)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("StaticProblem needs a positive tolerance");
}

void StaticProblem::set_element(std::shared_ptr<const Element> element)
{
    if (!element)
        throw std::invalid_argument("StaticProblem::set_element requires an element");
    element_ = std::move(element);
}

void StaticProblem::set_weak_form(std::shared_ptr<const WeakForm> weak_form)
{
    if (!weak_form)
        throw std::invalid_argument("StaticProblem::set_weak_form requires a weak form");
    weak_form_ = std::move(weak_form);
}

void StaticProblem::set_linear_solver(std::shared_ptr<const LinearSolver> linear_solver)
{
    if (!linear_solver)
        throw std::invalid_argument("StaticProblem::set_linear_solver requires a linear solver");
    linear_solver_ = std::move(linear_solver);
}

std::span<const Unknown> StaticProblem::unknowns() const
{
    if (!weak_form_)
        throw std::logic_error("StaticProblem: call set_weak_form first");
    return weak_form_->unknowns();
}

double StaticProblem::run(Frame& frame) const
{
    internal::ReducedEquations system(*this, frame);
    const double residual = system.solve();
    system.scatter(frame);
    return residual;
}

std::span<const Unknown> StaticProblem::require_parts_() const
{
    if (!element_ || !weak_form_ || !linear_solver_)
    {
        throw std::logic_error("StaticProblem: call set_element, set_weak_form "
                               "and set_linear_solver before run");
    }
    return weak_form_->unknowns();
}

namespace internal
{

ReducedEquations::ReducedEquations(const StaticProblem& problem, const Frame& frame)
    : problem_(problem), fields_(problem.require_parts_()), equation_(number_equations(frame, fields_)),
      whole_(stiffness(frame, *problem.element_, *problem.weak_form_)), values_(xt::zeros<double>({equation_.size()})),
      rows_(std::count_if(equation_.begin(), equation_.end(), [](int row) { return row >= 0; })),
      rhs_(xt::zeros<double>({rows_.size()}))
{
    const auto width = fields_.size();
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto values = frame.span(fields_[i].value);
        const auto loads = frame.span(fields_[i].load);
        for (std::size_t n = 0; n < equation_.size() / width; ++n)
        {
            const auto index = n * width + i;
            if (const int row = equation_[index]; row >= 0)
            {
                rhs_(row) = loads[n];
            }
            else
            {
                values_(index) = values[n];
            }
        }
    }
    for (int r = 0; r < whole_.size(); ++r)
    {
        const int row = equation_[r];
        if (row < 0)
            continue;
        whole_.for_row(r, [&](int c, double entry) {
            if (const int column = equation_[c]; column >= 0)
            {
                rows_[row][column] = entry;
            }
            else
            {
                rhs_(row) -= entry * values_(c);
            }
        });
    }
}

void ReducedEquations::add_spring(std::span<const int> nodes, std::span<const double> weights, std::size_t axis,
                                  double k, double offset)
{
    const auto index = [&](std::size_t a) { return nodes[a] * fields_.size() + axis; };
    for (std::size_t a = 0; a < nodes.size(); ++a)
    {
        if (weights[a] != 0 && equation_[index(a)] < 0)
            offset -= weights[a] * values_(index(a));
    }
    // The full outer product couples even distinct free nodes of one row.
    for (std::size_t a = 0; a < nodes.size(); ++a)
    {
        const int row = equation_[index(a)];
        if (row < 0 || weights[a] == 0)
            continue;
        const double kw = k * weights[a];
        rhs_(row) += kw * offset;
        for (std::size_t b = 0; b < nodes.size(); ++b)
        {
            if (const int col = equation_[index(b)]; col >= 0 && weights[b] != 0)
                rows_[row][col] += kw * weights[b];
        }
    }
}

double ReducedEquations::solve()
{
    if (rows_.empty())
        return 0;
    const SparseMatrix k(rows_);
    rows_.clear();
    const auto u = problem_.linear_solver_->solve(k, rhs_);
    const double residual = relative_residual(k, u, rhs_);
    if (!(residual <= problem_.tol_))
    {
        throw std::runtime_error("StaticProblem: the solver left a relative residual of " + std::to_string(residual) +
                                 "; check that enough unknowns are held");
    }
    for (std::size_t i = 0; i < equation_.size(); ++i)
    {
        if (const int row = equation_[i]; row >= 0)
            values_(i) = u(row);
    }
    return residual;
}

void ReducedEquations::scatter(Frame& frame) const
{
    for (std::size_t i = 0; i < fields_.size(); ++i)
    {
        const auto value = frame.span(fields_[i].value);
        for (std::size_t n = 0; n < equation_.size() / fields_.size(); ++n)
        {
            const auto index = n * fields_.size() + i;
            if (equation_[index] >= 0)
                value[n] = values_(index);
        }
    }
}

} // namespace internal
} // namespace ATV::cpu::fem
