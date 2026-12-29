#include "atomiverse/cpu/finite_element/static_problem.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/assembly.h"

namespace ATV::cpu::fem
{

namespace
{

/// Equation of each unknown, or -1 where it is held.
std::vector<int> number_equations(const Frame& frame, std::span<const Unknown> unknowns)
{
    const std::size_t nodes = frame.block("nodes").rows();
    const std::size_t width = unknowns.size();
    std::vector<int> equation(nodes * width, -1);
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto held = frame.span(unknowns[i].held);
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
    if (!element_ || !weak_form_ || !linear_solver_)
    {
        throw std::logic_error("StaticProblem: call set_element, set_weak_form "
                               "and set_linear_solver before run");
    }
    const auto unknowns = weak_form_->unknowns();
    const std::vector<int> equation = number_equations(frame, unknowns);
    const auto system = assemble_(frame, equation);
    if (contact_)
        return solve_contact_(frame, equation, system);
    const auto& k = system.k;
    const auto& f = system.f;
    const linalg::RealVector u = linear_solver_->solve(k, f);
    const double residual = relative_residual(k, u, f);
    if (!(residual <= tol_))
    {
        throw std::runtime_error("StaticProblem: the solver left a relative residual of " + std::to_string(residual) +
                                 "; check that enough unknowns are held");
    }
    for (std::size_t i = 0; i < unknowns.size(); ++i)
    {
        const auto value = frame.span(unknowns[i].value);
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
        {
            if (const int row = equation[n * unknowns.size() + i]; row >= 0)
                value[n] = u(row);
        }
    }
    return residual;
}

/// The reduced system: held values move to the right-hand side.
StaticProblem::System StaticProblem::assemble_(const Frame& frame, const std::vector<int>& equation) const
{
    const auto unknowns = weak_form_->unknowns();
    const std::size_t width = unknowns.size();
    std::vector<double> value(equation.size());
    std::vector<double> load(equation.size());
    for (std::size_t i = 0; i < width; ++i)
    {
        const auto values = frame.span(unknowns[i].value);
        const auto loads = frame.span(unknowns[i].load);
        for (std::size_t n = 0; n < equation.size() / width; ++n)
        {
            value[n * width + i] = values[n];
            load[n * width + i] = loads[n];
        }
    }
    SparseMatrix whole = stiffness(frame, *element_, *weak_form_);
    const std::size_t equations = std::count_if(equation.begin(), equation.end(), [](int row) { return row >= 0; });
    // Free equations retain node order, so filtering a compressed row preserves
    // sorted, unique columns. Count only retained entries before allocating.
    std::size_t entries = 0;
    for (int r = 0; r < whole.size(); ++r)
    {
        if (equation[r] < 0)
            continue;
        whole.for_row(r, [&](int c, double) {
            if (equation[c] >= 0)
                ++entries;
        });
    }
    SparseMatrix reduced({});
    reduced.start_.reserve(equations + 1);
    reduced.column_.reserve(entries);
    reduced.value_.reserve(entries);
    linalg::RealVector f = xt::zeros<double>({equations});
    for (int r = 0; r < whole.size(); ++r)
    {
        const int row = equation[r];
        if (row < 0)
            continue;
        f(row) = load[r];
        whole.for_row(r, [&](int c, double entry) {
            if (const int column = equation[c]; column >= 0)
            {
                reduced.column_.push_back(column);
                reduced.value_.push_back(entry);
            }
            else
            {
                f(row) -= entry * value[c];
            }
        });
        reduced.start_.push_back(static_cast<int>(reduced.column_.size()));
    }
    return {std::move(reduced), std::move(f), contact_ ? std::optional(std::move(whole)) : std::nullopt};
}

} // namespace ATV::cpu::fem
