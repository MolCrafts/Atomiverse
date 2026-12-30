#pragma once

#include "atomiverse/core/cg_formula.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/task/task_spec.h"

namespace ATV::python
{

// Both local drivers read these values. The launcher carries only the
// original task parameters, so it must be able to reconstruct the rest.
struct PythonLineSearch
{
    using Mode = cpu::minimizer::LineSearchMode;
    explicit constexpr PythonLineSearch(double curvature) : c2(curvature) {}

    Mode mode = Mode::StrongWolfe;
    double c1 = 1e-4;
    double c2;
    double max_step = 0.2;
    double min_alpha = 1e-8;

    bool operator==(const PythonLineSearch&) const = default;
};

struct PythonCG
{
    cpu::task::CGParams params;
    minimizer::CGFormula formula = minimizer::CGFormula::PolakRibierePlus;
    static constexpr PythonLineSearch default_search{0.1};
    PythonLineSearch search = default_search;

    [[nodiscard]] bool uses_default_search() const
    {
        return formula == minimizer::CGFormula::PolakRibierePlus && search == default_search;
    }
};

struct PythonLBFGS
{
    cpu::task::LBFGSParams params;
    static constexpr PythonLineSearch default_search{0.9};
    PythonLineSearch search = default_search;

    [[nodiscard]] bool uses_default_search() const { return search == default_search; }
};

} // namespace ATV::python
