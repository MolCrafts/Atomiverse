#pragma once

#include "atomiverse/core/cg_formula.h"
#include "atomiverse/cpu/minimize/line_search.h"
#include "atomiverse/cpu/task/task_spec.h"

#include <optional>

namespace ATV::python
{

// Both local drivers read these values. The launcher carries only the
// original task parameters, so it must be able to reconstruct the rest.
struct PythonLineSearch
{
    using Mode = cpu::minimizer::LineSearchMode;
    Mode mode;
    double c1;
    double c2;
    double max_step;
    double min_alpha;

    PythonLineSearch(const char* owner, double alpha0, double default_c2, Mode search, std::optional<double> decrease,
                     std::optional<double> curvature, std::optional<double> cap, std::optional<double> minimum);

    [[nodiscard]] bool is_default(double curvature) const
    {
        return mode == Mode::StrongWolfe && c1 == 1e-4 && c2 == curvature && max_step == 0.2 && min_alpha == 1e-8;
    }
};

struct PythonCG
{
    cpu::task::CGParams params;
    minimizer::CGFormula formula;
    PythonLineSearch search;

    [[nodiscard]] bool uses_default_search() const
    {
        return formula == minimizer::CGFormula::PolakRibierePlus && search.is_default(0.1);
    }
};

struct PythonLBFGS
{
    cpu::task::LBFGSParams params;
    PythonLineSearch search;

    [[nodiscard]] bool uses_default_search() const { return search.is_default(0.9); }
};

} // namespace ATV::python
