#pragma once

#include "atomiverse/cpu/task/task_spec.h"

namespace ATV::python
{

// The launcher represents only the default formula and line search.
struct PythonCG
{
    cpu::task::CGParams params;
    bool fixed_fletcher_reeves = false;
};

} // namespace ATV::python
