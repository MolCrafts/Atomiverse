#pragma once
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/minimize/internal/search_frame.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/units/frame.h"
#include "path_evaluator.h"

namespace ATV::python
{
class PythonDimer : public PathHandle<cpu::path::Dimer>
{
  public:
    using PathHandle::PathHandle;

    [[nodiscard]] const cpu::path::Dimer& idle() const
    {
        require_idle();
        return method;
    }

    [[nodiscard]] const cpu::path::Dimer& result() const
    {
        require_idle();
        if (!ready_)
            throw std::runtime_error("Dimer: run first");
        return method;
    }

    BigInt run(const nb::object& input, BigInt budget)
    {
        require_idle();
        const Running guard(running);
        ready_ = false;
        auto ref = borrow_molpy_frame(input);
        auto frame = cpu::minimizer::internal::import_search_frame(*ref);
        method.set_units(units::frame_profile(frame));
        if (!functions.empty())
            prototype = input.attr("copy")();
        BigInt iterations = 0;
        {
            const ATV::detail::ScopeExit clear_prototype([this] { prototype.reset(); });
            nb::gil_scoped_release release;
            iterations = method.run(frame, budget);
        }
        cpu::to_molpy(frame, *ref);
        ready_ = true;
        return iterations;
    }

  private:
    bool ready_ = false;
};
} // namespace ATV::python
