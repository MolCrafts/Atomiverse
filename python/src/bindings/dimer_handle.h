#pragma once
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/path/dimer.h"
#include "atomiverse/cpu/units/frame.h"
#include "path_evaluator.h"

#include <cstdint>
#include <nanobind/stl/string.h>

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
        auto frame = cpu::from_molpy(*ref);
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

inline void bind_dimer(nb::module_& m)
{
    nb::class_<PythonDimer> dimer(m, "Dimer", nb::type_slots(path_gc_slots<PythonDimer>()),
                                  "Local saddle search. delta and dR are the half-separation and translation cap "
                                  "in Frame length units. Each run starts a new mode from seed.");
    bind_path_evaluators(dimer);
    dimer
        .def(nb::init<double, double, int, double, double, std::uint64_t>(), nb::arg("delta") = .01,
             nb::arg("dR") = .05, nb::arg("max_rotations") = 8, nb::arg("rot_tol") = .001, nb::arg("f_tol") = .05,
             nb::arg("seed") = 1)
        .def_prop_ro("delta", [](const PythonDimer& s) { return s.idle().delta(); })
        .def_prop_ro("dR", [](const PythonDimer& s) { return s.idle().dR(); })
        .def_prop_ro("max_rotations", [](const PythonDimer& s) { return s.idle().max_rotations(); })
        .def_prop_ro("rot_tol", [](const PythonDimer& s) { return s.idle().rot_tol(); })
        .def_prop_ro("f_tol", [](const PythonDimer& s) { return s.idle().f_tol(); })
        .def_prop_ro("seed", [](const PythonDimer& s) { return s.idle().seed(); })
        .def(
            "set_convergence",
            [](PythonDimer& s, double force, double rotation) {
                s.require_idle();
                s.method.set_convergence(force, rotation);
            },
            nb::arg("f_tol"), nb::arg("rot_tol") = .001,
            "Set reflected and perpendicular endpoint force tolerances in Frame force units.")
        .def("run", &PythonDimer::run, nb::arg("frame"), nb::arg("max_iter"),
             "Return iterations and write the last midpoint, energy and physical forces to frame, "
             "even on exhaustion. Fixed coordinates are unsupported.")
        .def_prop_ro("converged", [](const PythonDimer& s) { return s.result().converged(); })
        .def_prop_ro("stop_reason", [](const PythonDimer& s) { return s.result().stop_reason(); })
        .def_prop_ro(
            "max_force", [](const PythonDimer& s) { return s.result().max_force(); },
            "Euclidean norm of the full midpoint force in Frame force units.");
}
} // namespace ATV::python
