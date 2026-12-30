#pragma once
#include "atomiverse/cpu/minimize/internal/search_frame.h"
#include "atomiverse/cpu/path/mecp.h"
#include "atomiverse/cpu/units/frame.h"
#include "path_evaluator.h"
#include <memory>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unique_ptr.h>
#include <utility>

namespace ATV::python
{
/// The evaluator slots of one surface. They keep their search alive.
struct SurfaceSlots
{
    std::shared_ptr<cpu::path::MECP> search;
    cpu::Evaluate* slots;

    template <class Evaluator>
    void set_evaluator(Evaluator evaluator)
    {
        slots->set_evaluator(std::move(evaluator));
    }
    template <class Evaluator>
    void set_evaluator_ref(Evaluator& evaluator)
    {
        slots->set_evaluator_ref(evaluator);
    }
    template <class List>
    void set_neighbor(List list)
    {
        slots->set_neighbor(std::move(list));
    }
};
using PythonSurface = PathHandle<SurfaceSlots>;

struct PythonMECP
{
    std::shared_ptr<cpu::path::MECP> method;
    nb::object surface_a, surface_b; ///< PythonSurface, the owners of what the slots borrow.
    bool ready = false;

    PythonMECP(double gap, double force, double step, int memory, int retries)
        : method(std::make_shared<cpu::path::MECP>(gap, force, step, memory, retries)),
          surface_a(surface(method->surface_a())), surface_b(surface(method->surface_b()))
    {
    }

    [[nodiscard]] nb::object surface(cpu::Evaluate& slots) const
    {
        return nb::cast(std::make_unique<PythonSurface>(SurfaceSlots{method, &slots}));
    }

    BigInt run(const nb::object& input, BigInt budget)
    {
        auto& a = nb::cast<PythonSurface&>(surface_a);
        auto& b = nb::cast<PythonSurface&>(surface_b);
        a.require_idle();
        ready = false;
        auto ref = borrow_molpy_frame(input);
        auto frame = cpu::minimizer::internal::import_search_frame(*ref);
        method->set_units(units::frame_profile(frame));
        a.prototype = b.prototype = input.attr("copy")();
        BigInt updates = 0;
        const PythonSurface::Running guard_a(a.running);
        const PythonSurface::Running guard_b(b.running);
        try
        {
            nb::gil_scoped_release release;
            updates = method->run(frame, budget);
        }
        catch (...)
        {
            if (method->stop_reason() == "trial_error")
            {
                cpu::to_molpy(frame, *ref);
                ready = true;
            }
            throw;
        }
        cpu::to_molpy(frame, *ref);
        ready = true;
        return updates;
    }

    [[nodiscard]] const cpu::path::MECP& result() const
    {
        if (!ready)
            throw std::runtime_error("MECP: run first");
        return *method;
    }
    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(surface_a.ptr());
        Py_VISIT(surface_b.ptr());
        return 0;
    }
    void clear()
    {
        surface_a.reset();
        surface_b.reset();
    }
};

inline void bind_mecp(nb::module_& m)
{
    nb::class_<PythonSurface> surface(m, "MECPSurface", nb::type_slots(path_gc_slots<PythonSurface>()),
                                      "Evaluator and neighbor slots of one surface of an MECP search.");
    bind_path_evaluators(surface);
    nb::class_<PythonMECP>(m, "MECP", nb::type_slots(path_gc_slots<PythonMECP>()),
                           "Local smooth crossing search. gap_tol is energy, force_tol is "
                           "energy/length, max_step is total displacement in Frame units. Mount "
                           "the evaluators of each surface on surface_a and surface_b.")
        .def(nb::init<double, double, double, int, int>(), nb::arg("gap_tol") = 1e-9, nb::arg("force_tol") = 1e-7,
             nb::arg("max_step") = .2, nb::arg("memory") = 8, nb::arg("max_backtracks") = 31)
        .def_prop_ro(
            "surface_a", [](const PythonMECP& s) { return s.surface_a; }, "Evaluator slots of surface A.")
        .def_prop_ro(
            "surface_b", [](const PythonMECP& s) { return s.surface_b; }, "Evaluator slots of surface B.")
        .def("run", &PythonMECP::run, nb::arg("frame"), nb::arg("max_iter"),
             "Return accepted updates. Write the final geometry, mean energy "
             "and physical mean forces to frame.")
        .def_prop_ro("converged", [](const PythonMECP& s) { return s.result().converged(); })
        .def_prop_ro("stop_reason", [](const PythonMECP& s) { return s.result().stop_reason(); })
        .def_prop_ro("rejected_trials", [](const PythonMECP& s) { return s.result().rejected_trials(); })
        .def_prop_ro("energy_a", [](const PythonMECP& s) { return s.result().energy_a(); })
        .def_prop_ro("energy_b", [](const PythonMECP& s) { return s.result().energy_b(); })
        .def_prop_ro("gap", [](const PythonMECP& s) { return s.result().gap(); })
        .def_prop_ro("projected_force_norm", [](const PythonMECP& s) { return s.result().projected_force_norm(); });
}
} // namespace ATV::python
