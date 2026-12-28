#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/internal/search_axes.h"
#include "atomiverse/cpu/path/mecp.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include <algorithm>
#include <limits>
#include <nanobind/stl/string_view.h>
#include <vector>

namespace ATV {
namespace {
struct PythonMECP {
    cpu::path::MECP method;
    nb::object prototype, surface_a, surface_b;
    std::vector<double> buffer;
    static constexpr std::array<std::string_view, 1> extra{"fixed_axes"};
    bool ready = false;

    PythonMECP(double gap, double force, double step, int memory, int retries)
        : method(gap, force, step, memory, retries) {}

    void idle() const {
        if (prototype.is_valid())
            throw std::runtime_error("MECP already running");
    }

    auto callback(nb::object& slot, nb::callable fn) {
        idle();
        slot = std::move(fn);
        return [this, &slot](cpu::Frame& point) {
            nb::gil_scoped_acquire acquire;
            auto copy = prototype.attr("copy")();
            auto ref = borrow_molpy_frame(copy);
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                std::copy_n(point.span(key).data(), point.nlocal(),
                            buffer.begin());
                molrs::frame_set_column_f64(
                    *ref, key.block, key.key,
                    ::rust::Slice<const double>(buffer.data(), buffer.size()));
            }
            slot(copy);
            for (auto key : {"fx", "fy", "fz"})
                if (!nb::cast<bool>(copy["atoms"].attr("__contains__")(key)))
                    throw std::invalid_argument(
                        "MECP requires forces fx, fy, fz");
            // Reimport the snapshot so native checks also cover Python changes
            // to positions, units, cell and identities.
            auto evaluated = cpu::internal::materialize(
                *ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, extra,
                cpu::internal::FixedAtoms::import_mask);
            // The generic importer accepts fixed_axes but leaves its native
            // representation to the search. Keep that prepared block.
            if (auto axes = point.blocks.extract("fixed_axes"); axes)
                evaluated.blocks.insert(std::move(axes));
            point = std::move(evaluated);
            point.meta.get(kEnergy) =
                nb::cast<double>(copy.attr("meta")["energy"]);
        };
    }

    BigInt run(nb::object frame, BigInt budget) {
        idle();
        ready = false;
        auto ref = borrow_molpy_frame(frame);
        auto point = cpu::internal::materialize(
            *ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, extra,
            cpu::internal::FixedAtoms::import_mask);
        if (molrs::frame_has_block(*ref, "fixed_axes")) {
            if (!has_molpy_column(*ref, "atoms", "tag"))
                throw std::invalid_argument(
                    "Supply atoms.tag when using fixed_axes");
            const auto count = molrs::frame_block_n_rows(*ref, "fixed_axes");
            point.blocks.emplace("fixed_axes", cpu::Block(count));
            for (auto key : cpu::path::internal::axis_columns) {
                auto values = molrs::frame_column_i32(*ref, key.block, key.key);
                if (values.size() != count)
                    throw std::invalid_argument(
                        "Supply scalar fixed_axes columns");
                point.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
                std::ranges::copy(values, point.span(key).data());
            }
        }
        prototype = frame.attr("copy")();
        struct Guard {
            nb::object& obj;
            ~Guard() { obj.reset(); }
        } guard{prototype};
        const double missing = std::numeric_limits<double>::quiet_NaN();
        prototype.attr("meta")["energy"] = missing;
        buffer.assign(point.nlocal(), missing);
        auto source = borrow_molpy_frame(prototype);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(
                *source, key.block, key.key,
                ::rust::Slice<const double>(buffer.data(), buffer.size()));
        BigInt updates;
        try {
            nb::gil_scoped_release release;
            updates = method.run(point, budget);
        } catch (...) {
            if (method.stop_reason() == "trial_error") {
                cpu::to_molpy(point, *ref);
                ready = true;
            }
            throw;
        }
        cpu::to_molpy(point, *ref);
        ready = true;
        return updates;
    }

    const cpu::path::MECP& result() const {
        if (!ready)
            throw std::runtime_error("MECP: run first");
        return method;
    }
};

// A surface can close over its search. Expose both owned references to
// Python's cycle collector, including when the callbacks live at module scope.
int traverse_mecp(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    if (nb::inst_ready(self)) {
        auto* search = nb::inst_ptr<PythonMECP>(self);
        Py_VISIT(search->surface_a.ptr());
        Py_VISIT(search->surface_b.ptr());
        Py_VISIT(search->prototype.ptr());
    }
    return 0;
}

int clear_mecp(PyObject* self) {
    if (nb::inst_ready(self)) {
        auto* search = nb::inst_ptr<PythonMECP>(self);
        search->surface_a.reset();
        search->surface_b.reset();
        search->prototype.reset();
    }
    return 0;
}

void bind_mecp(nb::module_& m) {
    static PyType_Slot slots[] = {
        {Py_tp_traverse, reinterpret_cast<void*>(traverse_mecp)},
        {Py_tp_clear, reinterpret_cast<void*>(clear_mecp)},
        {0, nullptr}};

    nb::class_<PythonMECP>(
        m, "MECP", nb::type_slots(slots),
        "Local smooth crossing search. gap_tol is energy, force_tol is "
        "energy/length, max_step is total displacement in Frame units.")
        .def(nb::init<double, double, double, int, int>(),
             nb::arg("gap_tol") = 1e-9, nb::arg("force_tol") = 1e-7,
             nb::arg("max_step") = .2, nb::arg("memory") = 8,
             nb::arg("max_backtracks") = 31)
        .def(
            "set_surface_a",
            [](PythonMECP& s, nb::callable fn) {
                s.method.set_surface_a(s.callback(s.surface_a, std::move(fn)));
            },
            nb::arg("fn"),
            "Write energy and fx, fy, fz on the surface A snapshot.")
        .def(
            "set_surface_b",
            [](PythonMECP& s, nb::callable fn) {
                s.method.set_surface_b(s.callback(s.surface_b, std::move(fn)));
            },
            nb::arg("fn"),
            "Write energy and fx, fy, fz on the surface B snapshot.")
        .def("run", &PythonMECP::run, nb::arg("frame"), nb::arg("max_iter"),
             "Return accepted updates. Write the final geometry, mean energy "
             "and physical mean forces to frame.")
        .def_prop_ro("converged",
                     [](const PythonMECP& s) { return s.result().converged(); })
        .def_prop_ro(
            "stop_reason",
            [](const PythonMECP& s) { return s.result().stop_reason(); })
        .def_prop_ro(
            "rejected_trials",
            [](const PythonMECP& s) { return s.result().rejected_trials(); })
        .def_prop_ro("energy_a",
                     [](const PythonMECP& s) { return s.result().energy_a(); })
        .def_prop_ro("energy_b",
                     [](const PythonMECP& s) { return s.result().energy_b(); })
        .def_prop_ro("gap",
                     [](const PythonMECP& s) { return s.result().gap(); })
        .def_prop_ro("projected_force_norm", [](const PythonMECP& s) {
            return s.result().projected_force_norm();
        });
}
} // namespace
} // namespace ATV
