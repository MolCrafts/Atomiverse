#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/mecp.h"
#include "molpy_frame_bridge.h"
#include <algorithm>
#include <limits>
#include <nanobind/stl/string_view.h>
#include <vector>

namespace ATV {
namespace {
struct PythonMECP {
    cpu::path::MECP method;
    nb::object prototype;
    std::vector<double> buffer;
    bool ready = false;

    PythonMECP(double gap, double force, double step, int memory)
        : method(gap, force, step, memory) {}

    void idle() const {
        if (prototype.is_valid())
            throw std::runtime_error("MECP already running");
    }

    auto callback(nb::callable fn) {
        idle();
        return [this, fn = std::move(fn)](cpu::Frame& point) {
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
            fn(copy);
            for (auto key : {"fx", "fy", "fz"})
                if (!nb::cast<bool>(copy["atoms"].attr("__contains__")(key)))
                    throw std::invalid_argument(
                        "MECP requires forces fx, fy, fz");
            // Reimport the snapshot so native checks also cover Python changes
            // to positions, units, cell and identities.
            point = cpu::internal::materialize(
                *ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, {},
                cpu::internal::FixedAtoms::import_mask);
            point.meta.get(kEnergy) =
                nb::cast<double>(copy.attr("meta")["energy"]);
        };
    }

    BigInt run(nb::object frame, BigInt budget) {
        idle();
        ready = false;
        auto ref = borrow_molpy_frame(frame);
        auto point = cpu::internal::materialize(
            *ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, {},
            cpu::internal::FixedAtoms::import_mask);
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
        {
            nb::gil_scoped_release release;
            updates = method.run(point, budget);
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

void bind_mecp(nb::module_& m) {
    nb::class_<PythonMECP>(
        m, "MECP",
        "Local smooth crossing search. gap_tol is energy, force_tol is "
        "energy/length, max_step is total displacement in Frame units.")
        .def(nb::init<double, double, double, int>(), nb::arg("gap_tol") = 1e-6,
             nb::arg("force_tol") = 1e-4, nb::arg("max_step") = .2,
             nb::arg("memory") = 8)
        .def(
            "set_surface_a",
            [](PythonMECP& s, nb::callable fn) {
                s.method.set_surface_a(s.callback(std::move(fn)));
            },
            nb::arg("fn"),
            "Write energy and fx, fy, fz on the surface A snapshot.")
        .def(
            "set_surface_b",
            [](PythonMECP& s, nb::callable fn) {
                s.method.set_surface_b(s.callback(std::move(fn)));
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
