#pragma once

#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/units/frame.h"
#include "molpy_frame_bridge.h"
#include "path_handle.h"

#include <algorithm>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <string>
#include <string_view>
#include <type_traits>

namespace ATV::cpu::path
{
class StringMethod;
}

namespace ATV::python
{

// Both paths compare identities after establishing row correspondence.
inline std::string_view check_endpoints(const cpu::Frame& initial, const cpu::Frame& end, const std::string& method)
{
    const auto style = units::frame_profile(initial);
    if (style != units::frame_profile(end) ||
        (style == "lj" && units::reduced_reference(initial) != units::reduced_reference(end)))
        throw std::invalid_argument(method + " endpoint units differ");
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            if (initial.box.cell()(i, j) != end.box.cell()(i, j))
                throw std::invalid_argument(method + " endpoint boxes differ");
        }
    }
    auto check_identity = [&](auto key) {
        const bool present = initial.has("atoms", key.key);
        if (present != end.has("atoms", key.key) ||
            (present &&
             !std::equal(initial.span(key).data(), initial.span(key).data() + initial.nlocal(), end.span(key).data())))
            throw std::invalid_argument(method + " endpoint atom identities differ");
    };
    check_identity(kAtom_type);
    check_identity(kAtom_atomic_number);
    return style;
}

// Both strings check the endpoints and export snapshots the same way.
template <class Method>
struct StringBinding : PathHandle<Method>
{
    using Base = PathHandle<Method>;
    using Base::Base;

    BigInt run(const nb::object& start, const nb::object& end)
    {
        this->require_idle();
        using cpu::internal::FixedAtoms;
        constexpr auto policy =
            std::is_same_v<Method, cpu::path::StringMethod> ? FixedAtoms::import_mask : FixedAtoms::reject;
        auto a = cpu::internal::materialize(*borrow_molpy_frame(start), cpu::internal::EmptyHost::reject, {},
                                            std::nullopt, {}, policy);
        auto b = cpu::internal::materialize(*borrow_molpy_frame(end), cpu::internal::EmptyHost::reject, {},
                                            std::nullopt, {}, policy);
        if (a.nlocal() != b.nlocal() ||
            !std::equal(a.span(kAtom_tag).data(), a.span(kAtom_tag).data() + a.nlocal(), b.span(kAtom_tag).data()))
            throw std::invalid_argument("StringMethod needs matching atom rows and tags");
        this->method.set_units(check_endpoints(a, b, "StringMethod"));
        this->prototype = start.attr("copy")();
        typename Base::Running guard(this->running);
        nb::gil_scoped_release release;
        return this->method.run(a, b);
    }
};

template <class Method>
auto bind_string(nb::module_& m, const char* name)
{
    using PythonString = StringBinding<Method>;
    nb::class_<PythonString> cls(m, name, nb::type_slots(path_gc_slots<PythonString>()),
                                 "Fixed-image Cartesian string. Step is "
                                 "length/force and f_tol is force.");
    cls.def(nb::init<int, double, BigInt, double>(), nb::arg("n_images") = 12, nb::arg("step") = 0.01,
            nb::arg("max_iter") = 200, nb::arg("f_tol") = 0.05)
        .def(
            "projected_force",
            [](const PythonString& s, int i) {
                s.require_idle();
                return s.method.projected_force(i);
            },
            nb::arg("i"),
            "Copy atom-major xyz forces normal to the string at interior "
            "image i before the last update. Fixed rows are zero.")
        .def("run", &PythonString::run, nb::arg("start_frame"), nb::arg("end_frame"),
             "Return completed updates between fixed endpoints with matching "
             "units, cells, atom rows, tags and optional types and species. "
             "On CPU, matching int32 atoms.fixed (0 mobile, 1 fixed) locks identical xyz rows.")
        .def(
            "image",
            [](const PythonString& s, int i) {
                s.require_idle();
                cpu::Frame f;
                s.method.image(i, f);
                return s.export_frame(f);
            },
            nb::arg("i"), "Copy a final Frame with physical energy and forces (zero-based).")
        .def(
            "energy",
            [](const PythonString& s, int i) {
                s.require_idle();
                return s.method.energy(i);
            },
            nb::arg("i"), "Final physical energy at image i.")
        .def(
            "max_energy",
            [](const PythonString& s) {
                s.require_idle();
                return s.method.max_energy();
            },
            "Largest final physical energy.")
        .def_prop_ro("converged",
                     [](const PythonString& s) {
                         s.require_idle();
                         return s.method.converged();
                     })
        .def_prop_ro("n_images", [](const PythonString& s) { return s.method.n_images(); });
    return cls;
}

} // namespace ATV::python
