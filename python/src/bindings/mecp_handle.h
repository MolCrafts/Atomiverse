#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/internal/search_axes.h"
#include "atomiverse/cpu/path/mecp.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include <algorithm>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string_view.h>
#include <vector>

namespace ATV::python
{
struct PythonMECP
{
    cpu::path::MECP method;
    nb::object surface_a, surface_b;
    struct Snapshot
    {
        nb::object frame;
        ::rust::Box<molrs::FrameRef> ref;
        explicit Snapshot(const nb::object& input) : frame(input.attr("copy")()), ref(borrow_molpy_frame(frame)) {}
    };
    Snapshot* active = nullptr;
    nb::object input_meta;
    bool tagged = false, boxed = false;
    static constexpr std::array columns{kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz};
    static constexpr std::array<std::string_view, 1> extra{"fixed_axes"};
    bool ready = false;

    PythonMECP(double gap, double force, double step, int memory, int retries)
        : method(gap, force, step, memory, retries)
    {
    }

    void idle() const
    {
        if (active)
            throw std::runtime_error("MECP already running");
    }

    template <class T = double>
    static auto column(const nb::object& atoms, const char* name, int n)
    {
        nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::device::cpu> view;
        if (!nb::try_cast(atoms[name], view, false) || view.size() != static_cast<size_t>(n))
            throw std::invalid_argument("MECP: invalid surface column");
        return view;
    }

    [[noreturn]] static void changed()
    {
        throw std::invalid_argument("MECP: surface changed geometry, identities or units");
    }

    void check_units(const nb::object& meta) const
    {
        for (const auto* key :
             {"units_style", "units_lj_identity", "units_lj_mass_kg", "units_lj_length_m", "units_lj_energy_j"})
        {
            const bool present = PyMapping_HasKeyString(input_meta.ptr(), key) != 0;
            if (present != (PyMapping_HasKeyString(meta.ptr(), key) != 0) ||
                (present && !nb::object(input_meta[key]).equal(meta[key])))
                changed();
        }
    }

    void check_box(const molrs::FrameRef& ref, const cpu::Box& expected) const
    {
        if (molrs::frame_has_box(ref) != boxed)
            changed();
        if (!boxed)
            return;
        const auto box = molrs::frame_box(ref);
        for (int i = 0; i < 3; ++i)
        {
            if (box.origin[i] != 0 || box.pbc[i] != expected.periodic()[i])
                changed();
            for (int j = 0; j < 3; ++j)
            {
                if (box.h[3 * i + j] != expected.cell()(i, j))
                    changed();
            }
        }
    }

    template <class T, class Key>
    static void check_identity(const nb::object& atoms, cpu::Frame& point, Key key, const char* name, bool present)
    {
        if (present != nb::cast<bool>(atoms.attr("__contains__")(name)))
            changed();
        if (!present)
            return;
        const auto values = column<const T>(atoms, name, point.nlocal());
        const auto* expected = point.span(key).data();
        for (size_t i = 0; i < values.size(); ++i)
        {
            if (values(i) != static_cast<T>(expected[i]))
                changed();
        }
    }

    auto callback(nb::object& slot, nb::callable fn)
    {
        idle();
        slot = std::move(fn);
        return [this, &slot](cpu::Frame& point) {
            const nb::gil_scoped_acquire acquire;
            auto& snapshot = active[&slot == &surface_b];
            auto& copy = snapshot.frame;
            const int n = point.nlocal();
            // evaluate() already poisoned all four outputs in the native
            // surface. Carry those sentinels over on every trial.
            copy.attr("meta")["energy"] = point.meta.get(kEnergy);
            // Callbacks can replace force columns. Borrow current storage
            // only until the next Python call into the surface.
            {
                const nb::object atoms = copy["atoms"];
                for (auto key : columns)
                {
                    const auto view = column(atoms, key.key, n);
                    const auto* values = point.span(key).data();
                    for (size_t i = 0; i < view.size(); ++i)
                        view(i) = values[i];
                }
            }
            slot(copy);
            const nb::object atoms = copy["atoms"];
            const nb::object meta = copy.attr("meta");
            check_units(meta);
            check_box(*snapshot.ref, point.box);
            check_identity<std::int32_t>(atoms, point, kAtom_tag, "tag", tagged);
            check_identity<std::uint64_t>(atoms, point, kAtom_type, "type_id",
                                          point.has(kAtom_type.block, kAtom_type.key));
            check_identity<std::uint64_t>(atoms, point, kAtom_atomic_number, "atomic_number",
                                          point.has(kAtom_atomic_number.block, kAtom_atomic_number.key));
            // Native evaluate checks coordinates against the accepted input.
            for (auto key : columns)
            {
                const auto values = column<const double>(atoms, key.key, n);
                auto* out = point.span(key).data();
                for (size_t i = 0; i < values.size(); ++i)
                    out[i] = values(i);
            }
            point.meta.get(kEnergy) = nb::cast<double>(meta["energy"]);
        };
    }

    BigInt run(const nb::object& frame, BigInt budget)
    {
        idle();
        ready = false;
        auto ref = borrow_molpy_frame(frame);
        auto point = cpu::internal::materialize(*ref, cpu::internal::EmptyHost::reject, {}, std::nullopt, extra,
                                                cpu::internal::FixedAtoms::import_mask);
        if (molrs::frame_has_block(*ref, "fixed_axes"))
        {
            if (!has_molpy_column(*ref, "atoms", "tag"))
                throw std::invalid_argument("Supply atoms.tag when using fixed_axes");
            const auto count = molrs::frame_block_n_rows(*ref, "fixed_axes");
            point.blocks.emplace("fixed_axes", cpu::Block(static_cast<int>(count)));
            for (auto key : cpu::path::internal::axis_columns)
            {
                auto values = molrs::frame_column_i32(*ref, key.block, key.key);
                if (values.size() != static_cast<std::size_t>(count))
                    throw std::invalid_argument("Supply scalar fixed_axes columns");
                point.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
                std::ranges::copy(values, point.span(key).data());
            }
        }
        Snapshot surfaces[]{Snapshot(frame), Snapshot(frame)};
        const std::vector<double> initial(point.nlocal());
        for (auto& surface : surfaces)
        {
            for (auto key : columns)
            {
                molrs::frame_set_column_f64(*surface.ref, key.block, key.key,
                                            ::rust::Slice<const double>(initial.data(), initial.size()));
            }
        }
        tagged = has_molpy_column(*ref, "atoms", "tag");
        boxed = molrs::frame_has_box(*ref);
        input_meta = frame.attr("meta");
        active = surfaces;
        struct Guard
        {
            PythonMECP& search;
            explicit Guard(PythonMECP& owner) : search(owner) {}
            Guard(const Guard&) = delete;
            Guard& operator=(const Guard&) = delete;
            ~Guard()
            {
                search.active = nullptr;
                search.input_meta.reset();
            }
        } guard{*this};
        BigInt updates = 0;
        try
        {
            nb::gil_scoped_release release;
            updates = method.run(point, budget);
        }
        catch (...)
        {
            if (method.stop_reason() == "trial_error")
            {
                cpu::to_molpy(point, *ref);
                ready = true;
            }
            throw;
        }
        cpu::to_molpy(point, *ref);
        ready = true;
        return updates;
    }

    [[nodiscard]] const cpu::path::MECP& result() const
    {
        if (!ready)
            throw std::runtime_error("MECP: run first");
        return method;
    }
};

// A surface can close over its search. Expose both owned references to
// Python's cycle collector, including when the callbacks live at module scope.
inline int traverse_mecp(PyObject* self, visitproc visit, void* arg)
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast): the cast is inside the CPython macro.
    Py_VISIT(Py_TYPE(self));
    if (nb::inst_ready(self))
    {
        auto* search = nb::inst_ptr<PythonMECP>(self);
        Py_VISIT(search->surface_a.ptr());
        Py_VISIT(search->surface_b.ptr());
        Py_VISIT(search->input_meta.ptr());
    }
    return 0;
}

inline int clear_mecp(PyObject* self)
{
    if (nb::inst_ready(self))
    {
        auto* search = nb::inst_ptr<PythonMECP>(self);
        search->surface_a.reset();
        search->surface_b.reset();
        search->input_meta.reset();
    }
    return 0;
}

inline void bind_mecp(nb::module_& m)
{
    static PyType_Slot slots[] = {{Py_tp_traverse, reinterpret_cast<void*>(traverse_mecp)},
                                  {Py_tp_clear, reinterpret_cast<void*>(clear_mecp)},
                                  {0, nullptr}};

    nb::class_<PythonMECP>(m, "MECP", nb::type_slots(slots),
                           "Local smooth crossing search. gap_tol is energy, force_tol is "
                           "energy/length, max_step is total displacement in Frame units. Each "
                           "surface "
                           "reuses its own Frame during a run. Copy it to retain a trial.")
        .def(nb::init<double, double, double, int, int>(), nb::arg("gap_tol") = 1e-9, nb::arg("force_tol") = 1e-7,
             nb::arg("max_step") = .2, nb::arg("memory") = 8, nb::arg("max_backtracks") = 31)
        .def(
            "set_surface_a",
            [](PythonMECP& s, nb::callable fn) { s.method.set_surface_a(s.callback(s.surface_a, std::move(fn))); },
            nb::arg("fn"), "Write energy and fx, fy, fz on the surface A snapshot.")
        .def(
            "set_surface_b",
            [](PythonMECP& s, nb::callable fn) { s.method.set_surface_b(s.callback(s.surface_b, std::move(fn))); },
            nb::arg("fn"), "Write energy and fx, fy, fz on the surface B snapshot.")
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
