#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <utility>

namespace ATV::python {
struct PythonFollowing : ATV::cpu::path::EigenvectorFollowing {
    using EigenvectorFollowing::EigenvectorFollowing;
    bool running = false;
    ATV::BigInt search(nb::object input, ATV::BigInt budget, nb::callable fn,
                       cpu::path::SaddleConverged* criterion = nullptr,
                       std::string_view units = {}) {
        using namespace ATV;
        if (running)
            throw std::runtime_error("EigenvectorFollowing already running");
        auto src = borrow_molpy_frame(input);
        constexpr std::array<std::string_view, 1> extra{"fixed_axes"};
        auto frame = cpu::internal::materialize(
            *src, cpu::internal::EmptyHost::reject, {}, std::nullopt, extra,
            cpu::internal::FixedAtoms::import_mask);
        if (molrs::frame_has_block(*src, "fixed_axes")) {
            if (!has_molpy_column(*src, "atoms", "tag"))
                throw std::invalid_argument(
                    "Supply atoms.tag when using fixed_axes");
            const auto count = molrs::frame_block_n_rows(*src, "fixed_axes");
            frame.blocks.emplace("fixed_axes", cpu::Block(count));
            for (auto key : cpu::path::internal::fixed_axes) {
                auto values = molrs::frame_column_i32(*src, key.block, key.key);
                if (values.size() != count)
                    throw std::invalid_argument(
                        "Supply scalar fixed_axes columns");
                frame.block("fixed_axes").insert(key.key, {.dtype = key.dtype});
                std::ranges::copy(values, frame.span(key).data());
            }
        }
        if (!units.empty()
            && nb::cast<bool>(
                input.attr("meta").attr("__contains__")("units_style"))
            && nb::cast<std::string>(input.attr("meta")["units_style"])
                   != units)
            throw std::invalid_argument(
                "Match Minimize units to the Frame for EigenvectorFollowing");
        auto image = input.attr("copy")();
        auto ref = borrow_molpy_frame(image);
        nb::object meta = image.attr("meta");
        const bool tagged = has_molpy_column(*src, "atoms", "tag");
        const auto n = static_cast<size_t>(frame.nlocal());
        // Create the output storage once. molpy's numeric Block reads are
        // writable views. Reborrow after Python, which may replace a column.
        const std::vector<double> zeros(n);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(*ref, key.block, key.key,
                                        {zeros.data(), n});
        nb::object atoms = image["atoms"];
        auto column = [&](const char* name, auto scalar) {
            nb::ndarray<nb::numpy, decltype(scalar), nb::ndim<1>, nb::c_contig,
                        nb::device::cpu>
                view;
            nb::object array = atoms[name];
            if (!nb::try_cast(array, view, false) || view.size() != n)
                throw std::invalid_argument(
                    "Supply one value per atom in the original column dtype");
            return view;
        };
        set_force_fn([&, callback = fn](cpu::Frame& f) {
            // Step::evaluate poisons energy and forces before every probe.
            meta["energy"] = f.meta.get(kEnergy);
            if (nb::cast<bool>(meta.attr("__contains__")("stress")))
                meta.attr("__delitem__")("stress");
            f.meta.get(kStress) = frame.meta.get(kStress);
            for (auto key :
                 {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz}) {
                auto values = column(key.key, double{});
                std::copy_n(f.span(key).data(), n, values.data());
            }
            callback(image);
            atoms = image["atoms"];
            auto check_identity = [&](const char* name, auto key, bool present,
                                      auto scalar) {
                if (present != nb::cast<bool>(atoms.attr("__contains__")(name)))
                    throw std::invalid_argument(
                        "Evaluator changed atom identities");
                if (present) {
                    auto values = column(name, scalar);
                    if (!std::equal(values.data(), values.data() + n,
                                    f.span(key).data(), [](auto a, auto b) {
                                        return std::cmp_equal(a, b);
                                    }))
                        throw std::invalid_argument(
                            "Evaluator changed atom identities or order");
                }
            };
            check_identity("tag", kAtom_tag, tagged, std::int32_t{});
            check_identity("type_id", kAtom_type,
                           f.has("atoms", kAtom_type.key), std::uint64_t{});
            check_identity("atomic_number", kAtom_atomic_number,
                           f.has("atoms", kAtom_atomic_number.key),
                           std::uint64_t{});
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                auto values = column(key.key, double{});
                if (!std::equal(values.data(), values.data() + n,
                                f.span(key).data()))
                    throw std::invalid_argument("Evaluator moved atoms");
            }
            if (nb::cast<bool>(meta.attr("__contains__")("stress")))
                f.meta.get(kStress) = nb::cast<MetaF64x6>(meta["stress"]);
            f.meta.get(kEnergy) = nb::cast<double>(meta["energy"]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                auto values = column(key.key, double{});
                std::copy_n(values.data(), n, f.span(key).data());
            }
        });
        running = true;
        struct Guard {
            PythonFollowing& self;
            ~Guard() {
                self.set_force_fn({});
                self.running = false;
            }
        } guard{*this};
        auto result =
            criterion ? run(frame, budget, *criterion) : run(frame, budget);
        cpu::to_molpy(frame, *src);
        return result;
    }
};
inline void bind_eigenvector_following(nb::module_& m) {
    using E = PythonFollowing;
    // A Python callback can capture its search. Store it in the instance
    // dictionary so Python can see and collect that reference cycle.
    nb::class_<E>(m, "EigenvectorFollowing", nb::dynamic_attr(),
                  "Cartesian index-one saddle search. Distances, force "
                  "tolerance and curvature threshold use the Frame units.")
        .def(nb::init<double, double, double, double, double, int>(),
             nb::arg("displacement") = .001, nb::arg("radius") = .1,
             nb::arg("max_radius") = .5, nb::arg("gradient_tol") = 1e-8,
             nb::arg("curvature_tol") = 1e-8, nb::arg("initial_mode") = 0)
        .def(
            "set_force_fn",
            [](nb::object self, nb::callable fn) {
                self.attr("_force_fn") = std::move(fn);
            },
            nb::arg("fn"),
            "Write energy and physical fx, fy, fz on every call. The private "
            "Frame is reused within a run.")
        .def(
            "run",
            [](nb::object self, nb::object frame, ATV::BigInt budget) {
                if (!nb::hasattr(self, "_force_fn"))
                    throw std::invalid_argument("Call set_force_fn before run");
                return nb::cast<E&>(self).search(
                    frame, budget,
                    nb::cast<nb::callable>(self.attr("_force_fn")));
            },
            nb::arg("frame"), nb::arg("max_iter"),
            "Return accepted moves. Check converged for index-one "
            "certification.")
        .def_prop_ro("converged",
                     [](const E& self) { return self.converged(); })
        .def_prop_ro("iterations",
                     [](const E& self) { return self.iterations(); })
        .def_prop_ro("rejections",
                     [](const E& self) { return self.rejections(); })
        .def_prop_ro("spectrum", [](const E& self) { return self.spectrum(); })
        .def_prop_ro("mode", [](const E& self) { return self.mode(); })
        .def_prop_ro("gradient_norm",
                     [](const E& self) { return self.gradient_norm(); })
        .def_prop_ro("curvature",
                     [](const E& self) { return self.curvature(); });
    nb::class_<cpu::path::SaddleConverged>(
        m, "SaddleConverged", nb::dynamic_attr(),
        "Require stationarity and a single negative curvature on the followed "
        "mode.")
        .def(
            "__init__",
            [](nb::pointer_and_handle<cpu::path::SaddleConverged> self,
               E& search) {
                // A force callback may close over its driver. Expose the
                // borrowed search to Python's cycle collector.
                self.h.attr("_search") =
                    nb::cast(&search, nb::rv_policy::reference);
                new (self.p) cpu::path::SaddleConverged(search);
            },
            nb::arg("search"));
}
} // namespace ATV::python
