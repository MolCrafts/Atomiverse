#pragma once
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/path/eigenvector_following.h"
#include "atomiverse/cpu/path/internal/eigenvector_following.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include <limits>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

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
        auto prototype = input.attr("copy")();
        auto base = borrow_molpy_frame(prototype);
        const auto n = static_cast<size_t>(frame.nlocal());
        std::vector<double> buffer(n, std::numeric_limits<double>::quiet_NaN());
        prototype.attr("meta")["energy"] = buffer.front();
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            molrs::frame_set_column_f64(*base, key.block, key.key,
                                        {buffer.data(), n});
        const bool tagged = has_molpy_column(*base, "atoms", "tag");
        set_force_fn([&, callback = fn](cpu::Frame& f) {
            auto copy = prototype.attr("copy")();
            auto ref = borrow_molpy_frame(copy);
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                std::copy_n(f.span(key).data(), n, buffer.data());
                molrs::frame_set_column_f64(*ref, key.block, key.key,
                                            {buffer.data(), n});
            }
            callback(copy);
            if (tagged != has_molpy_column(*ref, "atoms", "tag"))
                throw std::invalid_argument("Evaluator changed atom tags");
            if (tagged) {
                auto tags = molrs::frame_column_i32(*ref, "atoms", "tag");
                if (tags.size() != n
                    || !std::equal(tags.begin(), tags.end(),
                                   f.span(kAtom_tag).data()))
                    throw std::invalid_argument(
                        "Evaluator changed atom tags or order");
            }
            for (auto key : {"type_id", "atomic_number"}) {
                const bool present = has_molpy_column(*base, "atoms", key);
                if (present != has_molpy_column(*ref, "atoms", key)
                    || (present
                        && !std::ranges::equal(
                            molrs::frame_column_u64(*base, "atoms", key),
                            molrs::frame_column_u64(*ref, "atoms", key))))
                    throw std::invalid_argument(
                        "Evaluator changed atom identities");
            }
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                auto values = molrs::frame_column_f64(*ref, key.block, key.key);
                if (values.size() != n
                    || !std::equal(values.begin(), values.end(),
                                   f.span(key).data()))
                    throw std::invalid_argument("Evaluator moved atoms");
            }
            if (nb::cast<bool>(
                    copy.attr("meta").attr("__contains__")("stress")))
                f.meta.get(kStress) =
                    nb::cast<MetaF64x6>(copy.attr("meta")["stress"]);
            f.meta.get(kEnergy) = nb::cast<double>(copy.attr("meta")["energy"]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
                auto values = molrs::frame_column_f64(*ref, key.block, key.key);
                if (values.size() != n)
                    throw std::invalid_argument("Supply one force per atom");
                std::ranges::copy(values, f.span(key).data());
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
            "Write energy and physical fx, fy, fz on each isolated Frame.")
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
