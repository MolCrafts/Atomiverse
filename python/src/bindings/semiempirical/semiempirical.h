/// @file python/src/bindings/semiempirical/semiempirical.h
/// @brief What the bindings of the semiempirical methods share. Every method has a source file of its own here.
#pragma once

#include "../bind_modules.h"
#include "../energy_result.h"
#include "../k_points.h"
#include "../method_entry.h"
#include "../molpy_frame_bridge.h"
#include "../result_array.h"

#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "atomiverse/cpu/frame/internal/frame_evaluation.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"

template <class Class>
void bind_cell_stress(Class& cls)
{
    cls.def(
        "calc_stress",
        [](Class::Type& self, nb::object frame_obj) {
            const ATV::cpu::internal::FrameEvaluation evaluation(self);
            require_no_launcher();
            auto fref = borrow_molpy_frame(std::move(frame_obj));
            auto work = ATV::cpu::from_molpy(*fref);
            std::array<double, 6> stress{};
            {
                nb::gil_scoped_release release;
                stress = self.calc_stress(work);
            }
            publish_energy(work, *fref);
            return stress;
        },
        nb::arg("frame").none(),
        "Write energy, charges and extensive virial in Frame units. "
        "Return intensive stress (xx, yy, zz, xy, xz, yz) in the "
        "Frame pressure unit (eV/A^3 for electronic units). "
        "Shear components are tensor entries at Gamma and on supported k meshes.");
}

/// @brief Convergence, iteration cap and mixing of an SCC method.
template <class Class>
void bind_scc_controls(Class& cls)
{
    using Method = Class::Type;
    cls.def("set_convergence", &Method::set_convergence, nb::arg("tol"),
            "Set the largest accepted change of a charge in one iteration [e].")
        .def("set_max_iter", &Method::set_max_iter, nb::arg("max_iter"),
             "Set the iteration cap. A solve that reaches it raises RuntimeError.")
        .def("set_mixing", &Method::set_mixing, nb::arg("fraction"),
             "Set the share of the output charges in the next input, in (0, 1].")
        .def_prop_ro("tol", &Method::tol, "Largest accepted charge change [e].")
        .def_prop_ro("max_iter", &Method::max_iter, "Iteration cap.")
        .def_prop_ro("mix_beta", &Method::mix_beta, "Mixing fraction.");
}

template <class Class>
void bind_last_bond_orders(Class& cls)
{
    using Method = Class::Type;
    cls.def(
        "last_bond_orders",
        [](const Method& self) {
            const auto orders = self.last_bond_orders();
            const auto n = orders.empty() ? 0 : self.last_charges().size();
            return to_matrix_array(orders, n, n);
        },
        "Dimensionless Wiberg bond orders in Frame order. Returns a symmetric (N, N) copy with zero diagonal, "
        "or an empty (0, 0) array when no converged result is available.");
}

// bind_semiempirical calls these in this order: a type is bound before the first default argument that holds one.
void bind_semiempirical_types(nb::module_& m);
void bind_gfn0(nb::module_& m);
void bind_gfn1(nb::module_& m);
void bind_gfn2(nb::module_& m);
void bind_ipea(nb::module_& m);
void bind_nddo(nb::module_& m);
void bind_dftb0(nb::module_& m);
void bind_dftb2(nb::module_& m);
void bind_dftb3(nb::module_& m);
#ifdef ATV_HAS_POTENTIALS
void bind_semiempirical_oniom(nb::module_& m);
#endif
