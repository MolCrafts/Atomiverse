/// @file
/// @brief Full-mesh periodic Hartree–Fock drivers.
#pragma once
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "basis_names.h"
#include "force_array.h"
#include "k_points.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"
#include "scf_headers.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

template <class Method>
void bind_kpoint_operations(nb::class_<Method>& cls)
{
    cls.def("set_k_points", &Method::set_k_points, nb::arg("mesh"),
            "Set the complete Monkhorst-Pack mesh with time_reversal=False. "
            "An invalid or oversized mesh raises ValueError. Only valid changes clear the last solve.")
        .def_prop_ro("k_points", &Method::k_points)
        .def("set_fft_mesh", &Method::set_fft_mesh, nb::arg("mesh"),
             "Fix positive odd FFT dimensions along x, y and z. "
             "An invalid or oversized mesh raises ValueError. Only valid changes clear the last solve.")
        .def_prop_ro("fft_mesh", &Method::fft_mesh)
        .def_prop_ro("basis",
                     [](const Method& self) { return std::string(ATV::cpu::scf::basis_set_name(self.basis())); })
        .def("converged", [](const Method& self) { return self.converged(); })
        .def("iterations", &Method::iterations)
        .def("energy", &Method::energy, "Last total energy per cell [Ha].")
        .def_prop_ro("charge", &Method::charge)
        .def_prop_ro("tol", &Method::tol)
        .def_prop_ro("max_iter", &Method::max_iter)
        .def(
            "calc_energy",
            [](Method& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = [&] {
                    nb::gil_scoped_release release;
                    return self.calc_energy(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"), "Return the cell energy [Ha] and convergence record. Leave forces unchanged.")
        .def(
            "calc_stress",
            [](Method& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = [&] {
                    nb::gil_scoped_release release;
                    return self.calc_stress(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return to_vector_array(result);
            },
            nb::arg("frame"),
            "Return mechanical stress (xx, yy, zz, xy, xz, yz) in Frame pressure units. "
            "Hold fractional positions, reduced k points and FFT dimensions fixed. "
            "Requires converged integer filling. Overwrite energy and extensive stress, preserving forces.")
        .def(
            "calc_forces",
            [](Method& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = [&] {
                    nb::gil_scoped_release release;
                    return self.calc_forces(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return to_force_array({result.forces.data(), result.forces.size()});
            },
            nb::arg("frame"),
            "Return fixed-cell forces [eV/Å] for integer filling. Write energy and forces in Frame units.");
}

inline void bind_kpoint_hf(nb::module_& m)
{
    using namespace ATV::cpu::scf;
    bind_monkhorst_pack(m);
    nb::class_<KRHF> r(m, "KRHF", "Restricted periodic HF on a full mesh. Forces and stress require sigma_ha=0.");
    r.def(
         "__init__",
         [](KRHF* self, const std::string& basis, int charge, double tol, int max_iter, double sigma) {
             new (self) KRHF(basis_from_name(basis), charge, tol, max_iter, sigma);
         },
         nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1e-9, nb::arg("max_iter") = 40,
         nb::arg("sigma_ha") = 0.)
        .def_prop_ro("sigma_ha", &KRHF::sigma_ha)
        .def_prop_ro("occupations", &KRHF::occupations)
        .def_prop_ro("free_energy", &KRHF::free_energy);
    bind_kpoint_operations(r);
    nb::class_<KUHF> u(m, "KUHF", "Unrestricted periodic HF with alpha and beta counts summed over the mesh.");
    u.def(
         "__init__",
         [](KUHF* self, const std::string& basis, int na, int nbeta, int charge, double tol, int max_iter) {
             new (self) KUHF(basis_from_name(basis), na, nbeta, charge, tol, max_iter);
         },
         nb::arg("basis"), nb::arg("n_alpha"), nb::arg("n_beta"), nb::arg("charge") = 0, nb::arg("tol") = 1e-9,
         nb::arg("max_iter") = 40)
        .def_prop_ro("n_alpha", &KUHF::n_alpha)
        .def_prop_ro("n_beta", &KUHF::n_beta);
    bind_kpoint_operations(u);
}
