/// @brief Four-component Hartree–Fock on molpy Frames.
#pragma once
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/dhf.h"
#include "basis_names.h"
#include "molpy_frame_bridge.h"
#include "owned_buffer.h"
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

inline void bind_dhf(nb::module_& m)
{
    using ATV::cpu::scf::DHF;
    using Exponents = std::map<int, double>;
    nb::class_<DHF, ATV::cpu::DriverNode>(
        m, "DHF",
        "Four-component Dirac–Coulomb HF with s and p shells. Set with_ssss=False to omit SS|SS without correction. "
        "nuclear_exponents maps atomic numbers to positive Gaussian exponents in Bohr^-2. "
        "Unlisted elements are point nuclei. residual optionally bounds the occupied–virtual Fock norm in Hartree.")
        .def(
            "__init__",
            [](DHF* self, const std::string& basis, int charge, double tol, int max_iter, Exponents exponents,
               std::optional<double> residual, bool with_ssss) {
                new (self)
                    DHF(basis_from_name(basis), charge, tol, max_iter, std::move(exponents), residual, with_ssss);
            },
            nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1e-10, nb::arg("max_iter") = 80,
            nb::arg("nuclear_exponents") = Exponents{}, nb::arg("residual") = nb::none(), nb::arg("with_ssss") = true)
        .def_prop_ro("basis", [](const DHF& self) { return ATV::cpu::scf::basis_set_name(self.basis()); })
        .def_prop_ro("charge", &DHF::charge)
        .def_prop_ro("tol", &DHF::tol)
        .def_prop_ro("max_iter", &DHF::max_iter)
        .def_prop_ro("nuclear_exponents", &DHF::nuclear_exponents)
        .def_prop_ro("with_ssss", &DHF::with_ssss)
        .def_prop_ro("residual", &DHF::residual)
        .def_prop_ro("gaunt", &DHF::gaunt, "Whether the next solve includes the Gaunt interaction (default False).")
        .def("set_gaunt", &DHF::set_gaunt, nb::arg("enabled"),
             "Toggle instantaneous magnetic direct and exchange terms between solves. The last energy is retained.")
        .def("energy", &DHF::energy, "Last total energy in Hartree.")
        .def(
            "calc_energy",
            [](DHF& self, nb::handle frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                nb::gil_scoped_release release;
                auto result = self.calc_energy(work);
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"),
            "Return the converged EnergyResult and write total energy in Frame units. Raises RuntimeError on "
            "nonconvergence.")
        .def(
            "nuclear_attraction",
            [](const DHF& self, nb::handle frame) {
                auto ref = borrow_molpy_frame(frame);
                const auto work = ATV::cpu::from_molpy(*ref);
                auto [v, w] = [&] {
                    nb::gil_scoped_release release;
                    return self.nuclear_attraction(work);
                }();
                using Scalar = std::complex<double>;
                using Array = nb::ndarray<nb::numpy, Scalar, nb::ndim<2>, nb::c_contig>;
                const auto copy = [](const ATV::cpu::linalg::CplxMatrix& a) {
                    return to_owned_array<Array>(std::span<const Scalar>(a.data(), a.size()), {a.shape(0), a.shape(1)});
                };
                return nb::make_tuple(copy(v), copy(w));
            },
            nb::arg("frame"),
            "Return independent complex V (Hartree) and raw W (Hartree/Bohr^2) in normalized j-spinor order without "
            "SCF.");
}
