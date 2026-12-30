/// @brief Four-component Hartree–Fock on molpy Frames.
#pragma once
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/dhf.h"
#include "basis_names.h"
#include "method_entry.h"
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
        "Four-component Dirac–Coulomb HF with s and p shells. Point nuclei include SS|SS by default. "
        "Gaunt or a nonempty nuclear_exponents map disables forces and defaults to omitting SS|SS. "
        "Set with_ssss explicitly to override the default. False omits SS|SS without correction. "
        "nuclear_exponents maps atomic numbers to positive Gaussian exponents in Bohr^-2. "
        "Unlisted elements are point nuclei. residual bounds the occupied–virtual Fock norm in Hartree.")
        .def(
            "__init__",
            [](DHF* self, const std::string& basis, int charge, double tol, int max_iter, Exponents exponents,
               std::optional<double> residual, std::optional<bool> with_ssss) {
                new (self)
                    DHF(basis_from_name(basis), charge, tol, max_iter, std::move(exponents), residual, with_ssss);
            },
            nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1e-10, nb::arg("max_iter") = 80,
            nb::arg("nuclear_exponents") = Exponents{}, nb::arg("residual") = nb::none(),
            nb::arg("with_ssss") = nb::none())
        .def_prop_ro("basis", [](const DHF& self) { return ATV::cpu::scf::basis_set_name(self.basis()); })
        .def_prop_ro("charge", &DHF::charge)
        .def_prop_ro("tol", &DHF::tol)
        .def_prop_ro("max_iter", &DHF::max_iter)
        .def_prop_ro("nuclear_exponents", &DHF::nuclear_exponents)
        .def_prop_ro("with_ssss", &DHF::with_ssss)
        .def_prop_ro("residual", &DHF::residual)
        .def("set_convergence", &DHF::set_convergence, nb::arg("tol"), nb::arg("residual") = nb::none(),
             "Set energy change and orbital residual thresholds in Hartree. The residual defaults to sqrt(tol).")
        .def_prop_ro("gaunt", &DHF::gaunt, "Whether the next solve includes the Gaunt interaction (default False).")
        .def("set_gaunt", &DHF::set_gaunt, nb::arg("enabled"),
             "Toggle instantaneous magnetic direct and exchange terms between solves. The last energy is retained.")
        .def("energy", &DHF::energy, "Last total energy in Hartree.")
        .def("calc_energy", &frame_energy<DHF>, nb::arg("frame"),
             "Solve locally and return the converged EnergyResult. Write energy in Frame units and preserve existing "
             "forces. Raises RuntimeError on nonconvergence.")
        .def("calc_forces", &method_forces<DHF>, nb::arg("frame"),
             "Solve locally for point nuclei and return forces (N,3) in Frame units. Publish energy and forces after "
             "convergence. Gaunt, omitted SS|SS or a nonempty nuclear_exponents map raises RuntimeError.")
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
