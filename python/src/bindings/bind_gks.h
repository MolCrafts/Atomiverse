#pragma once

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/scf/gks.h"
#include "basis_names.h"
#include "molpy_frame_bridge.h"
#include "owned_buffer.h"
#include "xc_names.h"
#include <nanobind/stl/optional.h>

inline void bind_gks(nb::module_& m)
{
    using ATV::cpu::scf::GKS;
    using Matrix = ATV::cpu::linalg::CplxMatrix;
    using Input = nb::ndarray<nb::numpy, const std::complex<double>, nb::c_contig, nb::ndim<2>>;
    using Output = nb::ndarray<nb::numpy, std::complex<double>, nb::c_contig, nb::ndim<2>>;
    const auto lsda = xc_name(ATV::cpu::xc::XCType::LSDA);
    auto cls =
        nb::class_<GKS, ATV::cpu::DriverNode>(m, "GKS",
                                              "Noncollinear molecular DFT on the Fine grid. Use xc='LSDA' (Slater + "
                                              "VWN5) or xc='PBE' (multi-collinear, default 770 spin samples).");
    cls.def(
           "__init__",
           [](GKS* self, const std::string& basis, int charge, double tol, int max_iter, const std::string& xc,
              std::optional<int> spin_samples) {
               ATV::cpu::xc::XCType functional{};
               try
               {
                   functional = xc_from_name(xc);
               }
               catch (const std::invalid_argument&)
               {
                   throw std::invalid_argument("GKS: unknown functional '" + xc + "'. Choose LSDA or PBE.");
               }
               new (self) GKS(basis_from_name(basis), charge, tol, max_iter, functional, spin_samples);
           },
           nb::arg("basis"), nb::arg("charge") = 0, nb::arg("tol") = 1e-11, nb::arg("max_iter") = 200, nb::kw_only(),
           nb::arg("xc") = lsda, nb::arg("spin_samples") = nb::none())
        .def_prop_ro("xc", [](const GKS& self) { return xc_name(self.xc()); })
        .def_prop_ro("spin_samples", &GKS::spin_samples, "Full Lebedev spin count for PBE or None for LSDA.")
        .def_prop_ro("basis", [](const GKS& self) { return ATV::cpu::scf::basis_set_name(self.basis()); })
        .def_prop_ro("charge", &GKS::charge)
        .def_prop_ro("tol", &GKS::tol)
        .def_prop_ro("max_iter", &GKS::max_iter)
        .def_prop_ro("exc_ha", &GKS::exc_ha, "Exchange-correlation energy in Hartree.")
        .def(
            "set_initial_density",
            [](GKS& self, const Input& p) {
                Matrix density({p.shape(0), p.shape(1)});
                std::copy_n(p.data(), p.size(), density.data());
                self.set_initial_density(density);
            },
            nb::arg("density"), "Copy a Hermitian AO density in alpha then beta order.")
        .def(
            "calc_fixed_energy",
            [](GKS& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const nb::gil_scoped_release release;
                return self.calc_fixed_energy(work);
            },
            nb::arg("frame"), "Return the total energy in Hartree at the seed without changing the Frame.")
        .def(
            "calc_energy",
            [](GKS& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                const auto result = [&] {
                    const nb::gil_scoped_release release;
                    return self.calc_energy(work);
                }();
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"), "Run SCF and return EnergyResult. Analytic forces are unavailable.");
    const auto matrix = [&](const char* name, auto accessor, const char* doc) {
        cls.def_prop_ro(
            name,
            [accessor](const GKS& self) {
                const auto& a = (self.*accessor)();
                return to_owned_array<Output>(std::span(a.data(), a.size()), {a.shape()[0], a.shape()[1]});
            },
            nb::rv_policy::move, doc);
    };
    matrix("density", &GKS::density, "Evaluated spinor density in blocked AO order.");
    matrix("vxc", &GKS::vxc, "Exchange-correlation potential in Hartree.");
    matrix("veff", &GKS::veff, "Coulomb plus exchange-correlation potential in Hartree.");
}
