/// @file
/// @brief Implicit solvent, dispersion and external potentials.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_solvation(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_solvation", &DFTB2::set_solvation, nb::arg("solvent").none(),
             "Couple GBSA to the molecular SCC loop. None restores vacuum.")
        .def_prop_ro("solvation", &DFTB2::solvation, nb::rv_policy::copy, "GBSA parameters or None.")
        .def("last_e_gb", &DFTB2::last_e_gb, "Electrostatic reaction energy in Frame energy units.")
        .def("last_e_surface", &DFTB2::last_e_surface, "Cavity surface energy in Frame energy units.");
}

inline void bind_dftb2_dispersion(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;
    using ATV::cpu::semiempirical::DftbD4;

    dftb2
        .def(
            "set_dispersion", [](DFTB2& self, DftbD4 d4) { self.set_dispersion(d4); }, nb::arg("d4"),
            "Replace any previous correction with molecular D4(BJ). Read resolved parameters from dispersion.")
        .def("set_dispersion", &DFTB2::set_dispersion, nb::arg("d3").none(),
             "Add the DFT-D3(BJ) correction with the given DftbD3 parameters; None removes it.")
        .def_prop_ro("dispersion", &DFTB2::dispersion, nb::rv_policy::copy, "DftbD3 or DftbD4 parameters, or None.");
}

inline void bind_dftb2_fields(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_electric_field", &DFTB2::set_electric_field, nb::arg("vector"),
             "Apply a uniform field [V/Å] during cluster SCC. The potential is zero at the Cartesian origin. "
             "Pass (0, 0, 0) to turn it off.")
        .def_prop_ro("electric_field", &DFTB2::electric_field, "Cartesian electric field [V/Å].")
        .def("set_external_potential", &DFTB2::set_external_potential, nb::arg("potential").none(),
             nb::arg("gradient").none() = nb::none(),
             "Set molecular electron energies [eV] and optional Cartesian gradients [eV/Å] in Frame row order. "
             "Negative values attract electrons. Resample after moving atoms. Forces and stress require gradients. "
             "Pass None to clear both arrays and keep the uniform field.")
        .def_prop_ro("external_potential", &DFTB2::external_potential, "Electron energies [eV] or None.")
        .def_prop_ro("external_potential_gradient", &DFTB2::external_potential_gradient,
                     "Cartesian derivatives [eV/Å] or None.");
}
