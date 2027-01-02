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
        .def(
            "set_point_charges",
            [](DFTB2& self, nb::handle positions, nb::handle charges) {
                // Preserve masks on arrays and on individual rows until all entries are known to be present.
                const auto ma = nb::module_::import_("numpy.ma");
                const auto read_real = [&](nb::handle values, auto& out) {
                    const auto array = ma.attr("asarray")(values);
                    if (nb::cast<bool>(ma.attr("is_masked")(array)))
                        throw nb::value_error("DFTB2: point charge positions and charges cannot contain masked values");
                    const auto kind = nb::cast<std::string>(array.attr("dtype").attr("kind"));
                    return (kind == "i" || kind == "u" || kind == "f") && nb::try_cast(array.attr("data"), out);
                };
                std::vector<std::array<ATV::StorageReal, 3>> xyz;
                std::vector<ATV::StorageReal> q;
                if (!read_real(positions, xyz) || !read_real(charges, q))
                    throw nb::type_error("DFTB2: supply real point charge positions (N x 3) and charges (N)");
                self.set_point_charges(std::move(xyz), std::move(q));
            },
            nb::arg("positions"), nb::arg("charges"),
            "Set fixed molecular embedding sites (N x 3 in Å, N in e). Pass two empty sequences to clear.")
        .def_prop_ro("point_charge_positions", &DFTB2::point_charge_positions, "External site positions [Å].")
        .def_prop_ro("point_charges", &DFTB2::point_charges, "External charges [e].")
        .def("last_point_charge_forces", &DFTB2::last_point_charge_forces,
             "Forces on the sites in input order and Frame force units, or an empty list without a force result.")
        .def("set_external_potential", &DFTB2::set_external_potential, nb::arg("potential").none(),
             nb::arg("gradient").none() = nb::none(),
             "Set molecular electron energies [eV] and optional Cartesian gradients [eV/Å] in Frame row order. "
             "Negative values attract electrons. Resample after moving atoms. Forces and stress require gradients. "
             "Pass None to clear both arrays and keep the uniform field.")
        .def_prop_ro("external_potential", &DFTB2::external_potential, "Electron energies [eV] or None.")
        .def_prop_ro("external_potential_gradient", &DFTB2::external_potential_gradient,
                     "Cartesian derivatives [eV/Å] or None.");
}
