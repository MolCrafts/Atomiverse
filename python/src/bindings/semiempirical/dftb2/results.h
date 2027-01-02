/// @file
/// @brief Energy terms, stress and atomic populations from the last evaluation.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_results(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("last_e_band", &DFTB2::last_e_band,
             "Band-structure energy sum(w_k n_ki eps_ki). This and the other "
             "last_e_* terms use the units of last_energy().")
        .def("last_e_scc", &DFTB2::last_e_scc, "Second-order charge-fluctuation energy.")
        .def("last_e_rep", &DFTB2::last_e_rep,
             "Pair repulsive energy. Without +U, the electronic energy is "
             "d.last_internal_energy() - d.last_e_rep() - d.last_e_disp().")
        .def("last_e_u", &DFTB2::last_e_u, "FLL or equal-filling correction in the units of last_energy().")
        .def("last_e_disp", &DFTB2::last_e_disp, "D3(BJ) energy including optional ATM; 0 without a correction.")
        .def("last_stress", &DFTB2::last_stress,
             "Intensive cell stress of the last evaluation as returned by "
             "calc_stress(frame). Zero when stress was not requested.")
        .def(
            "electrostatic_potential",
            [](const DFTB2& self, const std::vector<std::array<nb::object, 3>>& positions) {
                // NumPy complex scalars can silently lose their imaginary part on conversion to double.
                std::vector<std::array<double, 3>> points(positions.size());
                for (std::size_t i = 0; i < positions.size(); ++i)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        const auto& value = positions[i][axis];
                        if ((nb::hasattr(value, "dtype") && value.attr("dtype").attr("kind").equal(nb::str("c"))) ||
                            !nb::try_cast(value, points[i][axis]))
                            throw nb::type_error("DFTB2: supply real Cartesian coordinates [Å]");
                    }
                }
                return to_vector_array(self.electrostatic_potential(points));
            },
            nb::arg("positions"),
            "Potential [Hartree/e] at Cartesian points [Å, shape (n, 3)] after a converged cluster calculation. "
            "Electron sign (negative near a cation), zero at infinity. Use finite real points away from nuclei.")
        .def(
            "last_cm5_charges", [](const DFTB2& self) { return to_vector_array(self.last_cm5_charges()); },
            "Net molecular CM5 charges [e] in Frame order, negative for electron excess. "
            "Each call returns a fresh float64 array, empty for lattices or without a valid result. "
            "last_charges() and the Frame retain Mulliken charges.")
        .def("last_mulliken_spin", &DFTB2::last_mulliken_spin,
             "Per-atom Mulliken spin population m = N_alpha - N_beta [e].");
}
