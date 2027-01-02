/// @file
/// @brief TD-DFTB channels, results and the Casida calculation.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_td_dftb_types(nb::module_& m)
{
    using ATV::cpu::semiempirical::TdDftbChannel;
    using ATV::cpu::semiempirical::TdDftbResult;

    nb::class_<TdDftbResult>(m, "TdDftbResult", "Vertical excitations in eV. Matrices are flat row-major lists.")
        .def_ro("energy_ev", &TdDftbResult::energy_ev)
        .def_ro("oscillator_strength", &TdDftbResult::oscillator_strength)
        .def_ro("transition_dipole", &TdDftbResult::transition_dipole)
        .def_ro("ks_gap_ev", &TdDftbResult::ks_gap_ev)
        .def_ro("pair_occ", &TdDftbResult::pair_occ)
        .def_ro("pair_virt", &TdDftbResult::pair_virt)
        .def_ro("transition_charge", &TdDftbResult::transition_charge)
        .def_ro("casida_ev2", &TdDftbResult::casida_ev2)
        .def_ro("bloch_transition_charge", &TdDftbResult::bloch_transition_charge, "Mesh charges [e], pair by atom.")
        .def_ro("bloch_casida_ev2", &TdDftbResult::bloch_casida_ev2, "Hermitian mesh response [eV²], pair by pair.")
        .def_ro("pair_k_frac", &TdDftbResult::pair_k_frac, "Three fractional k coordinates per mesh pair.")
        .def_ro("pair_k_weight", &TdDftbResult::pair_k_weight, "Unfolded point weight per mesh pair.")
        .def_ro("n_pair", &TdDftbResult::n_pair)
        .def_ro("n_atoms", &TdDftbResult::n_atoms)
        .def_ro("channel", &TdDftbResult::channel)
        .def_ro("coupling_scale", &TdDftbResult::coupling_scale);
}

inline void bind_dftb2_response(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;
    using ATV::cpu::semiempirical::TdDftbChannel;

    dftb2.def(
        "charge_derivatives",
        [](const DFTB2& self, const std::optional<std::vector<int>>& atoms) {
            std::vector<double> values;
            {
                nb::gil_scoped_release release;
                values = self.charge_derivatives(atoms);
            }
            using Tensor = nb::ndarray<nb::numpy, double, nb::ndim<3>>;
            const auto n = self.last_charges().size();
            return to_owned_array<Tensor, double>(values, {atoms ? atoms->size() : n, 3, n});
        },
        nb::arg("atoms").none() = nb::none(),
        "Molecular Mulliken response [e/Å] for closed-shell atomic SCC at 0 K. Negative for electron gain. "
        "Axes are displaced atom "
        "(distinct zero-based rows in selection order, default all), x/y/z and charge atom.");
    dftb2.def(
        "td_casida",
        [](const DFTB2& self, nb::object frame_obj, int n_states, TdDftbChannel channel, int n_occ_window,
           int n_virt_window, double coupling_scale) {
            require_no_launcher();
            auto fref = borrow_molpy_frame(std::move(frame_obj));
            auto work = ATV::cpu::from_molpy(*fref);
            nb::gil_scoped_release release;
            return self.td_casida(work, n_states, channel, n_occ_window, n_virt_window, coupling_scale);
        },
        nb::arg("frame"), nb::arg("n_states"), nb::arg("channel") = TdDftbChannel::singlet, nb::arg("n_occ_window") = 0,
        nb::arg("n_virt_window") = 0, nb::arg("coupling_scale") = 1.0,
        "Return the lowest closed-shell mio vertical excitations [eV] without "
        "writing to frame. Geometry uses Frame units (Å if unspecified). "
        "On insulating meshes only the Bloch arrays carry charges and response. Length-form optics are empty. "
        "Windows count frontier orbitals per k (0 means all, "
        "512 pairs maximum). Scale 0 gives bare gaps. Triplets require "
        "the constants of set_spin. A zero or negative squared excitation energy raises RuntimeError.");
}
