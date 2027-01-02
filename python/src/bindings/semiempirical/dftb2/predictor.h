/// @file
/// @brief Charge extrapolation along a trajectory.
#pragma once

#include "../semiempirical.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

inline void bind_dftb2_predictor(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    using ATV::cpu::semiempirical::DFTB2;

    dftb2
        .def("set_predictor", &DFTB2::set_predictor, nb::arg("order") = 3,
             "Extrapolate the starting charges from previous solves (Kolafa "
             "ASPC). Along a trajectory the converged Mulliken charges are a "
             "smooth function of time, so earlier steps predict the next "
             "one. This changes WHERE THE SCC STARTS, never where it "
             "converges: the residual gate is untouched, so the energy is "
             "the same and only the iteration count moves — about 1.5x fewer "
             "under thermal MD. Off by default; a single point has no "
             "history to extrapolate from.")
        .def_prop_ro("predictor_order", &DFTB2::predictor_order, "Order of the armed predictor, or None.")
        .def("reset_predictor", &DFTB2::reset_predictor,
             "Drop the extrapolation history — after a geometry "
             "discontinuity or a restart. History also resets on its own "
             "when the atoms or a parameter of the Hamiltonian change.");
}
