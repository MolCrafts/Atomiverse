/// @file
/// @brief Register DFTB2 methods in Python attribute order.
#pragma once

#include "corrections.h"
#include "environment.h"
#include "periodic.h"
#include "predictor.h"
#include "response.h"
#include "results.h"
#include "spin.h"

inline void bind_dftb2_methods(nb::class_<ATV::cpu::semiempirical::DFTB2>& dftb2)
{
    bind_dftb2_corrections(dftb2);
    bind_dftb2_spin(dftb2);
    bind_dftb2_k_points(dftb2);
    bind_dftb2_solvation(dftb2);
    bind_dftb2_bands(dftb2);
    bind_dftb2_dispersion(dftb2);
    bind_dftb2_fields(dftb2);
    bind_dftb2_ewald(dftb2);
    bind_dftb2_predictor(dftb2);
    bind_dftb2_response(dftb2);
    bind_dftb2_results(dftb2);
}
