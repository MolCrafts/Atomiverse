/// @file src/cpu/semiempirical/nddo_solver_results.h
/// @brief Storage for the result channels of one NDDO solve.
#pragma once

#include <cstddef>

#include "atomiverse/semiempirical/nddo_result.h"

namespace ATV::cpu::semiempirical::internal
{

void reserve_nddo_results(ATV::semiempirical::NDDOResult& result, std::size_t atoms, std::size_t orbitals,
                          bool unrestricted);

} // namespace ATV::cpu::semiempirical::internal
