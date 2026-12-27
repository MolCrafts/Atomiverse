/// @file cpu/observe/internal/lowdin.h
/// @brief Löwdin charges for callers that know the resolved ECP family.
#pragma once

#include <string_view>

#include "atomiverse/cpu/observe/lowdin.h"

namespace ATV::cpu::internal {

std::vector<double> lowdin_charge(const scf::MeanFieldOutputs& outputs,
                                  const Frame& frame, std::string_view ecp);

} // namespace ATV::cpu::internal
