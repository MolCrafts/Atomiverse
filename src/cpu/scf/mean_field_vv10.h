/// @file src/cpu/scf/mean_field_vv10.h
/// @brief The refusal shared by the entries of `MeanFieldMethod` that have no VV10 term.
#pragma once

#include <stdexcept>
#include <string>

namespace ATV::cpu::scf
{

/// @brief Refuse a combination that would drop the VV10 term or its derivative.
[[noreturn]] inline void refuse_with_vv10(const char* other)
{
    throw std::invalid_argument(std::string("MeanFieldMethod: VV10 supports the standalone ground-state energy only, "
                                            "not ") +
                                other);
}

} // namespace ATV::cpu::scf
