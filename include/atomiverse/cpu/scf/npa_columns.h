#pragma once

#include "atomiverse/core/frame_schema.h"

namespace ATV::cpu::scf {
/// @brief Natural electron population [electrons].
inline constexpr ColKey<AccReal> kNpaPopulation{"atoms", "npa_population",
                                                kDynamicFieldId, ColDType::Acc};
/// @brief Natural atomic charge [Frame charge units].
inline constexpr ColKey<AccReal> kNpaCharge{"atoms", "npa_charge",
                                            kDynamicFieldId, ColDType::Acc};
/// @brief Natural alpha minus beta population [electrons].
inline constexpr ColKey<AccReal> kNpaSpin{"atoms", "npa_spin", kDynamicFieldId,
                                          ColDType::Acc};
} // namespace ATV::cpu::scf
