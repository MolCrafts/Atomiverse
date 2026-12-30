/// @file cpu/frame/point_dipole.h
/// @brief Optional Cartesian point moments and their angular force outputs.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/column.h"
#include <array>

namespace ATV::cpu
{
/// @brief Laboratory-frame permanent moments, in charge times length.
inline constexpr std::array kPointMoments = {ColKey<StorageReal>{"atoms", "mux", kDynamicFieldId, ColDType::Storage},
                                             ColKey<StorageReal>{"atoms", "muy", kDynamicFieldId, ColDType::Storage},
                                             ColKey<StorageReal>{"atoms", "muz", kDynamicFieldId, ColDType::Storage}};
/// @brief Torque about each point site, in energy units.
inline constexpr std::array kPointTorques = {ColKey<AccReal>{"atoms", "tqx", kDynamicFieldId, ColDType::Acc},
                                             ColKey<AccReal>{"atoms", "tqy", kDynamicFieldId, ColDType::Acc},
                                             ColKey<AccReal>{"atoms", "tqz", kDynamicFieldId, ColDType::Acc}};
/// @brief Scalar fields that follow atom rows and cross the exchange boundary.
inline constexpr ColumnSpec kMomentColumn{ColDType::Storage, 1, ColGroup::Core, 0, kColState | kColWriteBack,
                                          kDynamicFieldId};
inline constexpr ColumnSpec kTorqueColumn{ColDType::Acc,  1, ColGroup::Core, 0, kColState | kColWriteBack,
                                          kDynamicFieldId};
} // namespace ATV::cpu
