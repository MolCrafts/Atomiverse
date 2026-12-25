#pragma once

#include <memory>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cuda {
/// @brief Immutable snapshot of a standalone Cartesian HF population analysis.
struct LowdinOutputs {
    std::vector<double> charge; ///< Atomic charges [e].
    std::vector<double> spin;   ///< Atomic spin populations [electrons].
};

/// @brief Read normalized Löwdin charges from a standalone HF result.
/// @param outputs Snapshot from result_handle() after with_lowdin().
/// @param frame Original geometry and charge unit.
/// @return Atomic charges in Frame units.
std::vector<double>
lowdin_charge(const std::shared_ptr<const LowdinOutputs>& outputs,
              const cpu::Frame& frame);

/// @brief Read normalized Löwdin alpha minus beta populations.
/// @param outputs Snapshot from result_handle() after with_lowdin().
/// @param frame Original geometry.
/// @return Atomic spin populations [electrons].
std::vector<double>
lowdin_spin(const std::shared_ptr<const LowdinOutputs>& outputs,
            const cpu::Frame& frame);
} // namespace ATV::cuda
