#pragma once

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"
#include <optional>
#include <span>

namespace ATV::cpu::internal {
inline units::PhysicalUnits esp_data_units(const Frame& frame) {
    return units::has_frame_units(frame)
               ? units::PhysicalUnits::from_style(
                     units::frame_profile(frame),
                     units::reduced_reference(frame))
               : units::PhysicalUnits::from_style("electronic");
}

// Unannotated frames use Hartree/e for samples, even though the electronic
// style uses eV for energy. Explicit units take precedence in either case.
inline void esp_to_atomic_potential(std::span<double> values,
                                    const Frame& frame,
                                    const units::PhysicalUnits& source,
                                    std::optional<units::Unit> potential_unit) {
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto atomic_potential =
        units::Unit{native.energy().dimension,
                    units::kHartreeInEv * native.energy().scale, 0}
        / native.charge();
    const units::Conversion potential(
        potential_unit.value_or(units::has_frame_units(frame)
                                    ? source.potential()
                                    : atomic_potential),
        atomic_potential);
    for (auto& value : values)
        value = potential(value);
}
} // namespace ATV::cpu::internal
