#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/cpu/units/frame.h"

#include <array>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::pw::internal {

class Derivatives {
  public:
    enum Request { forces, stress, both };

    template <class Method>
    static std::array<double, 6> evaluate(Method& method, Frame& frame,
                                          Request request) {
        auto evaluate_native = [&](Frame& native) {
            return publish(method, native, request);
        };
        auto sigma =
            units::needs_conversion(frame, "electronic")
                ? units::evaluate_in(frame, "electronic", evaluate_native)
                : evaluate_native(frame);
        if (request != forces && units::has_frame_units(frame)) {
            const auto source = units::PhysicalUnits::from_style(
                units::frame_profile(frame), units::reduced_reference(frame));
            const auto native = units::PhysicalUnits::from_style("electronic");
            const units::Conversion pressure(native.pressure(),
                                             source.pressure());
            for (auto& value : sigma)
                value = pressure(value);
        }
        return sigma;
    }

  private:
    template <class Method>
    static std::array<double, 6> publish(Method& method, Frame& native,
                                         Request request) {
        const bool want_forces = request != Derivatives::stress;
        const bool want_stress = request != Derivatives::forces;
        std::array<double, 6> sigma{};
        std::vector<std::array<double, 3>> values;
        method.evaluate_(native, want_forces ? &values : nullptr,
                         want_stress ? &sigma : nullptr);
        if (want_forces) {
            if (values.size() != static_cast<std::size_t>(native.nlocal()))
                throw std::runtime_error("PW: force count mismatch");
            auto fx = native.span(kAtom_fx);
            auto fy = native.span(kAtom_fy);
            auto fz = native.span(kAtom_fz);
            for (std::size_t atom = 0; atom < values.size(); ++atom) {
                fx[atom] = static_cast<AccReal>(values[atom][0]);
                fy[atom] = static_cast<AccReal>(values[atom][1]);
                fz[atom] = static_cast<AccReal>(values[atom][2]);
            }
        }
        native.meta.get(kEnergy) =
            method.last_result().energy * rounded_units::rydberg_to_ev;
        if (want_stress) {
            auto& virial = native.meta.get(kStress);
            const double volume = native.box.volume();
            for (std::size_t axis = 0; axis < sigma.size(); ++axis)
                virial[axis] = sigma[axis] * volume;
        }
        return sigma;
    }
};

} // namespace ATV::cpu::pw::internal
