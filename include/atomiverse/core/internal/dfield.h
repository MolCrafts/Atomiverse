#pragma once

#include "atomiverse/core/units.h"

namespace ATV::internal {
struct DfieldSample {
    double pz, ez, reported_ez, energy;
};

// Prepare the field in forces per charge. Only the reported Maxwell field
// is converted back to the run's field units.
struct DisplacementField {
    double x, y, z, input_z, scale, four_pi_k;
    bool require_volume;

    DisplacementField(const units::UnitSystem& units, double dx, double dy,
                      double dz, bool feedback)
        : x(units.electric_field(dx)), y(units.electric_field(dy)),
          z(units.electric_field(dz)), input_z(dz),
          scale(units.electric_field.scale()),
          four_pi_k(4.0 * units::pi * units.coulomb_constant()),
          require_volume(feedback) {
        // Both styles use e, Å and V/Å. Convert the screening coefficient
        // once with the same field scale as D to avoid compounding rounding
        // in the squared enthalpy through separate energy and charge units.
        if (units.style == units::Style::real
            || units.style == units::Style::metal)
            four_pi_k = 4.0 * units::pi * units::coulomb_si
                        * units::elementary_charge_si * 1.e10 * scale
                        / units.dielectric;
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        DfieldSample evaluate(double mx, double my, double mz,
                              double volume) const {
        const double pz = volume > 0 ? mz / volume : 0;
        const double ez = require_volume ? z - four_pi_k * pz : z;
        // Constant-D enthalpy along z gives -dU/dz_i = q_i E_z.
        const double axial =
            require_volume ? volume * (ez * ez) / (2 * four_pi_k) : -z * mz;
        return {pz, ez, require_volume ? ez / scale : input_z,
                axial - (x * mx + y * my)};
    }
};
} // namespace ATV::internal
