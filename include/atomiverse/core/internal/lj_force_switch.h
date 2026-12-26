#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/lj_type_table.h"

namespace ATV::internal {

/// GROMACS force-switch polynomial of one type pair, summed over the r⁻¹²
/// and r⁻⁶ terms (all zero: no LJ site). Between the switch radius r₁ and the
/// pair cutoff the force gains A (r − r₁)² + B (r − r₁)³; the energy gains the
/// matching integral, and `energy_offset` makes it vanish at the cutoff.
struct LJForceSwitch {
    /// −C of GROMACS, added everywhere inside the cutoff [eV].
    double energy_offset = 0;
    double quadratic_force = 0; ///< A [eV/Å³].
    double cubic_force = 0;     ///< B [eV/Å⁴].

    static double checked_inner(double inner) {
        if (!std::isfinite(inner) || inner < 0)
            throw std::invalid_argument("PairLJCutCoulLong: force-switch "
                                        "radius must be finite and >= 0");
        return inner;
    }

    // Resolve in double before narrowing to the backend's storage precision.
    template <class Row>
    static void build(const LJTypeTable& table, double inner,
                      std::vector<Row>& rows) {
        rows.clear();
        if (inner == 0)
            return;
        rows.reserve(table.pairs().size());
        for (const auto& pair : table.pairs())
            rows.emplace_back(LJForceSwitch(pair, inner));
    }

    // GROMACS 2025.2, Non-bonded interactions, eqs. 163–164.
    // Resolve once per active row, after mixing and explicit overrides.
    LJForceSwitch(const LJPairCoeff& row, double r1) {
        if (row.epsilon == 0 || row.cut_lj <= 0)
            return;
        const double rc = row.cut_lj, w = rc - r1;
        if (!(w > 0))
            throw std::invalid_argument(
                "PairLJCutCoulLong: force-switch radius must lie "
                "below every active LJ cutoff");
        for (const int p : {12, 6}) {
            const double c = p == 12 ? row.lj3 : -row.lj4;
            const double at_cut = c / std::pow(rc, p);
            const double a =
                -p * at_cut * ((p + 4) * rc - (p + 1) * r1) / (rc * rc * w * w);
            const double b = p * at_cut * ((p + 3) * rc - (p + 1) * r1)
                             / (rc * rc * w * w * w);
            quadratic_force += a;
            cubic_force += b;
            energy_offset += -at_cut + w * w * w * (a / 3 + b * w / 4);
        }
    }
};

} // namespace ATV::internal
