/// @file cpu/planewave/internal/periodic_d2.cpp
/// @brief Host periodic Grimme D2 (see the header and core/planewave/
///        internal/d2.h for the oracle and the kernel).

#include "atomiverse/cpu/planewave/internal/periodic_d2.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/planewave/rounded_units.h"

namespace ATV::cpu::pw::internal {

D2Species::D2Species(const Frame& frame, const ATV::pw::D2& model) {
    FrameSpecies index(frame);
    species = std::move(index.species);
    count = int(index.elements.size());
    std::vector<dispersion::D2Element> elements;
    for (const int z : index.elements) {
        const auto entry = model.elements.find(z);
        elements.push_back(entry != model.elements.end()
                               ? entry->second
                               : dispersion::d2_element(z));
    }
    int scale_exponent;
    const double scale = std::frexp(model.scale, &scale_exponent);
    pairs.resize(std::size_t(count) * count);
    for (int left = 0; left < count; ++left)
        for (int right = 0; right < count; ++right) {
            const auto& a = elements[left];
            const auto& b = elements[right];
            // Keep the geometric mean normalized until scaling, even
            // when both C6 inputs are subnormal. Split off an even
            // power of two before taking the square root.
            int ea, eb;
            const double fa = std::frexp(a.c6_ry_bohr6, &ea);
            const double fb = std::frexp(b.c6_ry_bohr6, &eb);
            const int sum = ea + eb;
            const double fraction = std::sqrt(std::ldexp(fa * fb, sum % 2));
            const double c6 =
                std::ldexp(scale * fraction * rounded_units::rydberg_to_hartree,
                           scale_exponent + sum / 2);
            const double radius = a.radius_bohr + b.radius_bohr;
            if (!std::isfinite(c6) || (c6 == 0 && scale && fraction)
                || !std::isfinite(radius))
                throw std::invalid_argument(
                    "D2: unrepresentable pair coefficient or radius");
            pairs[left * count + right] = {c6, radius};
        }
}

DispersionTerm periodic_d2(const Frame& frame, const ATV::pw::D2& model) {
    const int count = frame.nlocal();
    const D2Species tables(frame, model);
    const DispersionGeometry geometry(frame, model.cutoff_bohr, 0);
    const double cutoff2 = model.cutoff_bohr * model.cutoff_bohr;
    const auto& positions = geometry.positions;
    const auto& shifts = geometry.shifts;
    DispersionTerm term;
    term.forces_ha_bohr.assign(count, {0, 0, 0});
    constexpr int row[] = {0, 1, 2, 0, 0, 1}, col[] = {0, 1, 2, 1, 2, 2};
    for (int left = 0; left < count; ++left)
        for (int right = left; right < count; ++right) {
            const auto& pair = tables.pairs[tables.species[left] * tables.count
                                            + tables.species[right]];
            if (pair.c6 == 0)
                continue;
            const Vec3 offset = positions[right] - positions[left];
            double force[3] = {0, 0, 0}, virial[6] = {0, 0, 0, 0, 0, 0};
            // Self pairs: the positive half of the odd, centred grid.
            for (auto image = left == right ? shifts.size() / 2 + 1 : 0;
                 image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > cutoff2)
                    continue;
                if (squared == 0)
                    throw std::invalid_argument("PW D2: coincident atoms");
                const auto kernel = ATV::pw::internal::d2::pair(pair, squared);
                term.energy_ha += kernel.energy;
                // radial = 2 ∂E/∂r²: +radial·d on left, −radial·d on right,
                // −radial·d⊗d on the virial.
                const double radial = 2 * kernel.derivative;
                for (int axis = 0; axis < 3; ++axis)
                    force[axis] += radial * delta[axis];
                for (int lane = 0; lane < 6; ++lane)
                    virial[lane] -=
                        radial * delta[row[lane]] * delta[col[lane]];
            }
            if (left != right)
                for (int axis = 0; axis < 3; ++axis) {
                    term.forces_ha_bohr[left][axis] += force[axis];
                    term.forces_ha_bohr[right][axis] -= force[axis];
                }
            for (int lane = 0; lane < 6; ++lane)
                term.virial_ha[lane] += virial[lane];
        }
    return term;
}

} // namespace ATV::cpu::pw::internal
