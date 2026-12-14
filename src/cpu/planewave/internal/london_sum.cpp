#include "atomiverse/cpu/planewave/internal/london_sum.h"
#include "atomiverse/electronic/internal/london_images.h"
#include <limits>

namespace ATV::cpu::pw::internal {

LondonSum::LondonSum(const electronic::LondonD2& model, const Mat3& cell,
                     std::span<const Vec3> positions,
                     std::span<const std::size_t> species)
    : forces_au(positions.size()) {
    if (positions.size() != species.size())
        throw std::invalid_argument("LondonD2: missing atom species");
    const electronic::internal::LondonImages images(
        cell, model.cutoff(), std::numeric_limits<int>::max() - 2);
    for (std::size_t first = 0; first < positions.size(); ++first) {
        for (std::size_t second = first; second < positions.size(); ++second) {
            const auto pair = model.pair(species[first], species[second]);
            if (pair.strength == 0)
                continue;
            const Vec3 delta = positions[second] - positions[first];
            const Vec3 fractional = images.inverse * delta;
            Vec3 shift;
            std::array<int, 3> lower, upper;
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(fractional[axis]))
                    throw std::invalid_argument("LondonD2: invalid coordinates");
                shift[axis] = std::round(fractional[axis]);
                const double center = shift[axis] - fractional[axis];
                lower[axis] = static_cast<int>(std::ceil(center - images.bounds[axis]));
                upper[axis] = static_cast<int>(std::floor(center + images.bounds[axis]));
            }
            const Vec3 offset = delta - cell * shift;
            for (int nx = lower[0]; nx <= upper[0]; ++nx)
                for (int ny = lower[1]; ny <= upper[1]; ++ny)
                    for (int nz = lower[2]; nz <= upper[2]; ++nz) {
                        if (first == second && std::array{nx, ny, nz} <= std::array{0, 0, 0})
                            continue;
                        const Vec3 displacement = offset + cell * Vec3{AccReal(nx), AccReal(ny), AccReal(nz)};
                        const double distance2 = displacement.norm_squared();
                        if (distance2 > images.cutoff2 || distance2 <= images.zero2)
                            continue;
                        const auto [attraction, gradient] =
                            electronic::internal::london_interaction(pair, distance2);
                        energy_ha -= attraction;
                        for (int axis = 0; axis < 3; ++axis) {
                            const double force = gradient * displacement[axis];
                            if (first != second) {
                                forces_au[first][axis] += force;
                                forces_au[second][axis] -= force;
                            }
                            virial_ha[axis] -= force * displacement[axis];
                        }
                        virial_ha[3] -= gradient * displacement[0] * displacement[1];
                        virial_ha[4] -= gradient * displacement[0] * displacement[2];
                        virial_ha[5] -= gradient * displacement[1] * displacement[2];
                    }
        }
    }
}

} // namespace ATV::cpu::pw::internal
