#include "atomiverse/cpu/planewave/internal/london_sum.h"
#include <limits>

namespace ATV::cpu::pw::internal {

LondonSum::LondonSum(const electronic::LondonD2& model, const Mat3& cell,
                     std::span<const Vec3> positions,
                     std::span<const std::size_t> species)
    : forces_au(positions.size()) {
    if (positions.size() != species.size())
        throw std::invalid_argument("LondonD2: missing atom species");
    const Mat3 inverse = cell.inverse();
    const double cutoff2 = model.cutoff() * model.cutoff();
    const double zero2 = 1e-10 * (cell * Vec3{1, 0, 0}).norm_squared();
    std::array<double, 3> bounds;
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 row{inverse(axis, 0), inverse(axis, 1), inverse(axis, 2)};
        const double bound = model.cutoff() * row.norm();
        if (!std::isfinite(bound) || bound > std::numeric_limits<int>::max() - 2)
            throw std::invalid_argument("LondonD2: invalid image extent");
        bounds[axis] = bound + 16 * std::numeric_limits<AccReal>::epsilon() * (1 + bound);
    }
    for (std::size_t first = 0; first < positions.size(); ++first) {
        for (std::size_t second = first; second < positions.size(); ++second) {
            const auto pair = model.pair(species[first], species[second]);
            if (pair.strength == 0)
                continue;
            const Vec3 delta = positions[second] - positions[first];
            const Vec3 fractional = inverse * delta;
            Vec3 shift;
            std::array<int, 3> lower, upper;
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(fractional[axis]))
                    throw std::invalid_argument("LondonD2: invalid coordinates");
                shift[axis] = std::round(fractional[axis]);
                const double center = shift[axis] - fractional[axis];
                lower[axis] = static_cast<int>(std::ceil(center - bounds[axis]));
                upper[axis] = static_cast<int>(std::floor(center + bounds[axis]));
            }
            const Vec3 offset = delta - cell * shift;
            for (int nx = lower[0]; nx <= upper[0]; ++nx)
                for (int ny = lower[1]; ny <= upper[1]; ++ny)
                    for (int nz = lower[2]; nz <= upper[2]; ++nz) {
                        if (first == second && std::array{nx, ny, nz} <= std::array{0, 0, 0})
                            continue;
                        const Vec3 displacement = offset + cell * Vec3{AccReal(nx), AccReal(ny), AccReal(nz)};
                        const double distance2 = displacement.norm_squared();
                        if (distance2 > cutoff2 || distance2 <= zero2)
                            continue;
                        const double scaled = pair.slope * std::sqrt(distance2);
                        const double tail = scaled >= 60 ? 0 : std::exp(20 - scaled);
                        const double damping = 1 / (1 + tail);
                        const double inverse2 = 1 / distance2;
                        const double attraction = pair.strength * damping * inverse2 * inverse2 * inverse2;
                        const double gradient = attraction * inverse2 * (6 - scaled * tail * damping);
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
