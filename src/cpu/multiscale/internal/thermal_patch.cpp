/// @file cpu/multiscale/internal/thermal_patch.cpp
#include "atomiverse/cpu/multiscale/internal/thermal_patch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ATV::cpu::multiscale::internal
{

ThermalPatch thermal_patch(const Frame& frame)
{
    if (frame.box.periodic() != std::array{false, false, false} || !frame.blocks.contains("atoms"))
        throw std::invalid_argument("thermal_patch: supply a complete nonperiodic atoms block");
    const auto& atoms = frame.block("atoms");
    try
    {
        if (frame.meta.get(kNGhost) != 0 || frame.meta.get(kNMax) != atoms.rows() || frame.meta.get(kNLocal) < 0 ||
            frame.meta.get(kNLocal) > atoms.rows())
            throw std::invalid_argument("thermal_patch: supply all atoms on one rank without ghosts");
    }
    catch (const meta_error& error)
    {
        throw std::invalid_argument(std::string("thermal_patch: restore the atom counts: ") + error.what());
    }

    const auto scalar = [&](const auto& key) {
        const auto it = atoms.columns().find(key.key);
        if (it == atoms.columns().end() || it->second.unset() || it->second.cols() != 1 ||
            it->second.dtype() != key.dtype || it->second.wire_id() != key.wire_id ||
            !(it->second.flags() & kColMigrate))
        {
            throw std::invalid_argument("thermal_patch: supply one value per atom with kColMigrate for atoms." +
                                        std::string(key.key));
        }
        return frame.span(key).data();
    };
    const auto* tags = scalar(kAtom_tag);
    const auto* mask = scalar(kAtomThermal);
    const auto* masses = scalar(kAtom_mass);
    const std::array position{scalar(kAtom_x), scalar(kAtom_y), scalar(kAtom_z)};
    const std::array velocity{scalar(kAtom_vx), scalar(kAtom_vy), scalar(kAtom_vz)};

    // Check identities across the whole Frame, including atoms outside the patch.
    std::vector<int> order(frame.nlocal());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](int row) { return tags[row]; });
    ThermalPatch patch{};
    TagInt previous = -1;
    for (int row : order)
    {
        if (tags[row] <= previous)
            throw std::invalid_argument("thermal_patch: supply unique nonnegative atom tags");
        previous = tags[row];
        if (mask[row] == 0)
            continue;
        if (mask[row] != 1)
            throw std::invalid_argument("thermal_patch: set atoms.thermal to 0 outside and 1 inside the patch");
        if (patch.tags.empty())
            patch.mass = masses[row];
        if (!std::isfinite(masses[row]) || masses[row] <= 0 || masses[row] != patch.mass)
            throw std::invalid_argument("thermal_patch: supply equal finite positive masses for members");
        for (int d = 0; d < 3; ++d)
        {
            if (!std::isfinite(position[d][row]) || !std::isfinite(velocity[d][row]))
                throw std::invalid_argument("thermal_patch: supply finite member positions and velocities");
        }
        patch.tags.push_back(tags[row]);
        patch.rows.push_back(row);
        patch.positions.emplace_back(position[0][row], position[1][row], position[2][row]);
        patch.velocities.emplace_back(velocity[0][row], velocity[1][row], velocity[2][row]);
    }
    if (patch.tags.size() < 4)
        throw std::invalid_argument("thermal_patch: select at least four atoms with atoms.thermal = 1");
    return patch;
}

} // namespace ATV::cpu::multiscale::internal
