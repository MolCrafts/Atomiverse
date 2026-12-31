#include "atomiverse/cpu/potentials/internal/sw_angle_table.h"

namespace ATV::cpu::internal
{
SWAngleTable::SWAngleTable(const Samples& samples) : grid_(1, std::get<3>(samples), std::get<4>(samples))
{
    const auto& [angles, energies, torques, points, mode, fp] = samples;
    grid_.fit(0, angles, energies, torques, fp);
}
} // namespace ATV::cpu::internal
