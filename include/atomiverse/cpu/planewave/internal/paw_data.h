#pragma once
#include "atomiverse/cpu/planewave/internal/nc_potential.h"
#include <map>
#include <tuple>

namespace ATV::cpu::pw::internal
{
struct PawData
{
    int augmentation_points = 0;
    std::vector<double> occupations, core, overlap, multipoles;
    std::vector<std::vector<double>> ae, ps;
    // Radial pair indices i <= j followed by multipole L.
    std::map<std::tuple<int, int, int>, std::vector<double>> augmentation;
};
} // namespace ATV::cpu::pw::internal
