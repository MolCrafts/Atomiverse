#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/stda_xtb.h"
#include "xtb_basis.h"
#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical::internal::stda
{
using Point = std::array<double, 3>;
struct Moment
{
    double overlap = 0, kinetic = 0;
    Point position{};
};
// Cartesian component -1 denotes s, 0..2 denote p_x through p_z.
Moment integrals(const basis::Shell& a, int i, const Point& ra, const basis::Shell& b, int j, const Point& rb);
double onsite(double level_ev, double cn, bool extended);
void subtract_population(std::span<double> charge, std::span<const int> owner, const linalg::RealMatrix& c,
                         const linalg::RealMatrix& sc, int occupied);

struct Orbitals
{
    Orbitals(const Frame& frame, double window_ha);
    int occupied = 0;
    int virtual_end = 0;
    std::vector<int> offset;
    linalg::RealVector eps;
    linalg::RealMatrix coefficients, overlap, coulomb, exchange;
    std::array<linalg::RealMatrix, 3> position;
};

double damping(double direct);
bool promote(double secondary, std::span<const double> primary, std::span<double> coupling, double threshold,
             std::span<double> lowering);
} // namespace ATV::cpu::semiempirical::internal::stda
