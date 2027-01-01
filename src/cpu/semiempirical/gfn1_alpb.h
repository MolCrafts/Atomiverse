#pragma once

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_alpb.h"

#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
struct Gfn1System;

// All quantities in atomic units. Geometry factors and their derivatives
// stay fixed while the SCC charges change.
class Gfn1Alpb
{
    using Point = std::array<double, 3>;
    struct Site
    {
        int element;
        double radius, screened, surface_radius, tension, hb;
        double born, born_slope, area, cm5, diagonal, charge;
        Point shape_gradient;
    };
    struct Pair
    {
        int j;
        double distance, kernel, radial, born_slope, screening_slope, cm5;
        Point area_gradient;
    };
    const basis_data::Gfn1Solvent& solvent_;
    std::vector<Site> sites_;
    std::vector<Pair> pairs_;
    std::vector<int> seen_, close_, active_;
    std::vector<Point> slopes_;
    std::vector<double> potential_;
    double dielectric_factor_, shape_ = 0, constant_ = 0;

    std::span<Pair> row(int i);
    void surface(int i, std::span<const Point> xyz, bool derivatives);
    void shape(std::span<const Point> xyz);

  public:
    Gfn1Alpb(std::string_view solvent, const Gfn1System& sys);
    void update(const LaunchContext& ctx, const Gfn1System& sys, bool derivatives);
    // Potential with respect to positive charge. Subtract from electron shifts.
    std::span<const double> potential(std::span<const double> excess);
    double energy(std::span<const double> excess);
    void add_gradient(std::span<const Point> xyz, std::span<Point> gradient);
};
} // namespace ATV::cpu::semiempirical::internal
