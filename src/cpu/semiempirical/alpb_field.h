#pragma once

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/semiempirical/basis_data/alpb.h"

#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
enum class AlpbFit
{
    gfn1,
    gfn2
};

// Full molecular reach [Angstrom] for a standalone calculation.
double molecular_cutoff(const Frame& frame);

// All quantities in atomic units. Geometry factors and their derivatives
// stay fixed while the SCC charges change.
class AlpbField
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
    AlpbFit fit_;
    const basis_data::AlpbSolvent& solvent_;
    std::vector<Site> sites_;
    std::vector<Pair> pairs_;
    std::vector<int> seen_, close_, active_;
    std::vector<Point> slopes_;
    std::vector<double> potential_;
    double dielectric_factor_, shape_ = 0, constant_ = 0;

    static constexpr double cm5_decay = 2.474 / units::kAngstromInBohr;
    static double cm5_transfer(int a, int b, double r);
    std::span<Pair> row(int i);
    void surface(int i, std::span<const Point> xyz, bool derivatives);
    void shape(std::span<const Point> xyz);

  public:
    AlpbField(AlpbFit fit, std::string_view solvent, int atoms);
    void update(const LaunchContext& ctx, std::span<const int> numbers, std::span<const Point> xyz, bool derivatives);
    // GFN1 supplies electron excess, GFN2 supplies Mulliken charge.
    // Potential with respect to positive charge. Subtract from electron shifts.
    std::span<const double> potential(std::span<const double> populations);
    double energy(std::span<const double> populations, std::span<double> shifts = {});
    void add_gradient(std::span<const Point> xyz, std::span<Point> gradient);
};
} // namespace ATV::cpu::semiempirical::internal
