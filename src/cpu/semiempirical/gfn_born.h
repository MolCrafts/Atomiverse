#pragma once

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include <string_view>

#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical::basis_data
{
struct Gfn2ElementRow;
}

namespace ATV::cpu::semiempirical::internal
{
struct Gfn1System;

double molecular_cutoff(const Frame& frame);

// All quantities in atomic units. Geometry factors and their derivatives
// stay fixed while the SCC charges change.
class GfnBorn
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
    double dielectric_, scale_, shift_, offset_;
    double probe_ = 0.;
    std::span<const double> screening_, surface_, hydrogen_bond_;
    std::vector<Site> sites_;
    std::vector<Pair> pairs_;
    std::vector<int> seen_, close_, active_;
    std::vector<Point> slopes_;
    std::vector<double> potential_;
    void contract();
    [[nodiscard]] double free_energy() const;
    double dielectric_factor_, shape_ = 0, constant_ = 0;

    GfnBorn(int n, double dielectric, double scale, double shift, double offset);
    template <class Fit>
    GfnBorn(int n, const Fit& fit, double offset) : GfnBorn(n, fit.dielectric, fit.scale, fit.shift_kcal_mol, offset)
    {
        probe_ = fit.probe_angstrom;
        screening_ = fit.screening;
        surface_ = fit.surface;
        hydrogen_bond_ = fit.hydrogen_bond;
    }
    void set_site(std::size_t i, int number, int column);
    void geometry(const LaunchContext& ctx, std::span<const Point> xyz, bool derivatives);
    std::span<Pair> row(int i);
    void surface(int i, std::span<const Point> xyz, bool derivatives);
    void shape(std::span<const Point> xyz);

  public:
    GfnBorn(std::string_view solvent, const Gfn1System& sys);
    void update(const LaunchContext& ctx, const Gfn1System& sys, bool derivatives);
    GfnBorn(std::string_view solvent, int n);
    void update(const LaunchContext& ctx, std::span<const basis_data::Gfn2ElementRow* const> elements,
                std::span<const Point> xyz, bool derivatives);
    // Add the charge derivative to the SCC shifts and return Gsolv [Eh].
    double add_potential(std::span<const double> charges, std::span<double> shifts);
    // Potential with respect to positive charge. Subtract from electron shifts.
    std::span<const double> potential(std::span<const double> excess);
    double energy(std::span<const double> excess);
    void add_gradient(std::span<const Point> xyz, std::span<Point> gradient);
};
} // namespace ATV::cpu::semiempirical::internal
