#pragma once

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/gbsa.h"

#include <array>
#include <span>
#include <string_view>
#include <vector>

namespace ATV::cpu::semiempirical::internal
{
enum class AlpbFit
{
    gfn1,
    gfn2
};

enum class GbsaFit
{
    gfn1,
    gfn2
};

// Full molecular reach [Angstrom] for a standalone calculation.
double molecular_cutoff(const Frame& frame);
// Intrinsic solvent radius in Angstrom for a supported GFN atomic number.
double intrinsic_radius(int number);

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
    bool alpb_ = false, cm5_ = false;
    double dielectric_, scale_, shift_, offset_;
    double probe_;
    std::span<const double> screening_, surface_, hydrogen_bond_;
    std::vector<Site> sites_;
    std::vector<Pair> pairs_;
    std::vector<int> seen_, close_, active_;
    std::vector<Point> slopes_;
    std::vector<double> potential_;
    double dielectric_factor_, shape_ = 0, constant_ = 0;

    static constexpr double cm5_decay = 2.474 / units::kAngstromInBohr;
    static double cm5_transfer(int a, int b, double r);
    static constexpr double kcal_mol = 1. / 627.50947428;

    template <class Fit>
    GfnBorn(int n, const Fit& fit, double offset)
        : dielectric_(fit.dielectric), scale_(fit.scale), shift_(fit.shift_kcal_mol * kcal_mol), offset_(offset),
          probe_(fit.probe_angstrom), screening_(fit.screening), surface_(fit.surface),
          hydrogen_bond_(fit.hydrogen_bond), sites_(n), pairs_(sites_.size() * (n - 1)), seen_(n), close_(n),
          active_(n), slopes_(n), potential_(n), dielectric_factor_(1. / dielectric_ - 1.)
    {
    }
    GfnBorn(int n, const basis_data::GbsaSolvent& parameters, GbsaFit fit);
    void contract();
    [[nodiscard]] double free_energy() const;
    void set_site(std::size_t i, int number, int column);
    void alpb_kernel();
    void gbsa_kernel();
    std::span<Pair> row(int i);
    void surface(int i, std::span<const Point> xyz, bool derivatives);
    void shape(std::span<const Point> xyz);

  public:
    GfnBorn(AlpbFit fit, std::string_view solvent, int atoms);
    static const basis_data::GbsaSolvent& gbsa_parameters(std::string_view solvent, GbsaFit fit);
    GfnBorn(std::string_view solvent, int n, GbsaFit fit = GbsaFit::gfn2);
    void update(const LaunchContext& ctx, std::span<const int> numbers, std::span<const Point> xyz, bool derivatives);
    // GFN2 supplies Mulliken charges, GFN1 supplies electron excess.
    // Add the charge derivative to the SCC shifts and return Gsolv [Eh].
    double add_potential(std::span<const double> charges, std::span<double> shifts);
    // Potential with respect to positive charge. Subtract from electron shifts.
    std::span<const double> potential(std::span<const double> excess);
    double energy(std::span<const double> excess);
    // Individual solvent contributions [Eh] after contracting the accepted charges.
    [[nodiscard]] double surface_energy() const { return constant_ - shift_; }
    [[nodiscard]] double electrostatic_energy() const;
    void add_gradient(std::span<const Point> xyz, std::span<Point> gradient);
};
} // namespace ATV::cpu::semiempirical::internal
