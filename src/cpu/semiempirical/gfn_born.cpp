/// @file cpu/semiempirical/gfn_born.cpp
/// @brief Molecular Born radii and solvent-accessible surfaces for GFN methods.
#include "gfn_born.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_gbsa.h"
#include "atomiverse/cpu/units/frame.h"
#include "xtb_system.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ATV::cpu::semiempirical::internal
{
namespace
{
using Point = std::array<double, 3>;
using units::kAngstromInBohr;
constexpr double width = 0.3 * kAngstromInBohr;

// Lebedev-Laikov degree 25. Expand each octahedral orbit once.
struct Direction
{
    Point xyz;
    double weight;
};

const auto& grid()
{
    static const auto points = [] {
        std::array<Direction, 230> result{};
        int count = 0;
        auto orbit = [&](Point p, double weight) {
            std::ranges::sort(p);
            do
            {
                for (int mask = 0; mask < 8; ++mask)
                {
                    Point v = p;
                    bool duplicate = false;
                    for (int d = 0; d < 3; ++d)
                    {
                        if ((mask & (1 << d)) != 0)
                        {
                            duplicate |= v[d] == 0.;
                            v[d] = -v[d];
                        }
                    }
                    if (!duplicate)
                        result.at(count++) = {v, weight};
                }
            } while (std::ranges::next_permutation(p).found);
        };
        orbit({0, 0, 1}, -.05522639919727325);
        constexpr double a = 1 / std::numbers::sqrt3;
        orbit({a, a, a}, .004450274607445226);
        auto two_equal = [&](double x, double weight) { orbit({x, x, std::sqrt(1 - 2 * x * x)}, weight); };
        two_equal(.4492044687397611, .004496841067921404);
        two_equal(.2520419490210201, .005049153450478750);
        two_equal(.6981906658447242, .003976408018051883);
        two_equal(.6587405243460960, .004401400650381014);
        two_equal(.04038544050097660, .01724544350544401);
        auto planar = [&](double x, double weight) { orbit({0, x, std::sqrt(1 - x * x)}, weight); };
        planar(.5823842309715585, .004231083095357343);
        planar(.3545877390518688, .005198069864064399);
        constexpr double x = .2272181808998187;
        constexpr double y = .4864661535886647;
        orbit({x, y, std::sqrt(1 - x * x - y * y)}, .004695720972568883);
        return result;
    }();
    return points;
}

// HCT integral over the exposed part of the screening sphere. The integrand
// vanishes at moving limits, so only its explicit derivative contributes.
double descreen(double r, double radius, double rho, double& slope)
{
    const double upper = r + rho;
    const double lower = std::max(radius, r - rho);
    if (upper <= lower || r >= 35 * kAngstromInBohr)
    {
        slope = 0;
        return 0;
    }
    const double delta = .5 * (1 / (upper * upper) - 1 / (lower * lower));
    const double logarithm = std::log(upper / lower);
    slope = .5 * ((1 + rho * rho / (r * r)) * delta + logarithm / (r * r));
    return 1 / lower - 1 / upper + .5 * ((r * r - rho * rho) * delta - logarithm) / r;
}
} // namespace

double molecular_cutoff(const Frame& frame)
{
    double diameter = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto* column = frame.span(key).data();
        if (!std::all_of(column, column + frame.nlocal(), [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument("Molecular solvation requires finite coordinates");
        auto [lo, hi] = std::minmax_element(column, column + frame.nlocal());
        diameter = std::hypot(diameter, *hi - *lo);
    }
    if (!std::isfinite(diameter))
        throw std::invalid_argument("Molecular solvation requires finite coordinates");
    // Bound the number of empty bins in a large box around a small solute.
    double minimum = 0.;
    for (int d = 0; d < 3; ++d)
        minimum = std::max(minimum, frame.box.face_height(d) / 16);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto from =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto length = units::PhysicalUnits::from_style("electronic").length();
        diameter = units::convert(diameter, from.length(), length);
        minimum = units::convert(minimum, from.length(), length);
    }
    return std::max(diameter * 1.001 + .01, minimum);
}

double intrinsic_radius(int number)
{
    // Intrinsic radii [Angstrom] used in the solvent fits. In particular H
    // differs from half the tabulated D3 pair distance (1.09115 Angstrom).
    constexpr double radii[] = {0.,      1.09155, 0., 0., 0., 0., 1.45515, 1.31125, 1.24085,
                                1.14980, 0.,      0., 0., 0., 0., 1.75085, 1.65535};
    return radii[number];
}

void GfnBorn::set_site(std::size_t i, int number, int column)
{
    auto& site = sites_[i];
    site.element = column;
    site.radius = intrinsic_radius(number) * kAngstromInBohr;
    site.screened = site.radius * screening_[column];
    site.surface_radius = site.radius + probe_ * kAngstromInBohr;
    site.tension = 4 * std::numbers::pi * 1e-5 * surface_[column];
    const double h = hydrogen_bond_[column] / site.surface_radius;
    site.hb = -kcal_mol * h * h;
}

std::span<GfnBorn::Pair> GfnBorn::row(int i)
{
    const auto length = sites_.size() - 1;
    return std::span(pairs_).subspan(length * i, length);
}

void GfnBorn::surface(int i, std::span<const Point> xyz, bool derivatives)
{
    auto& site = sites_[i];
    const double radius = site.surface_radius;
    auto neighbors = row(i);
    int count = 0;
    for (std::size_t k = 0; k < neighbors.size(); ++k)
    {
        auto& pair = neighbors[k];
        pair.area_gradient = {};
        if (pair.distance < radius + sites_[pair.j].surface_radius + width)
            close_[count++] = static_cast<int>(k);
    }
    site.area = 0.;
    for (const auto& direction : grid())
    {
        Point p{};
        for (int d = 0; d < 3; ++d)
            p[d] = xyz[i][d] + radius * direction.xyz[d];
        double open = 1.;
        int active = 0;
        for (int k = 0; k < count && open > 1e-6; ++k)
        {
            const int j = neighbors[close_[k]].j;
            const double other = sites_[j].surface_radius;
            Point v{};
            double r2 = 0;
            for (int d = 0; d < 3; ++d)
            {
                v[d] = p[d] - xyz[j][d];
                r2 += v[d] * v[d];
            }
            if (r2 >= (other + width) * (other + width))
                continue;
            if (r2 <= (other - width) * (other - width))
            {
                open = 0.;
                break;
            }
            const double r = std::sqrt(r2);
            const double t = (r - other) / width;
            const double fraction = .5 + .25 * t * (3 - t * t);
            open *= fraction;
            if (derivatives && open > 1e-6)
            {
                const double slope = .75 * (1 - t * t) / (width * r * fraction);
                active_[active] = close_[k];
                for (int d = 0; d < 3; ++d)
                    slopes_[active][d] = slope * v[d];
                ++active;
            }
        }
        if (open <= 1e-6)
            continue;
        // Radial second moment of the cubic switching function.
        const double area = (radius * radius + width * width / 5) * direction.weight * open;
        site.area += area;
        for (int k = 0; k < active; ++k)
        {
            for (int d = 0; d < 3; ++d)
                neighbors[active_[k]].area_gradient[d] += area * slopes_[k][d];
        }
    }
}

void GfnBorn::update(const LaunchContext& ctx, std::span<const int> numbers, std::span<const Point> xyz,
                     bool derivatives)
{
    const int n = static_cast<int>(sites_.size());
    const auto& md = ctx.runtime.md;
    const auto* list = md.full_pair_list;
    if (!list || list->inum != n ||
        (ctx.frame.nghost() && (!md.image_owner || md.image_owner_rows != ctx.frame.n_total())))
        throw std::runtime_error("Molecular solvation requires a full molecular NeighborList on one process");

    // GFN1 always uses H/C/N/O/P/S order for CM5. GFN2 GBSA inserts F before P.
    constexpr std::array cm5_elements{1, 6, 7, 8, 15, 16, 9};
    const auto& elements = alpb_ || cm5_ ? cm5_elements : basis_data::kGfn2GbsaElements;
    for (int i = 0; i < n; ++i)
    {
        const auto* const found = std::ranges::find(elements, numbers[i]);
        if (found == elements.end() || (cm5_ && numbers[i] == 9))
            throw std::invalid_argument("Molecular solvation: no solvent parameters for this element");
        set_site(i, numbers[i], static_cast<int>(found - elements.begin()));
    }
    if (alpb_)
        shape(xyz);
    constant_ = shift_;
    std::ranges::fill(seen_, -1);
    for (int i = 0; i < n; ++i)
    {
        auto& site = sites_[i];
        site.cm5 = 0;
        auto neighbors = row(i);
        std::size_t count = 0;
        double integral = 0;
        // Count each partner once. The molecule uses the unwrapped coordinates
        // even when the provider lists several periodic images of a partner.
        for (int k = 0; k < list->numneigh[i]; ++k)
        {
            const int entry = list->neighbors[list->firstneigh[i] + k];
            if (entry < 0 || entry >= ctx.frame.n_total())
                throw std::runtime_error("Solvation: invalid NeighborList row");
            const int j = entry < n ? entry : md.image_owner[entry];
            if (j < 0 || j >= n)
                throw std::runtime_error("Solvation: each image needs a local owner");
            if (j == i || seen_[j] == i)
                continue;
            seen_[j] = i;
            auto& pair = neighbors[count++];
            pair.j = j;
            double v[3];
            const double r = distance(xyz[i], xyz[j], v);
            if (!(r > 0))
                throw std::invalid_argument("Molecular solvation needs distinct atomic positions");
            pair.distance = r;
            const auto& other = sites_[j];
            integral += descreen(r, site.radius, other.screened, pair.screening_slope);
            if (cm5_)
            {
                pair.cm5 = cm5_transfer(site.element, other.element, r);
                site.cm5 += pair.cm5;
            }
        }
        if (count != neighbors.size())
            throw std::runtime_error("Solvation: register a full NeighborList spanning the entire molecule");
        // OBC-II uses the offset radius in both the integration variable and the self term.
        const double reduced = site.radius - offset_;
        const double x = .5 * reduced * integral;
        const double t = std::tanh(x * (1 + x * (4.85 * x - .8)));
        if (alpb_)
        {
            site.born = scale_ * site.radius / (1 - t);
            site.born_slope = .5 * site.radius * site.born * (1 + t) * (1 + x * (14.55 * x - 1.6));
        }
        else
        {
            const double inv = 1 / reduced - t / site.radius;
            site.born = scale_ / inv;
            site.born_slope =
                .5 * reduced * site.born * (1 - t * t) * (1 + x * (14.55 * x - 1.6)) / (site.radius * inv);
        }
        surface(i, xyz, derivatives);
        constant_ += site.tension * site.area;
        site.diagonal = dielectric_factor_ / site.born + 2 * site.hb * site.area;
    }
    if (alpb_)
    {
        alpb_kernel();
    }
    else
    {
        gbsa_kernel();
    }
}

void GfnBorn::contract()
{
    double total = 0.;
    for (const auto& site : sites_)
        total += site.charge;
    for (int i = 0; i < static_cast<int>(sites_.size()); ++i)
    {
        double v = sites_[i].diagonal * sites_[i].charge + shape_ * total;
        for (const auto& pair : row(i))
            v += pair.kernel * sites_[pair.j].charge;
        potential_[i] = v;
    }
}

double GfnBorn::free_energy() const
{
    double value = constant_;
    for (std::size_t i = 0; i < sites_.size(); ++i)
        value += .5 * sites_[i].charge * potential_[i];
    return value;
}

double GfnBorn::electrostatic_energy() const
{
    double polar = free_energy() - constant_;
    for (const auto& site : sites_)
        polar -= site.hb * site.area * site.charge * site.charge;
    return polar;
}

void GfnBorn::add_gradient(std::span<const Point> xyz, std::span<Point> gradient)
{
    double total = 0;
    for (const auto& site : sites_)
        total += site.charge;
    for (int i = 0; i < static_cast<int>(sites_.size()); ++i)
    {
        const auto& site = sites_[i];
        const double q = site.charge;
        double response = -.5 * dielectric_factor_ * q / (site.born * site.born);
        for (const auto& pair : row(i))
            response += pair.born_slope * sites_[pair.j].charge;
        response *= q * site.born_slope;
        for (int d = 0; d < 3; ++d)
            gradient[i][d] += total * total * site.shape_gradient[d];
        for (const auto& pair : row(i))
        {
            const int j = pair.j;
            // Both directed rows contribute to the symmetric kernel.
            const double radial = (.5 * q * sites_[j].charge * pair.radial + response * pair.screening_slope -
                                   potential_[i] * cm5_decay * pair.cm5) /
                                  pair.distance;
            for (int d = 0; d < 3; ++d)
            {
                const double g =
                    radial * (xyz[i][d] - xyz[j][d]) + (site.tension + site.hb * q * q) * pair.area_gradient[d];
                gradient[i][d] += g;
                gradient[j][d] -= g;
            }
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal
