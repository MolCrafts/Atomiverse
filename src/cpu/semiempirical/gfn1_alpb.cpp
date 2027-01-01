/// @file cpu/semiempirical/gfn1_alpb.cpp
/// @brief Molecular ALPB, Ehlert et al., JCTC 17, 4250 (2021).
#include "gfn1_alpb.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_geometry.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ATV::cpu::semiempirical
{
namespace
{
using Point = std::array<double, 3>;
using units::kAngstromInBohr;
constexpr double width = 0.3 * kAngstromInBohr;
constexpr double kcal_mol = 1. / 627.50947428;
constexpr double cm5_decay = 2.474 / kAngstromInBohr;

const basis_data::Gfn1Solvent& parameters(std::string_view name)
{
    const auto& data = basis_data::kGfn1Solvents;
    const auto* found = std::ranges::find(data, name, &basis_data::Gfn1Solvent::name);
    if (found == std::end(data))
    {
        throw std::invalid_argument("ALPB: unknown solvent '" + std::string(name) +
                                    "'. Use a fitted name such as water");
    }
    return *found;
}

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

ALPB::ALPB(std::string_view solvent) : solvent_(parameters(solvent).name) {}

namespace internal
{
Gfn1Alpb::Gfn1Alpb(std::string_view solvent, const Gfn1System& sys)
    : solvent_(parameters(solvent)), sites_(sys.n_at), pairs_(sites_.size() * (sys.n_at - 1)), seen_(sys.n_at),
      close_(sys.n_at), active_(sys.n_at), slopes_(sys.n_at), potential_(sys.n_at),
      dielectric_factor_((1 - solvent_.dielectric) / (solvent_.dielectric + .571412))
{
    // D3 homoatomic half-distances in Angstrom.
    constexpr double radii[] = {1.09155, 1.45515, 1.31125, 1.24085, 1.75085, 1.65535};
    for (int i = 0; i < sys.n_at; ++i)
    {
        auto& site = sites_[i];
        const int z = static_cast<int>(sys.el[i] - basis_data::kGfn1Elements);
        site.element = z;
        site.radius = radii[z] * kAngstromInBohr;
        site.screened = site.radius * solvent_.screening[z];
        site.surface_radius = site.radius + solvent_.probe_angstrom * kAngstromInBohr;
        site.tension = 4 * std::numbers::pi * 1e-5 * solvent_.surface[z];
        const double h = solvent_.hydrogen_bond[z] / site.surface_radius;
        site.hb = -kcal_mol * h * h;
    }
}

std::span<Gfn1Alpb::Pair> Gfn1Alpb::row(int i)
{
    const auto length = sites_.size() - 1;
    return std::span(pairs_).subspan(length * i, length);
}

void Gfn1Alpb::surface(int i, std::span<const Point> xyz, bool derivatives)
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

void Gfn1Alpb::shape(std::span<const Point> xyz)
{
    Point center{};
    double volume = 0.;
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        const double r = sites_[i].radius;
        volume += r * r * r;
        for (int d = 0; d < 3; ++d)
            center[d] += r * r * r * xyz[i][d];
    }
    for (auto& c : center)
        c /= volume;
    auto inertia = Mat3::zeros();
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        const double r = sites_[i].radius;
        auto& v = sites_[i].shape_gradient;
        double moment = .4 * r * r;
        for (int d = 0; d < 3; ++d)
        {
            v[d] = xyz[i][d] - center[d];
            moment += v[d] * v[d];
        }
        for (int d = 0; d < 3; ++d)
        {
            for (int k = 0; k < 3; ++k)
                inertia(d, k) += r * r * r * ((d == k ? moment : 0.) - v[d] * v[k]);
        }
    }
    const double radius = std::sqrt(std::cbrt(inertia.det()) / (.4 * volume));
    shape_ = dielectric_factor_ * .571412 / (solvent_.dielectric * radius);
    // d log(det I) = tr(I^-1 dI). Derivatives of the centroid sum to zero.
    const auto inverse = inertia.inverse();
    for (auto& site : sites_)
    {
        const double r = site.radius;
        const auto v = site.shape_gradient;
        for (int d = 0; d < 3; ++d)
        {
            double response = inverse.trace() * v[d];
            for (int k = 0; k < 3; ++k)
                response -= inverse(d, k) * v[k];
            site.shape_gradient[d] = -shape_ * r * r * r * response / 6.;
        }
    }
}

void Gfn1Alpb::update(const LaunchContext& ctx, const Gfn1System& sys, bool derivatives)
{
    const auto& md = ctx.runtime.md;
    const auto* list = md.full_pair_list;
    if (!list || list->inum != sys.n_at ||
        (ctx.frame.nghost() && (!md.image_owner || md.image_owner_rows != ctx.frame.n_total())))
        throw std::runtime_error("GFN1 ALPB requires a full molecular NeighborList on one process");

    shape(sys.xyz);
    constant_ = solvent_.shift_kcal_mol * kcal_mol;
    std::ranges::fill(seen_, -1);
    for (int i = 0; i < sys.n_at; ++i)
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
            const int j = entry < sys.n_at ? entry : md.image_owner[entry];
            if (j == i || seen_[j] == i)
                continue;
            seen_[j] = i;
            auto& pair = neighbors[count++];
            pair.j = j;
            double v[3];
            const double r = distance(sys.xyz[i], sys.xyz[j], v);
            if (!(r > 0))
                throw std::invalid_argument("GFN1 ALPB needs distinct atomic positions");
            pair.distance = r;
            const auto& other = sites_[j];
            integral += descreen(r, site.radius, other.screened, pair.screening_slope);

            // CM5, Marenich et al., JCTC 8, 527 (2012). The four light
            // elements have pair fits, the rest use atomic differences.
            constexpr double atomic[] = {.0056, -.0446, -.1072, -.0802, -.0756, -.0565};
            const int a = site.element;
            const int b = other.element;
            const double coefficient = a < 4 && b < 4 ? basis_data::kStdaCm5[a][b] : atomic[a] - atomic[b];
            pair.cm5 = coefficient * std::exp(-cm5_decay * (r - kAngstromInBohr * (sys.el[i]->rad + sys.el[j]->rad)));
            site.cm5 += pair.cm5;
        }
        if (count != neighbors.size())
            throw std::runtime_error("GFN1 ALPB: register a full NeighborList spanning the entire molecule");
        const double x = .5 * site.radius * integral;
        const double t = std::tanh(x * (1 + x * (4.85 * x - .8)));
        site.born = solvent_.scale * site.radius / (1 - t);
        site.born_slope = .5 * site.radius * site.born * (1 + t) * (1 + x * (14.55 * x - 1.6));
        surface(i, sys.xyz, derivatives);
        constant_ += site.tension * site.area;
        site.diagonal = dielectric_factor_ / site.born + 2 * site.hb * site.area;
    }
    // Lange P16 kernel. Store the radius derivative at the row atom.
    constexpr double zeta = 1.028;
    for (int i = 0; i < sys.n_at; ++i)
    {
        const double born = sites_[i].born;
        for (auto& pair : row(i))
        {
            const double b = std::sqrt(born * sites_[pair.j].born);
            const double t = b / (b + zeta * pair.distance / 16);
            const double fourth = t * t * t * t;
            const double power = fourth * fourth * fourth * fourth;
            const double inv = 1 / (pair.distance + b * power);
            pair.kernel = dielectric_factor_ * inv;
            const double slope = -pair.kernel * inv;
            pair.radial = slope * (1 - zeta * t * power);
            pair.born_slope = slope * power * (b + zeta * pair.distance * t) / (2 * born);
        }
    }
}

std::span<const double> Gfn1Alpb::potential(std::span<const double> excess)
{
    double total = 0;
    for (std::size_t i = 0; i < sites_.size(); ++i)
    {
        sites_[i].charge = sites_[i].cm5 - excess[i];
        total += sites_[i].charge;
    }
    for (int i = 0; i < static_cast<int>(sites_.size()); ++i)
    {
        double v = sites_[i].diagonal * sites_[i].charge + shape_ * total;
        for (const auto& pair : row(i))
            v += pair.kernel * sites_[pair.j].charge;
        potential_[i] = v;
    }
    return potential_;
}

double Gfn1Alpb::energy(std::span<const double> excess)
{
    potential(excess);
    double value = constant_;
    for (std::size_t i = 0; i < sites_.size(); ++i)
        value += .5 * sites_[i].charge * potential_[i];
    return value;
}

void Gfn1Alpb::add_gradient(std::span<const Point> xyz, std::span<Point> gradient)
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
} // namespace internal
} // namespace ATV::cpu::semiempirical
