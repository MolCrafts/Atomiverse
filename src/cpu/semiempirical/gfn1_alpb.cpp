/// @file cpu/semiempirical/gfn1_alpb.cpp
/// @brief Molecular ALPB, Ehlert et al., JCTC 17, 4250 (2021).
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_alpb.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/stda_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_geometry.h"
#include "gfn_born.h"

#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical
{
namespace
{
using Point = std::array<double, 3>;
using units::kAngstromInBohr;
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

} // namespace

ALPB::ALPB(std::string_view solvent) : solvent_(parameters(solvent).name) {}

namespace internal
{
GfnBorn::GfnBorn(std::string_view solvent, const Gfn1System& sys) : GfnBorn(sys.n_at, parameters(solvent), 0.)
{
    dielectric_factor_ = (1 - dielectric_) / (dielectric_ + .571412);
    for (int i = 0; i < sys.n_at; ++i)
        set_site(i, sys.el[i]->z, static_cast<int>(sys.el[i] - basis_data::kGfn1Elements));
}

void GfnBorn::shape(std::span<const Point> xyz)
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
    shape_ = dielectric_factor_ * .571412 / (dielectric_ * radius);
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

void GfnBorn::update(const LaunchContext& ctx, const Gfn1System& sys, bool derivatives)
{
    geometry(ctx, sys.xyz, derivatives);
    shape(sys.xyz);
    for (int i = 0; i < sys.n_at; ++i)
    {
        auto& site = sites_[i];
        site.cm5 = 0.;
        for (auto& pair : row(i))
        {
            const int j = pair.j;
            const auto& other = sites_[j];
            const double r = pair.distance;
            // CM5, Marenich et al., JCTC 8, 527 (2012). The four light
            // elements have pair fits, the rest use atomic differences.
            constexpr double atomic[] = {.0056, -.0446, -.1072, -.0802, -.0756, -.0565};
            const int a = site.element;
            const int b = other.element;
            const double coefficient = a < 4 && b < 4 ? basis_data::kStdaCm5[a][b] : atomic[a] - atomic[b];
            pair.cm5 = coefficient * std::exp(-cm5_decay * (r - kAngstromInBohr * (sys.el[i]->rad + sys.el[j]->rad)));
            site.cm5 += pair.cm5;
        }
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

std::span<const double> GfnBorn::potential(std::span<const double> excess)
{
    for (std::size_t i = 0; i < sites_.size(); ++i)
        sites_[i].charge = sites_[i].cm5 - excess[i];
    contract();
    return potential_;
}

double GfnBorn::energy(std::span<const double> excess)
{
    potential(excess);
    return free_energy();
}
} // namespace internal
} // namespace ATV::cpu::semiempirical
