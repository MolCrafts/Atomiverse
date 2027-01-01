/// @file cpu/semiempirical/gfn2_gbsa.cpp
/// @brief GFN molecular reaction field with the Still kernel (JACS 112, 6127, 1990).
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_gbsa.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_gbsa.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "gfn_born.h"

#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical
{
using internal::GfnBorn;

const basis_data::GbsaSolvent& GfnBorn::gbsa_parameters(std::string_view name, GbsaFit fit)
{
    using Fits = std::span<const basis_data::GbsaSolvent>;
    const auto data = fit == GbsaFit::gfn1 ? Fits(basis_data::kGfn1GbsaSolvents) : Fits(basis_data::kGfn2GbsaSolvents);
    const auto found = std::ranges::find(data, name, &basis_data::GbsaSolvent::name);
    if (found == data.end())
    {
        throw std::invalid_argument("GBSA: unknown solvent '" + std::string(name) +
                                    "'. Use a fitted name such as water");
    }
    return *found;
}

GBSA::Dielectric::Dielectric(std::string_view name)
{
    const auto& fit = GfnBorn::gbsa_parameters(name, internal::GbsaFit::gfn2);
    value_ = fit.dielectric;
    name_ = fit.name;
    probe_ = fit.probe_angstrom;
}

std::map<int, double> GBSA::Dielectric::intrinsic_radii() const
{
    std::map<int, double> result;
    if (name_)
    {
        for (const auto& element : basis_data::kGfn2Elements)
            result.emplace(element.z, internal::intrinsic_radius(element.z));
    }
    return result;
}

namespace internal
{
GfnBorn::GfnBorn(std::string_view solvent, int n, GbsaFit fit) : GfnBorn(n, gbsa_parameters(solvent, fit), fit) {}

GfnBorn::GfnBorn(int n, const basis_data::GbsaSolvent& parameters, GbsaFit fit)
    : GfnBorn(n, parameters, .1 * units::kAngstromInBohr * parameters.offset_tenths_angstrom)
{
    cm5_ = fit == GbsaFit::gfn1;
}

void GfnBorn::gbsa_kernel()
{
    // K_ij = (1/epsilon - 1) / sqrt(r^2 + B_i B_j exp(-r^2/(4 B_i B_j))).
    // Keep the explicit r derivative and the derivative in the row radius B_i.
    for (int i = 0; i < static_cast<int>(sites_.size()); ++i)
    {
        for (auto& pair : row(i))
        {
            const double product = sites_[i].born * sites_[pair.j].born;
            const double squared = pair.distance * pair.distance;
            const double x = .25 * squared / product;
            const double damping = std::exp(-x);
            const double inverse_squared = 1. / (squared + product * damping);
            pair.kernel = dielectric_factor_ * std::sqrt(inverse_squared);
            const double slope = -pair.kernel * inverse_squared;
            pair.radial = slope * pair.distance * (1 - .25 * damping);
            pair.born_slope = .5 * slope * sites_[pair.j].born * damping * (1 + x);
        }
    }
}

double GfnBorn::add_potential(std::span<const double> charges, std::span<double> shifts)
{
    for (std::size_t i = 0; i < sites_.size(); ++i)
        sites_[i].charge = charges[i];
    contract();
    for (std::size_t i = 0; i < sites_.size(); ++i)
        shifts[i] += potential_[i];
    return free_energy();
}
} // namespace internal
} // namespace ATV::cpu::semiempirical
