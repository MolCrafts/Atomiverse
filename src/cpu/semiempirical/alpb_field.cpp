/// @file cpu/semiempirical/alpb_field.cpp
/// @brief Molecular ALPB, Ehlert et al., JCTC 17, 4250 (2021).
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/semiempirical/alpb.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_alpb.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_alpb.h"
#include "gfn_born.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::cpu::semiempirical
{
namespace
{
const basis_data::AlpbSolvent& parameters(std::string_view name, internal::AlpbFit fit)
{
    // The public solvent name must select a fit for either Hamiltonian.
    static_assert(std::ranges::equal(basis_data::kGfn1Solvents, basis_data::kGfn2Solvents, {},
                                     &basis_data::AlpbSolvent::name, &basis_data::AlpbSolvent::name));
    const auto& data = fit == internal::AlpbFit::gfn1 ? basis_data::kGfn1Solvents : basis_data::kGfn2Solvents;
    const auto* found = std::ranges::find(data, name, &basis_data::AlpbSolvent::name);
    if (found == std::end(data))
    {
        throw std::invalid_argument("ALPB: unknown solvent '" + std::string(name) +
                                    "'. Use a fitted name such as water");
    }
    return *found;
}
} // namespace

ALPB::ALPB(std::string_view solvent) : solvent_(parameters(solvent, internal::AlpbFit::gfn1).name) {}

namespace internal
{
GfnBorn::GfnBorn(AlpbFit fit, std::string_view solvent, int atoms) : GfnBorn(atoms, parameters(solvent, fit), 0.)
{
    alpb_ = true;
    cm5_ = fit == AlpbFit::gfn1;
    dielectric_factor_ = (1 - dielectric_) / (dielectric_ + .571412);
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

void GfnBorn::alpb_kernel()
{
    // Lange P16 kernel. Store the radius derivative at the row atom.
    constexpr double zeta = 1.028;
    for (int i = 0; i < static_cast<int>(sites_.size()); ++i)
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

} // namespace internal
} // namespace ATV::cpu::semiempirical
