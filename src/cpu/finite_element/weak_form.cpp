#include "atomiverse/cpu/finite_element/weak_form.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ATV::cpu::fem
{

Elasticity::Elasticity(double youngs_modulus, double poisson_ratio, VolumetricStrain volumetric_strain)
    : youngs_modulus_(youngs_modulus), poisson_ratio_(poisson_ratio), volumetric_strain_(volumetric_strain)
{
    if (volumetric_strain != VolumetricStrain::Element && volumetric_strain != VolumetricStrain::Nodal)
        throw std::invalid_argument("Elasticity needs Element or Nodal volumetric strain");
    if (!(youngs_modulus > 0) || !std::isfinite(youngs_modulus) || !(poisson_ratio > -1 && poisson_ratio < 0.5))
    {
        throw std::invalid_argument("Elasticity needs a positive Young's modulus and a Poisson's "
                                    "ratio between -1 and 0.5");
    }
}

void Elasticity::add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const
{
    const double nu = poisson_ratio_;
    const double mu = youngs_modulus_ / (2 * (1 + nu));
    const double lambda = volumetric_strain_ == VolumetricStrain::Element
                              ? youngs_modulus_ * nu / ((1 + nu) * (1 - 2 * nu))
                              : -2 * mu / 3;
    const std::size_t size = 3 * gradient.size();
    for (std::size_t a = 0; a < gradient.size(); ++a)
    {
        for (std::size_t b = 0; b < gradient.size(); ++b)
        {
            const Vec3& ga = gradient[a];
            const Vec3& gb = gradient[b];
            const double diagonal = mu * ga.dot(gb);
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    matrix[(3 * a + i) * size + 3 * b + j] +=
                        volume * (lambda * ga[i] * gb[j] + mu * ga[j] * gb[i] + (i == j ? diagonal : 0));
                }
            }
        }
    }
}

AxialBar::AxialBar(double axial_stiffness) : axial_stiffness_(axial_stiffness)
{
    if (!(axial_stiffness > 0) || !std::isfinite(axial_stiffness))
        throw std::invalid_argument("AxialBar needs a positive axial stiffness");
}

void AxialBar::add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const
{
    for (std::size_t a = 0; a < gradient.size(); ++a)
    {
        for (std::size_t b = 0; b < gradient.size(); ++b)
            matrix[a * gradient.size() + b] += volume * axial_stiffness_ * gradient[a].x() * gradient[b].x();
    }
}

Conduction::Conduction(double conductivity) : conductivity_(conductivity)
{
    if (!(conductivity > 0) || !std::isfinite(conductivity))
        throw std::invalid_argument("Conduction needs a positive conductivity");
}

void Conduction::add(std::span<const Vec3> gradient, double volume, std::span<double> matrix) const
{
    for (std::size_t a = 0; a < gradient.size(); ++a)
    {
        for (std::size_t b = 0; b < gradient.size(); ++b)
            matrix[a * gradient.size() + b] += volume * conductivity_ * gradient[a].dot(gradient[b]);
    }
}

} // namespace ATV::cpu::fem
