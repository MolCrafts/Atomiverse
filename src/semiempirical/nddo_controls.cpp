/// @file src/semiempirical/nddo_controls.cpp
#include "atomiverse/semiempirical/nddo_controls.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/semiempirical/nddo_parameters.h"

namespace ATV::semiempirical
{

void NddoControls::set_convergence(double density_tol, std::optional<double> energy_tol)
{
    if (!(density_tol > 0) || !std::isfinite(density_tol))
        throw std::invalid_argument(std::string(nddo_method_name(method_)) + ": density_tol must be finite and > 0");
    if (energy_tol && (!(*energy_tol > 0) || !std::isfinite(*energy_tol)))
        throw std::invalid_argument(std::string(nddo_method_name(method_)) + ": energy_tol must be finite and > 0");
    density_tol_ = density_tol;
    energy_tol_ = energy_tol;
}

double NddoControls::density_tol() const { return internal::nddo_density_tolerance(density_tol_, multiplicity_ > 1); }

double NddoControls::energy_tol() const { return energy_tol_.value_or(std::max(density_tol_ / 100, 1e-10)); }

void NddoControls::set_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument(std::string(nddo_method_name(method_)) + ": max_iter must be >= 1");
    max_iter_ = max_iter;
}

} // namespace ATV::semiempirical
