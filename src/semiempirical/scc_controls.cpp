/// @file src/semiempirical/scc_controls.cpp
#include "atomiverse/semiempirical/scc_controls.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ATV::semiempirical
{

void SccControls::set_convergence(double tol)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument(std::string(method_) + ": tol must be finite and > 0");
    require_changeable_();
    if (tol_ != tol)
    {
        tol_ = tol;
        on_controls_changed_();
    }
}

void SccControls::set_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument(std::string(method_) + ": max_iter must be >= 1");
    require_changeable_();
    if (max_iter_ != max_iter)
    {
        max_iter_ = max_iter;
        on_controls_changed_();
    }
}

void SccControls::set_mixing(double fraction)
{
    if (!(fraction > 0) || fraction > 1)
        throw std::invalid_argument(std::string(method_) + ": the mixing fraction must be in (0, 1]");
    require_changeable_();
    if (mix_beta_ != fraction)
    {
        mix_beta_ = fraction;
        on_controls_changed_();
    }
}

} // namespace ATV::semiempirical
