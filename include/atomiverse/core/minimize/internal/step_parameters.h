#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

namespace ATV::minimizer::internal
{

// Range checks of the step parameters that the CPU and CUDA optimizers share.

inline void require_target_pressure(const char* owner, double pressure)
{
    if (!std::isfinite(pressure))
        throw std::invalid_argument(std::string(owner) + ": P_target must be finite");
}

/// @param joint The atoms move as well, so a zero gain (a frozen cell) is a valid run.
inline void require_cell_step(const char* owner, double alpha0, double max_scale, std::optional<double> bulk_mod,
                              bool joint = false)
{
    if (!std::isfinite(alpha0) || !(joint ? alpha0 >= 0 : alpha0 > 0))
        throw std::invalid_argument(std::string(owner) + ": alpha0 must be finite and " + (joint ? "≥ 0" : "> 0"));
    if (!(max_scale >= 0 && max_scale < 1))
        throw std::invalid_argument(std::string(owner) + ": max_scale must be in [0, 1)");
    if (bulk_mod && (!(*bulk_mod > 0) || !std::isfinite(*bulk_mod)))
        throw std::invalid_argument(std::string(owner) + ": bulk_mod must be finite and > 0");
}

inline void require_atom_step(const char* owner, double atom_step)
{
    if (!(atom_step > 0) || !std::isfinite(atom_step))
        throw std::invalid_argument(std::string(owner) + ": atom_step must be finite and > 0");
}

inline void require_fire_timestep(double dt0, double dt_max)
{
    if (!(dt0 > 0) || !(dt_max >= dt0) || !std::isfinite(dt_max))
        throw std::invalid_argument("FIRE: need 0 < dt0 <= dt_max < inf");
}

inline void require_fire_acceleration(int n_min, double f_inc, double f_dec)
{
    if (n_min < 0)
        throw std::invalid_argument("FIRE: n_min must be ≥ 0");
    if (!(f_inc >= 1) || !std::isfinite(f_inc))
        throw std::invalid_argument("FIRE: f_inc must be finite and ≥ 1");
    if (!(f_dec > 0 && f_dec < 1))
        throw std::invalid_argument("FIRE: f_dec must be in (0, 1)");
}

inline void require_fire_mixing(double alpha0, double f_alpha)
{
    if (!(alpha0 >= 0 && alpha0 <= 1))
        throw std::invalid_argument("FIRE: alpha0 must be in [0, 1]");
    if (!(f_alpha > 0 && f_alpha <= 1))
        throw std::invalid_argument("FIRE: f_alpha must be in (0, 1]");
}

inline void require_max_step(const char* owner, std::optional<double> max_step)
{
    if (max_step && (!(*max_step > 0) || !std::isfinite(*max_step)))
        throw std::invalid_argument(std::string(owner) + ": max_step must be finite and > 0");
}

/// @param c2 Curvature constant, only for a search with the Wolfe conditions.
inline void require_line_search(const char* owner, double c1, std::optional<double> c2, double max_step,
                                double min_alpha)
{
    if (!(c1 > 0 && c1 < 1))
        throw std::invalid_argument(std::string(owner) + ": c1 must be in (0, 1)");
    if (c2 && !(*c2 > c1 && *c2 < 1))
        throw std::invalid_argument(std::string(owner) + ": c2 must be in (c1, 1)");
    require_max_step(owner, max_step);
    if (!(min_alpha > 0) || !std::isfinite(min_alpha))
        throw std::invalid_argument(std::string(owner) + ": min_alpha must be finite and > 0");
}

} // namespace ATV::minimizer::internal
