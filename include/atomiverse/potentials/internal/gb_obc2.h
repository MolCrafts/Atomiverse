#pragma once
#include "atomiverse/core/unit_constants.h"
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_OBC_HD __host__ __device__
#else
#define ATV_OBC_HD
#endif

namespace ATV::potentials::internal
{

struct ObcType
{
    double radius, offset, scaled, area_energy;
};

struct ObcModel
{
    enum class Mode
    {
        NoCutoff,
        CutoffNonPeriodic,
        CutoffPeriodic
    };
    std::vector<double> radii, scales;
    Mode mode;
    double cutoff, gamma, solute, solvent, kappa;

    ObcModel(std::vector<double> r, std::vector<double> s, Mode m, double rc, double solute_eps, double solvent_eps,
             double tension, const char* name = "GbObc2", double inverse_length = 0)
        : radii(std::move(r)), scales(std::move(s)), mode(m), cutoff(rc), gamma(tension), solute(solute_eps),
          solvent(solvent_eps), kappa(inverse_length)
    {
        if (radii.empty() || radii.size() != scales.size())
            throw std::invalid_argument(std::string(name) + ": supply a radius and screen for each type");
        for (const auto* table : {&radii, &scales})
        {
            for (double value : *table)
            {
                if (!std::isfinite(value) || value <= 0)
                {
                    throw std::invalid_argument(std::string(name) + ": radii and screens "
                                                                    "must be finite and positive");
                }
            }
        }
        if (!std::isfinite(solute) || solute <= 0 || !std::isfinite(solvent) || solvent <= 0 || !std::isfinite(gamma) ||
            gamma < 0)
        {
            throw std::invalid_argument(std::string(name) + ": supply positive dielectrics and "
                                                            "nonnegative surface tension");
        }
        if (mode != Mode::NoCutoff && mode != Mode::CutoffPeriodic && mode != Mode::CutoffNonPeriodic)
            throw std::invalid_argument(std::string(name) + ": select a valid cutoff mode");
        if (!std::isfinite(cutoff) || (mode == Mode::NoCutoff ? cutoff != 0 : cutoff <= 0))
        {
            throw std::invalid_argument(std::string(name) +
                                        ": cutoff modes require a finite positive cutoff, NoCutoff takes none");
        }
        if (!std::isfinite(kappa) || kappa < 0)
            throw std::invalid_argument(std::string(name) + ": kappa must be finite and nonnegative");
    }

    [[nodiscard]] double dielectric_difference() const { return 1 / solvent - 1 / solute; }

    std::vector<ObcType> types(const auto& units, const char* name = "GbObc2") const
    {
        const double nm = units.length_from_angstrom(10);
        const double tension = gamma * 1000 / (units::avogadro * units.physical().energy().scale * nm * nm);
        std::vector<ObcType> types(radii.size());
        for (size_t i = 0; i < types.size(); ++i)
        {
            // A product of its own: fused into the difference, it would leave a
            // rounding residue at the limit, which must be refused.
            const double shift = 0.009 * nm;
            const double a = radii[i] - shift;
            const double surface = radii[i] + 0.14 * nm;
            if (!(a > 0))
                throw std::invalid_argument(std::string(name) + ": radius must exceed 0.009 nm");
            types[i] = {radii[i], a, a * scales[i], 4 * std::numbers::pi * tension * surface * surface};
        }
        return types;
    }
};

// In OBC-II the moving limits cancel in -d(T/2)/dr. Some OBC-I implementations
// omit the containment term 1/a-l, so the OBC-I derivative loses l² when b
// fully encloses a.
template <bool derivative, bool obc1 = false>
ATV_OBC_HD inline double obc_screen(double a, double b, double r)
{
    if (a >= r + b)
        return 0;
    const double l = 1 / fmax(a, fabs(r - b));
    const double u = 1 / (r + b);
    const double diff = l * l - u * u;
    const double log_ratio = log(u / l);
    if constexpr (derivative)
    {
        const double slope = (1 + b * b / (r * r)) * diff / 8 + log_ratio / (4 * r * r);
        return obc1 && a < b - r ? slope - l * l : slope;
    }
    const double containment = !obc1 && a < b - r ? 1 / a - l : 0;
    return containment + (l - u) / 2 + ((b * b - r * r) * diff + 2 * log_ratio) / (8 * r);
}

struct ObcRadius
{
    double radius, chain;
};

template <bool obc1 = false>
ATV_OBC_HD inline ObcRadius obc_radius(double radius, double a, double sum)
{
    const double psi = a * sum;
    const double square = psi * psi;
    const double t = tanh(psi * (obc1 ? 0.8 + 2.909125 * square : 1 + psi * (-0.8 + 4.85 * psi)));
    const double slope = obc1 ? 0.8 + 8.727375 * square : 1 + psi * (-1.6 + 14.55 * psi);
    const double born = 1 / (1 / a - t / radius);
    return {born, born * born * a * (1 - t * t) * slope / radius};
}

struct ObcPair
{
    double energy, force, d_product;
};

struct ObcPolar
{
    double energy, force;
};

// Salt-dependent GB (Srinivasan et al., 1999). The self and pair terms share
// E = Q D(x) (1/x - c) and H = -E'(x)/x. The cutoff shift multiplies D'(x) too.
template <bool screened>
ATV_OBC_HD inline ObcPolar obc_polar(double x, double kqq, double inv_cutoff, double solvent_qq, double kappa)
{
    const double inv = 1 / x;
    const double shifted = inv - inv_cutoff;
    double derivative = 0;
    if constexpr (screened)
    {
        const double t = kappa * x;
        double decay = 0;
        if (t < 0.5)
        {
            const double delta = expm1(-t);
            kqq += solvent_qq * delta;
            decay = 1 + delta;
        }
        else
        {
            decay = exp(-t);
            kqq += solvent_qq * (decay - 1);
        }
        derivative = (kappa * decay) * solvent_qq * shifted;
    }
    return {kqq * shifted, (kqq * inv * inv + derivative) * inv};
}

template <bool screened = false>
ATV_OBC_HD inline ObcPair obc_pair(double r2, double product, double kqq, double inv_cutoff, double solvent_qq = 0,
                                   double kappa = 0)
{
    const double d = r2 / (4 * product);
    const double h = exp(-d);
    const auto p = obc_polar<screened>(sqrt(r2 + product * h), kqq, inv_cutoff, solvent_qq, kappa);
    return {p.energy, p.force * (1 - h / 4), -0.5 * p.force * h * (1 + d)};
}

ATV_OBC_HD inline double obc_ace(double area_energy, double ratio)
{
    const double cube = ratio * ratio * ratio;
    return area_energy * cube * cube;
}
} // namespace ATV::potentials::internal
#undef ATV_OBC_HD
