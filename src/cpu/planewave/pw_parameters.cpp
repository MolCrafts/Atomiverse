/// @file cpu/planewave/pw_parameters.cpp
/// @brief Checks of the plane-wave parameters.

#include "atomiverse/cpu/planewave/pw_parameters.h"

#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/nc_potential.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cpu::pw
{

PWParameters::PWParameters(const char* owner,
                           std::vector<std::shared_ptr<const ::ATV::electronic::NormConservingPotential>> potentials,
                           double ecut_ry, cpu::xc::XCType xc, ATV::pw::Dispersion dispersion)
    : PWParameters(owner, ecut_ry, xc, std::move(dispersion))
{
    internal::validate_nc_providers(potentials, owner);
    potentials_ = std::move(potentials);
}

PWParameters::PWParameters(const char* owner, double ecut_ry, cpu::xc::XCType xc, ATV::pw::Dispersion dispersion)
    : ecut_ry_(ecut_ry), xc_(xc), dispersion_(std::move(dispersion))
{
    if (!(ecut_ry_ > 0) || !std::isfinite(ecut_ry_))
        throw std::invalid_argument(std::string(owner) + ": ecut_ry must be finite and > 0 [Ry]");
    internal::validate_dispersion(dispersion_, xc_);
}

void PWParameters::set_k_points(const ATV::electronic::MonkhorstPack& mesh)
{
    (void)electronic::sample_kpoints(mesh);
    k_points_ = mesh;
}

void PWParameters::set_convergence(double tol)
{
    if (!(tol > 0) || !std::isfinite(tol))
        throw std::invalid_argument("PW: tol must be finite and > 0 (got " + std::to_string(tol) + ")");
    tol_ = tol;
}

void PWParameters::set_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument("PW: max_iter must be >= 1 (got " + std::to_string(max_iter) + ")");
    max_iter_ = max_iter;
}

void PWParameters::set_mixing(double fraction, int history)
{
    if (!(fraction > 0) || !std::isfinite(fraction))
    {
        throw std::invalid_argument("PW: the mixing fraction must be finite and > 0 (got " + std::to_string(fraction) +
                                    ")");
    }
    if (history < 1)
        throw std::invalid_argument("PW: the mixing history must be >= 1 (got " + std::to_string(history) + ")");
    mix_beta_ = fraction;
    pulay_depth_ = history;
}

void PWParameters::set_spin(bool polarized, std::optional<int> multiplicity)
{
    // The PAW constructor alone has no norm-conserving providers.
    if (potentials_.empty() && polarized)
        throw std::invalid_argument("PAW requires restricted spin");
    if (multiplicity && *multiplicity < 1)
        throw std::invalid_argument("PW: multiplicity must be >= 1 (got " + std::to_string(*multiplicity) + ")");
    if (!polarized && multiplicity && *multiplicity != 1)
    {
        throw std::invalid_argument("PW: multiplicity " + std::to_string(*multiplicity) +
                                    " requires a spin-polarized calculation, set_spin(true, multiplicity)");
    }
    spin_polarized_ = polarized;
    multiplicity_ = multiplicity;
}

void PWParameters::set_smearing(ATV::electronic::Smearing kind, double width_ry, int order)
{
    if (kind == ATV::electronic::Smearing::none)
    {
        smearing_ = kind;
        return;
    }
    if (kind != ATV::electronic::Smearing::fermi_dirac)
    {
        if (potentials_.empty())
            throw std::invalid_argument("PAW requires fixed or Fermi-Dirac occupations");
        if (std::holds_alternative<ATV::pw::TS>(dispersion_))
            throw std::invalid_argument("PW TS requires fixed or Fermi-Dirac occupations");
    }
    if (!(width_ry > 0) || !std::isfinite(width_ry))
    {
        throw std::invalid_argument("PW: the smearing width must be finite and > 0 [Ry] (got " +
                                    std::to_string(width_ry) + ")");
    }
    if (order < 1)
        throw std::invalid_argument("PW: the Methfessel-Paxton order must be >= 1 (got " + std::to_string(order) + ")");
    smearing_ = kind;
    degauss_ = width_ry;
    mp_order_ = order;
}

void PWParameters::set_extra_bands(int count)
{
    if (count < 0)
        throw std::invalid_argument("PW: extra_bands must be >= 0 (got " + std::to_string(count) + ")");
    extra_bands_ = count;
}

void PWParameters::set_grid(std::array<int, 3> points)
{
    for (const int n : points)
    {
        if (n < 1 || n % 2 != 0)
        {
            throw std::invalid_argument("PW: each FFT grid dimension must be even and > 0 (got " + std::to_string(n) +
                                        ")");
        }
    }
    fft_grid_ = points;
}

} // namespace ATV::cpu::pw
