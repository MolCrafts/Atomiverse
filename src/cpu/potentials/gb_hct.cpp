#include "atomiverse/cpu/potentials/gb_hct.h"
#include "internal/gb_obc.h"
#include <cmath>

namespace ATV::cpu
{
GbHct::GbHct(std::vector<double> radii, std::vector<double> scales, Mode mode, std::optional<double> cutoff,
             double solute, double solvent, double gamma)
    // The shared walk stores the numeric neighbor range. Mode determines whether a cutoff was set.
    : model_(std::move(radii), std::move(scales), mode, cutoff.value_or(0), solute, solvent, gamma, "GbHct")
{
    if (mode == Mode::NoCutoff && cutoff)
        throw std::invalid_argument("GbHct: omit the cutoff for NoCutoff");
}

void GbHct::build(const BuildContext& ctx)
{
    internal::ObcWalk::build(*this, "GbHct", ctx);
    for (const auto& type : types_)
    {
        if (!(type.scaled > 0) || !std::isfinite(type.scaled) || !std::isfinite(type.area_energy) || !std::isfinite(k_))
            throw std::invalid_argument("GbHct: scaled parameters must be finite with positive screening radii");
    }
}

void GbHct::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<internal::GbModel::Hct>(*this, ctx); }
} // namespace ATV::cpu
