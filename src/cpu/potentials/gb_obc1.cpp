#include "atomiverse/cpu/potentials/gb_obc1.h"
#include "internal/gb_obc.h"

namespace ATV::cpu
{
GbObc1::GbObc1(std::vector<double> radii, std::vector<double> scales, Mode mode, double cutoff, double solute,
               double solvent, double gamma, double kappa)
    : model_(std::move(radii), std::move(scales), mode, cutoff, solute, solvent, gamma, "GbObc1", kappa)
{
}

void GbObc1::build(const BuildContext& ctx) { internal::ObcWalk::build(*this, "GbObc1", ctx); }
void GbObc1::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<internal::GbModel::Obc1>(*this, ctx); }
} // namespace ATV::cpu
