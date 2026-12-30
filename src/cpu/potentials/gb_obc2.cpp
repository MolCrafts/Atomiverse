#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "internal/gb_obc.h"

namespace ATV::cpu
{
GbObc2::GbObc2(std::vector<double> radii, std::vector<double> scales, Mode mode, double cutoff, double solute,
               double solvent, double gamma, double kappa)
    : model_(std::move(radii), std::move(scales), mode, cutoff, solute, solvent, gamma, "GbObc2", kappa)
{
}

void GbObc2::build(const BuildContext& ctx) { internal::ObcWalk::build(*this, "GbObc2", ctx); }
void GbObc2::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<internal::GbModel::Obc2>(*this, ctx); }
} // namespace ATV::cpu
