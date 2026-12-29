#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"

#include <stdexcept>

namespace ATV::cpu::scf
{
struct D3Zero::Impl
{
    gpw::D3ZeroDamping damping;
    gpw::D3MolecularWorkspace workspace;
    std::vector<std::array<double, 3>> forces;
    dispersion::internal::D3Units units{};

    Impl(double rs6, double rs8) : damping(rs6, rs8) {}
};

D3Zero::D3Zero(double s6, double s8, double rs6, double rs8, double cn_cutoff, double pair_cutoff, double s9)
    : s6_(s6), s8_(s8), cn_cutoff_(cn_cutoff), pair_cutoff_(pair_cutoff), s9_(s9)
{
    dispersion::internal::validate_d3_zero(s6, s8, rs6, rs8, cn_cutoff, pair_cutoff, s9);
    impl_ = std::make_unique<Impl>(rs6, rs8);
}

D3Zero::~D3Zero() = default;
D3Zero::D3Zero(D3Zero&&) noexcept = default;

void D3Zero::build(const BuildContext& ctx)
{
    impl_->units.prepare(ctx.runtime.units.physical());
    const auto n = ctx.frame.nlocal();
    if (n)
        (void)static_cast<const Frame&>(ctx.frame).span(kAtom_atomic_number);
    impl_->workspace.resize(n, s9_);
    impl_->forces.resize(n);
}

void D3Zero::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) { build(ctx); }

void D3Zero::launch(const LaunchContext& ctx)
{
    const cpu::internal::OpenPositions open(ctx.frame);
    auto& frame = ctx.frame;
    auto& ws = impl_->workspace;
    const auto n = static_cast<std::size_t>(frame.nlocal());
    if (ws.z.size() != n)
        throw std::runtime_error("D3Zero: population changed, rebuild the Potential");
    if (!n)
        return;
    const auto& input = frame;
    const auto& units = impl_->units;
    const auto z = input.span(kAtom_atomic_number);
    const auto x = input.span(kAtom_x);
    const auto y = input.span(kAtom_y);
    const auto zz = input.span(kAtom_z);
    for (std::size_t i = 0; i < n; ++i)
    {
        ws.z[i] = z[i];
        ws.pos[i] = {units.to_bohr * x[i], units.to_bohr * y[i], units.to_bohr * zz[i]};
    }
    double energy = 0.0;
    ws.evaluate(gpw::d3_molecular_reference(), s6_, s8_, 0, 0, cn_cutoff_, pair_cutoff_, energy, impl_->forces,
                &impl_->damping, 0, &ctx, units.to_bohr);
    frame.meta.get(kEnergy) += units.from_hartree * energy;
    if (!ctx.forces_requested || !ctx.runtime.exec.forces_requested)
        return;
    const auto fx = frame.span(kAtom_fx);
    const auto fy = frame.span(kAtom_fy);
    const auto fz = frame.span(kAtom_fz);
    for (std::size_t i = 0; i < n; ++i)
    {
        fx[i] += units.from_atomic_force * impl_->forces[i][0];
        fy[i] += units.from_atomic_force * impl_->forces[i][1];
        fz[i] += units.from_atomic_force * impl_->forces[i][2];
    }
}
} // namespace ATV::cpu::scf
