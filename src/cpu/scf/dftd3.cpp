/// @file cpu/scf/dftd3.cpp
/// @brief Frame-native D3(BJ) Potential over the shared molecular/GPW engine.
#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include <stdexcept>

namespace ATV::cpu::scf
{
struct D3BJ::Impl
{
    gpw::D3MolecularWorkspace workspace;
    D3BJResult result;
    dispersion::internal::D3Units mounted{};
};
D3BJ::D3BJ(double s6, double s8, double a1, double a2, double cn_cutoff, double pair_cutoff, double s9)
    : impl_(std::make_unique<Impl>()), s6_(s6), s8_(s8), a1_(a1), a2_(a2), cn_cutoff_(cn_cutoff),
      pair_cutoff_(pair_cutoff), s9_(s9)
{
    dispersion::internal::validate_d3_bj(s6, s8, a1, a2, cn_cutoff, pair_cutoff, s9);
    (void)gpw::d3_molecular_reference(); // immutable tables initialized outside launch
}
D3BJ::~D3BJ() = default;
D3BJ::D3BJ(D3BJ&&) noexcept = default;

void D3BJ::prepare_(const Frame& frame)
{
    impl_->workspace.resize(frame.nlocal(), s9_);
    impl_->result.forces.resize(frame.nlocal());
    // Schema validation is a setup boundary; launch only resolves existing spans.
    if (frame.nlocal())
    {
        (void)frame.span(kAtom_atomic_number);
        (void)frame.span(kAtom_x);
        (void)frame.span(kAtom_y);
        (void)frame.span(kAtom_z);
    }
}
void D3BJ::evaluate_(const Frame& frame, double to_bohr, const LaunchContext* mounted)
{
    auto& ws = impl_->workspace;
    if (ws.z.size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("D3BJ: population changed; rebuild the mounted Potential");
    if (frame.nlocal())
    {
        const auto z = frame.span(kAtom_atomic_number);
        const auto x = frame.span(kAtom_x);
        const auto y = frame.span(kAtom_y);
        const auto zz = frame.span(kAtom_z);
        for (std::size_t i = 0; i < ws.z.size(); ++i)
        {
            ws.z[i] = z[i]; // Elemental Z, never the ECP effective nuclear charge.
            ws.pos[i] = {x[i] * to_bohr, y[i] * to_bohr, zz[i] * to_bohr};
        }
    }
    ws.evaluate(gpw::d3_molecular_reference(), s6_, s8_, a1_, a2_, cn_cutoff_, pair_cutoff_, impl_->result.energy,
                impl_->result.forces, nullptr, 0, mounted, to_bohr);
}
void D3BJ::publish_(Frame& frame, bool force, bool accumulate) const
{
    const auto& result = impl_->result;
    if (accumulate)
    {
        frame.meta.get(kEnergy) += result.energy * impl_->mounted.from_hartree;
    }
    else
    {
        frame.meta.set(kEnergy, result.energy * units::kHartreeInEv);
    }
    if (!force || !frame.nlocal())
        return;
    const auto fx = frame.span(kAtom_fx);
    const auto fy = frame.span(kAtom_fy);
    const auto fz = frame.span(kAtom_fz);
    const double scale = accumulate ? impl_->mounted.from_atomic_force : units::kHartreePerBohrInEvPerAngstrom;
    for (std::size_t i = 0; i < result.forces.size(); ++i)
    {
        fx[i] = (accumulate ? fx[i] : 0.0) + result.forces[i][0] * scale;
        fy[i] = (accumulate ? fy[i] : 0.0) + result.forces[i][1] * scale;
        fz[i] = (accumulate ? fz[i] : 0.0) + result.forces[i][2] * scale;
    }
}
const D3BJResult& D3BJ::calc_energy(const Frame& frame)
{
    prepare_(frame);
    evaluate_(frame, units::kAngstromInBohr);
    return impl_->result;
}
const D3BJResult& D3BJ::calc_energy(Frame& frame)
{
    calc_energy(static_cast<const Frame&>(frame));
    publish_(frame, false, false);
    return impl_->result;
}
const D3BJResult& D3BJ::calc_forces(Frame& frame)
{
    calc_energy(static_cast<const Frame&>(frame));
    publish_(frame, true, false);
    return impl_->result;
}
void D3BJ::build(const BuildContext& ctx)
{
    impl_->mounted.prepare(ctx.runtime.units.physical());
    prepare_(ctx.frame);
}
void D3BJ::invalidate_inputs(InputChange /*unused*/, const BuildContext& ctx) { build(ctx); }
void D3BJ::launch(const LaunchContext& ctx)
{
    const cpu::internal::OpenPositions open(ctx.frame);
    evaluate_(ctx.frame, impl_->mounted.to_bohr, &ctx);
    publish_(ctx.frame, ctx.forces_requested && ctx.runtime.exec.forces_requested, true);
}
} // namespace ATV::cpu::scf
