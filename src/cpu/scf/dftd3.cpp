/// @file cpu/scf/dftd3.cpp
/// @brief Frame-native D3(BJ) Potential over the shared molecular/GPW engine.
#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf {
struct D3BJ::Impl {
    gpw::D3MolecularWorkspace workspace;
    D3BJResult result;
    dispersion::internal::D3Units mounted;
};
D3BJ::D3BJ(double s6, double s8, double a1, double a2, double cn_cutoff,
           double pair_cutoff)
    : impl_(std::make_unique<Impl>()), s6_(s6), s8_(s8), a1_(a1), a2_(a2),
      cn_cutoff_(cn_cutoff), pair_cutoff_(pair_cutoff) {
    for (double v : {s6, s8, a1, a2, cn_cutoff, pair_cutoff})
        if (!std::isfinite(v) || v < 0)
            throw std::invalid_argument(
                "D3BJ: parameters must be finite and nonnegative");
    if (cn_cutoff <= 0 || pair_cutoff <= 0 || (a1 == 0 && a2 == 0))
        throw std::invalid_argument(
            "D3BJ: positive cutoffs and damping radius required");
    (void)gpw::
        d3_molecular_reference(); // immutable tables initialized outside launch
}
D3BJ::~D3BJ() = default;
D3BJ::D3BJ(D3BJ&&) noexcept = default;

void D3BJ::prepare_(const Frame& frame) {
    impl_->workspace.resize(frame.nlocal());
    impl_->result.forces.resize(frame.nlocal());
    // Schema validation is a setup boundary; launch only resolves existing spans.
    if (frame.nlocal()) {
        (void)frame.span(kAtom_atomic_number);
        (void)frame.span(kAtom_x);
        (void)frame.span(kAtom_y);
        (void)frame.span(kAtom_z);
    }
}
void D3BJ::evaluate_(const Frame& frame, double to_bohr) {
    auto& ws = impl_->workspace;
    if (ws.z.size() != frame.nlocal())
        throw std::runtime_error(
            "D3BJ: population changed; rebuild the mounted Potential");
    if (frame.nlocal()) {
        const auto z = frame.span(kAtom_atomic_number);
        const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                   zz = frame.span(kAtom_z);
        for (std::size_t i = 0; i < ws.z.size(); ++i) {
            ws.z[i] =
                z[i]; // Elemental Z, never the ECP effective nuclear charge.
            ws.pos[i] = {x[i] * to_bohr, y[i] * to_bohr, zz[i] * to_bohr};
        }
    }
    ws.evaluate(gpw::d3_molecular_reference(), s6_, s8_, a1_, a2_, cn_cutoff_,
                pair_cutoff_, impl_->result.energy, impl_->result.forces);
}
void D3BJ::publish_(Frame& frame, bool force, bool accumulate) const {
    const auto& result = impl_->result;
    if (accumulate)
        frame.meta.get(kEnergy) += result.energy * impl_->mounted.from_hartree;
    else
        frame.meta.set(kEnergy, result.energy * units::kHartreeInEv);
    if (!force || !frame.nlocal())
        return;
    const auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
               fz = frame.span(kAtom_fz);
    const double scale = accumulate ? impl_->mounted.from_atomic_force
                                    : units::kHartreePerBohrInEvPerAngstrom;
    for (std::size_t i = 0; i < result.forces.size(); ++i) {
        fx[i] = (accumulate ? fx[i] : 0.0) + result.forces[i][0] * scale;
        fy[i] = (accumulate ? fy[i] : 0.0) + result.forces[i][1] * scale;
        fz[i] = (accumulate ? fz[i] : 0.0) + result.forces[i][2] * scale;
    }
}
const D3BJResult& D3BJ::run(const Frame& frame) {
    prepare_(frame);
    evaluate_(frame, units::kAngstromInBohr);
    return impl_->result;
}
const D3BJResult& D3BJ::run(Frame& frame) {
    run(static_cast<const Frame&>(frame));
    publish_(frame, false, false);
    return impl_->result;
}
const D3BJResult& D3BJ::forces(Frame& frame) {
    run(static_cast<const Frame&>(frame));
    publish_(frame, true, false);
    return impl_->result;
}
void D3BJ::build(const BuildContext& ctx) {
    impl_->mounted.prepare(ctx.runtime.units.physical());
    prepare_(ctx.frame);
}
void D3BJ::invalidate_inputs(InputChange, const BuildContext& ctx) {
    build(ctx);
}
void D3BJ::launch(const LaunchContext& ctx) {
    evaluate_(ctx.frame, impl_->mounted.to_bohr);
    publish_(ctx.frame,
             ctx.forces_requested && ctx.runtime.exec.forces_requested, true);
}
} // namespace ATV::cpu::scf
