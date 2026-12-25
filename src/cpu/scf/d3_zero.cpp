#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::scf {
struct D3Zero::Impl {
    gpw::D3ZeroDamping damping;
    gpw::D3MolecularWorkspace workspace;
    std::vector<std::array<double, 3>> forces;
    units::Conversion to_bohr, from_hartree, from_atomic_force;

    Impl(double rs6, double rs8) : damping(rs6, rs8) {}
};

D3Zero::D3Zero(double s6, double s8, double rs6, double rs8, double cn_cutoff,
               double pair_cutoff)
    : s6_(s6), s8_(s8), cn_cutoff_(cn_cutoff), pair_cutoff_(pair_cutoff) {
    for (double scale : {s6, s8})
        if (!std::isfinite(scale) || scale < 0)
            throw std::invalid_argument(
                "D3Zero: scales must be finite and nonnegative");
    for (double value : {rs6, rs8, cn_cutoff, pair_cutoff})
        if (!std::isfinite(value) || value <= 0)
            throw std::invalid_argument("D3Zero: radius scales and cutoffs "
                                        "must be finite and positive");
    impl_ = std::make_unique<Impl>(rs6, rs8);
}

D3Zero::~D3Zero() = default;
D3Zero::D3Zero(D3Zero&&) noexcept = default;

void D3Zero::build(const BuildContext& ctx) {
    const auto& run = ctx.runtime.units.physical();
    constexpr auto au =
        units::PhysicalUnits::from_style(units::Style::electron);
    impl_->to_bohr = {run.length(), au.length()};
    impl_->from_hartree = {au.energy(), run.energy()};
    impl_->from_atomic_force = {au.force(), run.force()};
    const auto n = ctx.frame.nlocal();
    if (n)
        (void)static_cast<const Frame&>(ctx.frame).span(kAtom_atomic_number);
    impl_->workspace.resize(n);
    impl_->forces.resize(n);
}

void D3Zero::invalidate_inputs(InputChange, const BuildContext& ctx) {
    build(ctx);
}

void D3Zero::launch(const LaunchContext& ctx) {
    auto& frame = ctx.frame;
    auto& ws = impl_->workspace;
    const auto n = frame.nlocal();
    if (ws.z.size() != n)
        throw std::runtime_error(
            "D3Zero: population changed, rebuild the Potential");
    if (!n)
        return;
    const auto& input = frame;
    const auto z = input.span(kAtom_atomic_number);
    const auto x = input.span(kAtom_x), y = input.span(kAtom_y),
               zz = input.span(kAtom_z);
    for (std::size_t i = 0; i < n; ++i) {
        ws.z[i] = z[i];
        ws.pos[i] = {impl_->to_bohr(x[i]), impl_->to_bohr(y[i]),
                     impl_->to_bohr(zz[i])};
    }
    double energy;
    ws.evaluate(gpw::d3_molecular_reference(), s6_, s8_, 0, 0, cn_cutoff_,
                pair_cutoff_, energy, impl_->forces, &impl_->damping);
    frame.meta.get(kEnergy) += impl_->from_hartree(energy);
    if (!ctx.forces_requested || !ctx.runtime.exec.forces_requested)
        return;
    const auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
               fz = frame.span(kAtom_fz);
    for (std::size_t i = 0; i < n; ++i) {
        fx[i] += impl_->from_atomic_force(impl_->forces[i][0]);
        fy[i] += impl_->from_atomic_force(impl_->forces[i][1]);
        fz[i] += impl_->from_atomic_force(impl_->forces[i][2]);
    }
}
} // namespace ATV::cpu::scf
