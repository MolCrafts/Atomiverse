#include "dftb3_molecular.h"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::build(const BuildContext& ctx) { prepare_(ctx.frame, ctx.runtime.exec.runtime); }

void DFTB3::prepare_(Frame& frame, Runtime* host)
{
    if (sk_set_ != DftbSkSet::ThreeOb)
        return;
    const auto* derivatives = boundary_ == DftbBoundary::lattice ? &require_derivatives_(frame) : nullptr;
    workspace_ = std::make_shared<Molecular>(frame, host, *this, true);
    if (derivatives && !as_neighbor_consumer())
        workspace_->density.prepare_geometry(frame, *this, *derivatives);
}

void DFTB3::destroy(const DestroyContext& ctx)
{
    if (workspace_ && ctx.runtime.exec.runtime)
        workspace_->driver.destroy_on(*ctx.runtime.exec.runtime);
    workspace_.reset();
}

double DFTB3::molecular(Frame& f, const std::array<double, 96>& derivatives, bool want_forces,
                        const LaunchContext* launch_ctx, std::array<double, 6>* stress)
{
    std::optional<Molecular> local;
    if (!launch_ctx)
    {
        local.emplace(f, nullptr, *this, want_forces || stress != nullptr);
    }
    else if (!workspace_)
    {
        throw std::logic_error("DFTB3: build before molecular launch");
    }
    auto& w = local ? *local : *workspace_;
    std::optional<FramePairs> snapshot;
    std::optional<internal::DftbImages> rows;
    if (as_neighbor_consumer() || stress != nullptr)
    {
        const double reach = neighbor_cutoff() / w.density.angstrom_per_length();
        const double scale = w.density.angstrom_per_length() * units::kAngstromInBohr;
        const auto& ctx = launch_ctx ? *launch_ctx : snapshot.emplace(f, reach, NeighborListMode::Full).context();
        rows.emplace(ctx, reach, scale);
    }
    const auto* images = rows ? &*rows : nullptr;
    const auto [rep, iterations] = w.solve(f, *this, derivatives, images);
    mutable_scc_iterations_() = iterations;
    scc_residual_ = w.residual;
    w.require_convergence();
    const auto energy = w.density.energy_ev(w.q, rep);
    e2_ = energy.second;
    e3_ = energy.third;
    set_energy_ev_(energy.total);
    mutable_charges_().resize(w.q.size());
    std::ranges::transform(w.q, mutable_charges_().begin(), std::negate{});
    w.density.publish(f, w.q, want_forces, launch_ctx != nullptr, images, stress);
    return w.density.frame_energy(energy_ev_());
}
} // namespace ATV::cpu::semiempirical
