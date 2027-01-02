#include "dftb3_molecular.h"
#include "dftb_molecular_rows.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/ghost_contract.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"

namespace ATV::cpu::semiempirical
{
namespace
{
// The driver checks the contract before build(), when no Frame is bound.
// Every image sum needs the Ewald radius. The runtime checks the complete
// species and dispersion requirement after build(), before making the halo.
struct EwaldRows final : NeighborConsumer
{
    [[nodiscard]] AccReal neighbor_cutoff() const override
    {
        return internal::Dftb3Lattice::ewald_cutoff * units::kBohrInAngstrom;
    }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override
    {
        return run.length_from_angstrom;
    }
};

// With no frame, report a safe upper bound for callers sizing a list.
double lattice_reach(std::span<const int> species = {})
{
    const auto present = [&](int z) { return species.empty() || std::ranges::find(species, z) != species.end(); };
    double radius = internal::Dftb3Lattice::ewald_cutoff;
    const std::span<const basis_data::Dftb3obElement> groups[]{basis_data::kDftb3obElements, internal::k3obSpdElements};
    for (const auto& a : groups | std::views::join)
    {
        if (!present(a.z))
            continue;
        for (const auto& b : groups | std::views::join)
        {
            if (present(b.z))
                radius = std::max(radius, internal::Dftb3Scc::screening_cutoff(a.hubbard_u, b.hubbard_u));
        }
    }
    return std::max(radius * units::kBohrInAngstrom, internal::spd_cutoff_3ob());
}
} // namespace

bool DFTB3::needs_scc_images_() const
{
    if (boundary_ != DftbBoundary::lattice)
        return false;
    return mesh_ || electronic_temperature_ > 0. || third_order_ == DftbThirdOrder::diagonal ||
           (workspace_ && std::ranges::any_of(workspace_->density.el, [](const auto* e) { return e->n_ao == 9; }));
}

const NeighborConsumer* DFTB3::as_neighbor_consumer() const
{
    if (!needs_scc_images_())
        return dispersion_ || multiplicity_ > 1 ? this : nullptr;
    if (workspace_)
        return this;
    static const EwaldRows ewald;
    return &ewald;
}

AccReal DFTB3::neighbor_cutoff() const
{
    const double cutoff = dispersion_ ? dispersion_->cutoff : 0.;
    if (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb)
        return cutoff;
    // Stress and spd Gamma calls also request the SCC reach once the frame is known.
    if (dispersion_ && !needs_scc_images_())
        return cutoff;
    return std::max(cutoff, workspace_ ? lattice_reach(workspace_->density.species) : lattice_reach());
}

std::span<const GhostField> DFTB3::declare_ghosts() const
{
    if (!as_neighbor_consumer())
        return {};
    static constexpr GhostField fields[]{
        GhostField::read_stable(kAtom_tag, "DFTB3"), GhostField::read_each_step(kAtom_x, "DFTB3"),
        GhostField::read_each_step(kAtom_y, "DFTB3"), GhostField::read_each_step(kAtom_z, "DFTB3")};
    return fields;
}

void DFTB3::build(const BuildContext& ctx) { prepare_(ctx.frame, ctx.runtime.exec.runtime); }

void DFTB3::prepare_neighbor_cell(const Frame& frame) const
{
    if (workspace_ && workspace_->density.dispersion)
        workspace_->density.dispersion->reserve_images(frame);
}

void DFTB3::prepare_(Frame& frame, Runtime* host)
{
    const cpu::internal::FrameEvaluation evaluation(*this);
    if (sk_set_ != DftbSkSet::ThreeOb)
        return;
    const auto* derivatives = boundary_ == DftbBoundary::lattice ? &require_derivatives_(frame) : nullptr;
    mutable_charges_().reserve(frame.nlocal());
    last_spin_.reserve(frame.nlocal());
    workspace_ = std::make_shared<Molecular>(frame, host, *this, true);
    const auto& density = workspace_->density;
    if (boundary_ == DftbBoundary::cluster && multiplicity_ == 1)
        orbital_energies_.reserve(density.m);
    const auto levels = static_cast<std::size_t>(density.m) * (density.spin ? 2 : 1);
    occupations_.reserve(density.mesh ? density.mesh->occupation_count() : levels);
    if (derivatives && !needs_scc_images_())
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
    std::optional<LaunchContext> standalone;
    const double scale = w.density.angstrom_per_length();
    // Include translated d blocks at Gamma, even for energy alone.
    const bool image_rows =
        stress != nullptr || needs_scc_images_() || (boundary_ == DftbBoundary::lattice && internal::uses_spd_3ob(f));
    double cutoff = dispersion_ ? dispersion_->cutoff : 0.;
    if (image_rows)
        cutoff = std::max(cutoff, lattice_reach(std::span(f.span(kAtom_atomic_number).data(), f.nlocal())));
    const double reach = cutoff / scale;
    const internal::MolecularRows molecular_rows(multiplicity_ > 1, f, launch_ctx, reach);
    const auto* neighbors = molecular_rows.context();
    if (!neighbors && (as_neighbor_consumer() || image_rows))
    {
        // A cluster ignores the Frame box, even for a wrapped input.
        std::optional<Frame> open;
        if (boundary_ == DftbBoundary::cluster)
        {
            open.emplace(f.nlocal());
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                std::copy_n(f.span(key).data(), f.nlocal(), open->span(key).data());
        }
        const double search = internal::DftbImages::snapshot_reach(reach);
        auto& pairs = snapshot.emplace(open ? *open : f, search, NeighborListMode::Full);
        neighbors = &standalone.emplace(pairs.context());
        if (w.density.dispersion)
            w.density.dispersion->reserve_images(neighbors->frame);
    }
    if (image_rows)
        rows.emplace(*neighbors, reach, scale * units::kAngstromInBohr);
    const auto* images = rows ? &*rows : nullptr;
    const auto* molecule = multiplicity_ > 1 ? molecular_rows.list() : nullptr;
    const auto [rep, iterations] = w.solve(f, *this, derivatives, images, molecule);
    mutable_scc_iterations_() = iterations;
    scc_residual_ = w.residual;
    w.require_convergence();
    if (dispersion_)
        w.density.apply_dispersion(*neighbors, want_forces || stress != nullptr);
    const double magnetic_ev = w.density.spin_energy(w.q, last_spin_);
    const auto& charge = w.density.spin ? w.density.spin->charge : w.q;
    const auto energy = w.density.energy_ev(charge, rep);
    internal_energy_ = energy.internal + magnetic_ev;
    entropy_ = energy.entropy;
    e2_ = energy.second;
    e3_ = energy.third;
    set_energy_ev_(energy.total + magnetic_ev);
    mutable_charges_().resize(charge.size());
    std::ranges::transform(charge, mutable_charges_().begin(), std::negate{});
    w.density.publish(f, charge, want_forces, launch_ctx != nullptr, images, stress, molecule);
    double electrons = 0.;
    if (w.density.mesh && !w.density.thermal)
    {
        electrons = w.density.mesh->store_occupations(occupations_);
    }
    else
    {
        const auto occupations = w.density.occupations();
        occupations_.assign(occupations.begin(), occupations.end());
        if (w.density.spin)
        {
            const auto beta = w.density.beta_occupations();
            occupations_.insert(occupations_.end(), beta.begin(), beta.end());
            // Open shells report both spins through the accepted excess populations.
            for (std::size_t a = 0; a < charge.size(); ++a)
                electrons += w.density.el[a]->n_val + charge[a];
        }
        else if (w.density.thermal)
        {
            electrons = w.density.thermal->electron_count();
        }
        else
        {
            electrons = std::accumulate(occupations.begin(), occupations.end(), 0.);
        }
    }
    electron_count_ = electrons;
    homo_lumo_gap_ = w.density.copy_orbital_energies(orbital_energies_);
    return w.density.frame_energy(energy_ev_());
}
} // namespace ATV::cpu::semiempirical
