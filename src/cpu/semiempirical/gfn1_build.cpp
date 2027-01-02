/// @file src/cpu/semiempirical/gfn1_build.cpp
/// @brief GFN1 workspace and nested driver lifetime.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn1_halogen.h"
#include "gfn1_workspace.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
void GFN1::build(const BuildContext& ctx)
{
    clear_results_();
    if (solvation_ && !ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
        throw std::invalid_argument("GFN1 solvation requires a registered full NeighborList");
    (void)gpw::d3_molecular_reference();
    auto& f = ctx.frame;
    const int n = f.nlocal();
    work_ = std::make_shared<Workspace>();
    auto& w = *work_;
    if (n < 1)
        return;
    const int* type = f.span(kAtom_atomic_number);
    try
    {
        auto& sys = w.thermal.sys;
        if (boundary_ == DftbBoundary::lattice && std::any_of(type, type + n, [](int z) {
                return z == 5 || z == 9 || z == 14 || z == 17 || z == 35 || z == 53;
            }))
            throw std::invalid_argument("GFN1 lattice: B, F, Si, Cl, Br and I require the cluster boundary");
        prepare_basis(sys, type, n, charge_, multiplicity_);
        w.thermal.filling =
            std::make_unique<internal::Gfn1Filling>(sys.n_ao, sys.n_occ, electronic_temperature_, sys.unpaired);
    }
    catch (const std::logic_error&)
    {
        w.invalid_basis = std::current_exception();
        return;
    }
    catch (const std::runtime_error&)
    {
        w.invalid_basis = std::current_exception();
        return;
    }
    if (units::needs_conversion(f, "electronic"))
    {
        const auto from = units::PhysicalUnits::from_style(units::frame_profile(f), units::reduced_reference(f));
        const auto to = units::PhysicalUnits::from_style("electronic");
        w.length = units::convert(1., from.length(), to.length());
        w.energy = units::convert(1., to.energy(), from.energy());
        w.charge = units::convert(1., to.charge(), from.charge());
        w.force = units::convert(1., to.force(), from.force());
    }
    w.halogen_bonds = internal::has_halogen_bonds({type, static_cast<std::size_t>(n)});
    if (w.halogen_bonds && !ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
        throw std::invalid_argument("GFN1 halogen bonds require a registered full NeighborList");
    if (as_neighbor_consumer())
    {
        // The orbital basis and its shell offsets belong to the build order.
        if (auto* sort = ctx.runtime.md.atom_sort)
            sort->disable();
    }
    if (solvation_)
    {
        if (const auto* alpb = std::get_if<ALPB>(&*solvation_))
        {
            w.thermal.solvent.emplace(internal::AlpbFit::gfn1, alpb->solvent(), n);
        }
        else
        {
            const auto& gbsa = std::get<GBSA>(*solvation_);
            if (!gbsa.solvent)
                throw std::logic_error("GFN1: a fitted GBSA solvent name is required");
            w.thermal.solvent.emplace(*gbsa.solvent, n, internal::GbsaFit::gfn1);
        }
    }
    else if (boundary_ == DftbBoundary::lattice)
    {
        if (!ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
            throw std::invalid_argument("GFN1 lattice requires a full NeighborList");
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto values = f.span(key);
            if (!std::all_of(values.data(), values.data() + n, [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("GFN1 lattice requires finite coordinates");
        }
        prepare_neighbor_cell(f);
        w.lattice.emplace(f.box, w.thermal.sys, w.length);
    }
    if (!w.lattice)
    {
        auto& sys = w.thermal.sys;
        const std::size_t orbitals = sys.n_ao;
        sys.centered_dipoles.resize(orbitals * (orbitals - 1) / 2);
    }
    w.thermal.prepare();
    w.d3.resize(n);
    std::copy_n(type, n, w.d3.z.begin());
    w.grad_ha_bohr.resize(n);
    w.forces.resize(n);
    occupations_.reserve(w.thermal.sys.n_ao);
    orbital_energies_.reserve(w.thermal.sys.n_ao);
    bond_orders_.reserve(static_cast<std::size_t>(n) * n);
    mutable_charges_().reserve(n);
    auto* host = ctx.runtime.exec.runtime;
    if (!host)
    {
        host = &w.local.emplace();
        host->init();
        w.binding.emplace(*host, f);
    }
    w.thermal.scc.build_on(*host);
    // Register nested profiling sites before the first geometry launch.
    Runtime::ScopedPlan prepare_sites(*host, w.thermal.scc.plan());
}

void GFN1::destroy(const DestroyContext& ctx)
{
    if (work_ && work_->thermal.scc.execution_plan())
        work_->thermal.scc.destroy_on(work_->local ? *work_->local : *ctx.runtime.exec.runtime);
    work_.reset();
    lattice_reach_ = 0.;
}

} // namespace ATV::cpu::semiempirical
