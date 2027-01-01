/// @file src/cpu/semiempirical/gfn2_evaluation.cpp
/// @brief GFN2-xTB SCC plan setup and evaluation at one geometry.
#include "gfn2_evaluation.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn1_mixing.h"
#include "gfn2_common.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <variant>

namespace ATV::cpu::semiempirical
{
using basis_data::kGfn2D4A1;
using basis_data::kGfn2D4A2;
using basis_data::kGfn2D4S6;
using basis_data::kGfn2D4S8;
using basis_data::kGfn2D4S9;
using internal::gfn2::kBohr;

void GFN2::Evaluation::prepare(const BuildContext& ctx, std::size_t nsh, std::size_t nbf)
{
    // Retain more charge modes when thermal occupations couple distant shells.
    if (width_eh > 0.)
        mixer = internal::ChargeMixer(m.mix_beta(), internal::gfn1_history_depth(static_cast<int>(nsh)));
    occupations.resize(nbf);
    for (auto& spin : spin_occupations)
        spin.resize(nbf);
    m.orbital_energies_.reserve(nbf);
    m.occupations_.reserve(nbf);
    m.alpha_occupations_.reserve(nbf);
    m.beta_occupations_.reserve(nbf);
    if (m.uses_cpcmx_())
    {
        conductor = std::make_unique<internal::Conductor>(nat);
    }
    else if (m.solvation_)
    {
        if (const auto* alpb = std::get_if<ALPB>(&*m.solvation_))
        {
            solvent.emplace(internal::AlpbFit::gfn2, alpb->solvent(), n_at);
        }
        else
        {
            const auto& gbsa = std::get<GBSA>(*m.solvation_);
            if (!gbsa.solvent)
                throw std::logic_error("GFN2: a fitted GBSA solvent name is required");
            solvent.emplace(*gbsa.solvent, n_at);
        }
    }
    xyz.resize(nat);
    shells.resize(nsh);
    ao_shell.resize(nbf);
    ao_atom.resize(nbf);
    for (auto* buffer : {&cn, &r0, &dr0dcn, &dEdcn})
        buffer->resize(nat);
    for (auto* buffer : {&selfe, &hardness, &gam3, &n0sh})
        buffer->resize(nsh);
    gamma.resize(nsh * nsh);
    const std::array shape{nbf, nbf};
    for (auto* channel : {&alpha_channel, &beta_channel})
    {
        if (channel == &beta_channel && !polarized())
            break;
        channel->fock.resize(shape);
        channel->orbitals.resize(shape);
        channel->reference.resize(shape);
        channel->energies.resize({nbf});
    }
    if (polarized())
    {
        difference.resize(shape);
        spin_shift.resize(nsh);
    }
    x_in.resize(nsh + 9 * nat + spin_shift.size());
    m.packed_.resize(x_in.size());
    g.resize(nat);
    mixer.reset(x_in.size(), m.mix_beta());
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        const auto run =
            units::PhysicalUnits::from_style(units::frame_profile(ctx.frame), units::reduced_reference(ctx.frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        angstrom = units::convert(1., run.length(), native.length());
        charge_scale = units::convert(1., native.charge(), run.charge());
        force_scale = units::convert(1., native.force(), run.force());
    }
    if (m.provides_system_stress())
    {
        lattice = std::make_unique<internal::Gfn2Lattice>(ctx.frame.box, n_at, angstrom);
        scf::internal::D4Parameters damping;
        damping.set_damping(kGfn2D4S6, kGfn2D4S8, kGfn2D4A1, kGfn2D4A2);
        damping.set_three_body(kGfn2D4S9);
        dispersion = std::make_unique<scf::internal::LatticeDispersion>(Z, damping);
        tensors.resize(nat * nat);
        phases.resize(nat);
    }
    using ATV::scc::Phase;
    using internal::SccStep;
    scc.on(Phase::shift).add(SccStep{Phase::shift, "scc_shift", [this] {
                                         unpack();
                                         shift(predicting);
                                     }});
    scc.on(Phase::diagonalize).add(SccStep{Phase::diagonalize, "scc_diagonalize", [this] { solve_density(); }});
    scc.on(Phase::mix).add(SccStep{Phase::mix, "scc_mix", [this] {
                                       if (!criterion.accepts())
                                           x_in = mixer.next(x_in, m.packed_);
                                   }});
    scc.add_criterion_ref(criterion);
    auto* host = ctx.runtime.exec.runtime;
    if (!host)
    {
        host = &local.emplace();
        host->init();
        binding.emplace(*host, ctx.frame);
    }
    scc.build_on(*host);
    Runtime::ScopedPlan sites(*host, scc.plan());
}

GFN2::SolveOut GFN2::Evaluation::run(const LaunchContext& ctx)
{
    if (n_at != ctx.frame.nlocal())
        throw std::logic_error("GFN2: rebuild after a basis size change");
    std::copy_n(ctx.frame.span(kAtom_atomic_number).data(), n_at, Z.begin());
    if (lattice)
    {
        lattice->update(ctx);
        lattice_positions(ctx.frame);
    }
    else
    {
        const auto xA = ctx.frame.span(kAtom_x);
        const auto yA = ctx.frame.span(kAtom_y);
        const auto zA = ctx.frame.span(kAtom_z);
        for (int a = 0; a < n_at; ++a)
        {
            xyz[static_cast<std::size_t>(a)] = {static_cast<double>(xA[a]) * angstrom * kBohr,
                                                static_cast<double>(yA[a]) * angstrom * kBohr,
                                                static_cast<double>(zA[a]) * angstrom * kBohr};
        }
    }
    assign_basis();
    if (solvent)
        solvent->update(ctx, Z, xyz, ctx.forces_requested);
    if (lattice)
    {
        periodic_geometry();
    }
    else
    {
        coordination_numbers();
    }
    shell_parameters();
    integrals();
    if (lattice)
    {
        electrostatics<false>();
    }
    else
    {
        coulomb_matrix();
    }
    factor_overlap();

    screening = conductor != nullptr;
    if (!screening)
        return converge(ctx);
    const auto& md = ctx.runtime.md;
    if (ctx.frame.nghost() && (!md.image_owner || md.image_owner_rows != ctx.frame.n_total()))
        throw std::invalid_argument("GFN2: CPCM-X requires a single-process image owner map");
    const std::span<const int> owners(md.image_owner, static_cast<std::size_t>(md.image_owner_rows));
    conductor->prepare(md.full_pair_list, owners, angstrom, Z, xyz);
    const auto screened = converge(ctx);
    const double conductor_energy = screened.energy_eh + conductor->polarize(mom.q, vq);
    const double solution = conductor_energy + conductor->correction();
    screening = false;
    auto gas = converge(ctx);
    m.gas_ev_ = gas.energy_eh * units::kHartreeInEv;
    m.screened_ev_ = conductor_energy * units::kHartreeInEv;
    gas.energy_eh = solution;
    gas.iterations += screened.iterations;
    gas.residual = std::max(gas.residual, screened.residual);
    return gas;
}

GFN2::SolveOut GFN2::Evaluation::converge(const LaunchContext& ctx)
{
    mixer.reset(x_in.size(), m.mix_beta());
    std::ranges::fill(x_in, 0.);
    previous = 1.;
    refresh = update_dispersion = 0.;
    predicting = false;
    tolerance = m.tol();
    if (!local && !ctx.runtime.exec.runtime)
    {
        throw std::logic_error("GFN2: launch requires the runtime supplied at build");
    }
    auto& host = local ? *local : *ctx.runtime.exec.runtime;
    SolveOut out;
    out.iterations = static_cast<int>(scc.run_nested(host.context(), ctx.frame, m.max_iter()));
    out.residual = previous;
    if (!scc.converged())
    {
        throw std::runtime_error("GFN2: SCC did not converge in max_iter=" + std::to_string(m.max_iter()) +
                                 " (residual=" + std::to_string(out.residual) +
                                 "); increase max_iter or lower the mixing fraction");
    }

    if (polarized())
    {
        // Only exact S-orthonormal orbitals have integer traces. Check the
        // final density, never a linearized trial or a mixed input.
        const auto spin = std::span(m.packed_).last(U(n_sh));
        const double magnetization = std::accumulate(spin.begin(), spin.end(), 0.);
        const double charge = std::accumulate(mom.q.begin(), mom.q.end(), 0.);
        if (std::abs(magnetization - (n_occ - n_paired)) > 1e-8 || std::abs(charge - m.charge_) > 1e-8)
            throw std::runtime_error("GFN2: inconsistent spin or charge after final diagonalization");
    }
    out.energy_eh = energy();
    if (ctx.forces_requested || (lattice && ctx.stress_requested))
    {
        gradient();
        out.grad = g;
        out.strain = strain;
    }
    return out;
}
} // namespace ATV::cpu::semiempirical
