/// @file src/cpu/semiempirical/gfn2_evaluation.cpp
/// @brief GFN2-xTB SCC plan setup and evaluation at one geometry.
#include "gfn2_evaluation.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn1_mixing.h"
#include "gfn2_common.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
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
        m.beta_orbital_energies_.reserve(nbf);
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
    scf::internal::D4Parameters damping;
    damping.set_damping(kGfn2D4S6, kGfn2D4S8, kGfn2D4A1, kGfn2D4A2);
    damping.set_three_body(kGfn2D4S9);
    // Molecular launches can replace elements while preserving the basis dimensions.
    // Prepare every supported reference here so a substitution needs no allocation.
    std::vector<int> substitutions;
    if (!m.provides_system_stress())
    {
        for (const auto& element : basis_data::kGfn2Elements)
            substitutions.push_back(element.z);
    }
    dispersion = std::make_unique<scf::internal::LatticeDispersion>(Z, damping, std::move(substitutions));
    if (m.provides_system_stress())
    {
        lattice = std::make_unique<internal::Gfn2Lattice>(ctx.frame.box, n_at, angstrom);
        tensors.resize(nat * nat);
        phases.resize(nat);
    }
    else
    {
        positions.resize(nat);
        wraps.reserve(nat);
        seen.resize(nat);
        dispersion_row.reserve(nat - 1);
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

void GFN2::before_neighbor_wrap(const Frame& frame) const
{
    if (!evaluation_ || evaluation_->lattice || evaluation_->qm)
        return;

    // Match both the wrapped coordinates and the flags. Reconstructing
    // either endpoint first can hide a small edit under a large translation.
    auto& wraps = evaluation_->wraps;
    wraps.clear();
    const auto tags = frame.span(kAtom_tag);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto image = frame.span(kAtom_image);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const internal::Gfn2Position original{{x[i], y[i], z[i]}, {image(i, 0), image(i, 1), image(i, 2)}};
        auto wrapped = original;
        Grad3 point{x[i], y[i], z[i]};
        frame.box.wrap_into(point[0], point[1], point[2], wrapped.image.data());
        for (int d = 0; d < 3; ++d)
            wrapped.point[d] = static_cast<StorageReal>(point[d]);
        if (original != wrapped)
            wraps.push_back({tags[i], original, wrapped});
    }
    std::ranges::sort(wraps, {}, &Evaluation::Wrap::tag);
}

void GFN2::Evaluation::molecular_positions(const Frame& frame)
{
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto tags = frame.span(kAtom_tag);
    const auto image = frame.span(kAtom_image);
    const bool has_images = !frame.block("atoms").unset("image");
    for (int a = 0; a < n_at; ++a)
    {
        auto& source = positions[a];
        source = {{x[a], y[a], z[a]}};
        if (has_images)
            source.image = {image(a, 0), image(a, 1), image(a, 2)};
        if (const auto* wrap = matching_wrap(tags[a], source))
            source = wrap->original;
    }
    // Centre the integrals on atom zero. Subtract the image counters
    // before applying the cell so that common translations cancel.
    const auto& origin = positions.front();
    const auto offset = cpu::internal::image_offset(frame.box, origin.image.data(), 0);
    for (int d = 0; d < 3; ++d)
        origin_bohr[d] = (origin.point[d] + offset[d]) * angstrom * kBohr;
    field_shift = internal::gfn2::dot3(m.electric_field_.data(), origin_bohr.data());
    for (int a = 0; a < n_at; ++a)
    {
        const auto& source = positions[a];
        Vec3 delta{};
        for (int d = 0; d < 3; ++d)
            delta[d] = static_cast<double>(source.image[d]) - origin.image[d];
        const auto shift = frame.box.to_cartesian(delta);
        for (int d = 0; d < 3; ++d)
            xyz[a][d] = (static_cast<double>(source.point[d]) - origin.point[d] + shift[d]) * angstrom * kBohr;
    }
}

double GFN2::Evaluation::coordination_numbers(const LaunchContext& rows, const Frame& frame)
{
    // A private QM molecule can expand without bound. Normalize only the
    // list coordinates by the padded diagonal D. All distances are then
    // below one, so the same open cell and full CSR fit every geometry.
    double row_angstrom = angstrom;
    double scale = 1.;
    if (qm)
    {
        // Use the same relative geometry as the integrals, in angstroms.
        const std::array columns{rows.frame.span(kAtom_x), rows.frame.span(kAtom_y), rows.frame.span(kAtom_z)};
        for (int i = 0; i < n_at; ++i)
        {
            for (int d = 0; d < 3; ++d)
                columns[d][i] = static_cast<StorageReal>(xyz[i][d] / kBohr);
        }
        row_angstrom = molecular_cutoff_(rows.frame, "GFN2");
        if (conductor)
            row_angstrom = std::max(row_angstrom, internal::Conductor::cutoff);
        scale = row_angstrom / angstrom;
        for (auto column : columns)
        {
            for (int i = 0; i < n_at; ++i)
                column[i] = static_cast<StorageReal>(1. + column[i] / row_angstrom);
        }
        qm->neighbor.launch(rows);
    }
    double position_scale = 1.;
    const Box* box = &frame.box;
    // Recover positions in the original length unit by tag after the list
    // sorted its rows. A private QM frame has its own geometry.
    if (const auto* input = rows.runtime.exec.input_geometry; input && !qm)
    {
        const auto from =
            units::PhysicalUnits::from_style(units::frame_profile(*input), units::reduced_reference(*input));
        box = &input->box;
        // Convert both lengths to the same native unit. For example,
        // nm to Å is exactly 10, whereas Å to nm rounds below 1/10.
        const auto native = units::PhysicalUnits::from_style("electronic").length();
        position_scale = units::convert(1., from.length(), native);
        scale = angstrom;
        const auto tags = frame.span(kAtom_tag);
        const auto& index = input->meta.get(kTagIndex);
        const auto x = input->span(kAtom_x);
        const auto y = input->span(kAtom_y);
        const auto z = input->span(kAtom_z);
        const auto image = input->span(kAtom_image);
        for (int i = 0; i < n_at; ++i)
        {
            const int row = index.at(tags[i]);
            positions[i] = {{x[row], y[row], z[row]}, {image(row, 0), image(row, 1), image(row, 2)}};
        }
    }

    molecule.coordination(rows, seen, positions, *box, scale, position_scale, cn);
    return row_angstrom;
}

GFN2::SolveOut GFN2::Evaluation::run(const LaunchContext& ctx, const LaunchContext& rows)
{
    if (n_at != ctx.frame.nlocal())
        throw std::logic_error("GFN2: rebuild after a basis size change");
    std::copy_n(ctx.frame.span(kAtom_atomic_number).data(), n_at, Z.begin());
    if (lattice)
    {
        lattice->update(rows);
        lattice_positions(ctx.frame);
    }
    else
    {
        molecular_positions(ctx.frame);
    }
    assign_basis();
    double row_angstrom = angstrom;
    if (lattice)
    {
        periodic_geometry();
    }
    else
    {
        row_angstrom = coordination_numbers(rows, ctx.frame);
        if (solvent)
            solvent->update(rows, Z, xyz, ctx.forces_requested);
    }
    shell_parameters();
    integrals();
    if (lattice)
    {
        electrostatics<false>();
    }
    else
    {
        molecular_geometry();
    }
    factor_overlap();

    screening = conductor != nullptr;
    if (!screening)
        return converge(ctx);
    const auto& md = rows.runtime.md;
    if (rows.frame.nghost() && (!md.image_owner || md.image_owner_rows != rows.frame.n_total()))
        throw std::invalid_argument("GFN2: CPCM-X requires a single-process image owner map");
    const std::span<const int> owners(md.image_owner, static_cast<std::size_t>(md.image_owner_rows));
    conductor->prepare(md.full_pair_list, owners, row_angstrom, Z, xyz);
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
        // An empty beta channel contributes no density. Its final Fock matrix
        // is still intact, so obtain the virtual levels once without back-transformation.
        if (n_paired == 0)
            diagonalize(beta_channel, 0);
    }
    // A uniform translation contributes -Q F.R0 to each fixed-charge solve.
    out.energy_eh = energy() - m.charge_ * field_shift;
    if (ctx.forces_requested || (lattice && ctx.stress_requested))
    {
        gradient();
        out.grad = g;
        out.strain = strain;
    }
    return out;
}
} // namespace ATV::cpu::semiempirical
