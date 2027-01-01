/// @file src/cpu/semiempirical/dftb2_3ob.cpp
/// @brief Cluster and periodic DFTB2 on 3ob or imported grids: charge loop and launch.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma.h"

namespace ATV::cpu::semiempirical
{
using basis_data::Dftb3obElement;
using internal::analytic_forces_3ob;
using internal::fill_sk_block_3ob;
using internal::pair_3ob;
using internal::ps_diagonal;
using internal::rep_3ob;
using internal::trace_product;
using internal::dftb2::apply_shift;
using internal::dftb2::EnergyTerms;
using internal::dftb2::require_scc_converged;
using internal::dftb2::Scc3obResult;

void DFTB2::Workspace::prepare_mesh_3ob(const Box& box)
{
    if (owner->k_points_.is_gamma_only())
        return;
    const int n = offsets_3ob.back();
    const double reach = internal::DftbImages::bond_cutoff();
    if (!mesh_3ob || !mesh_3ob->fits(n, pairs, box, reach))
        mesh_3ob.emplace(n, pairs, electronic::sample_kpoints(owner->k_points_), box, reach);
}

void DFTB2::Workspace::prepare_3ob(const Frame& frame)
{
    const int n = frame.nlocal();
    const auto species = frame.span(kAtom_atomic_number);
    owner->mutable_charges_().reserve(n);
    elements_3ob.resize(n);
    offsets_3ob.resize(n + 1);
    for (auto& axis : coordinates_3ob)
        axis.resize(n);
    for (int a = 0; a < n; ++a)
    {
        elements_3ob[a] = &sk_element(species[a]);
        offsets_3ob[a + 1] = offsets_3ob[a] + elements_3ob[a]->n_ao;
    }
    const bool spin = owner->multiplicity_ > 1;
    prepare_gamma(n, offsets_3ob.back(), spin);
    if (spin || owner->imported_set())
        molecular_gamma.resize({static_cast<std::size_t>(n), static_cast<std::size_t>(n)});
    mixer.reset(mix_in.size(), owner->mix_beta());
    owner->last_dq_.reserve(n);
    owner->last_spin_.reserve(n);
    for (auto& axis : force)
        axis.reserve(n);
    if (owner->boundary_ == DftbBoundary::lattice)
    {
        if (!(frame.box.volume() > 0) || !std::isfinite(frame.box.volume()) ||
            frame.box.periodic() != std::array{true, true, true})
            throw std::invalid_argument("DFTB2: ThreeOb needs a fully periodic cell of finite positive volume");
        if (!gamma_3ob || gamma_3ob->size() != n)
            gamma_3ob.emplace(n, owner->ewald_cutoff_, owner->ewald_accuracy_);
        for (int a = 0; a < n; ++a)
            dV[a] = elements_3ob[a]->hubbard_u * units::kHartreeInEv;
        const auto box = cell_in_angstrom(frame);
        gamma_3ob->prepare_screened(dV.data(), box);
        prepare_mesh_3ob(box);
        block_h.resize({8, 8});
        block_s.resize({8, 8});
    }
}

double DFTB2::Workspace::assemble_periodic_3ob(const internal::DftbImages& images)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    double e_repulsive = 0.;
    if (mesh_3ob)
        mesh_3ob->reset(H0);
    for (int a = 0; a < gamma_atoms; ++a)
    {
        const auto& ea = *el[a];
        const int ia = ao0[a];
        auto bond = [&](int b, double dx, double dy, double dz, double r, internal::Dftb3KMesh::Image image = {}) {
            if (!(r > 1e-12))
                throw std::invalid_argument("DFTB2: coincident periodic atoms");
            const auto& eb = *el[b];
            e_repulsive += (mesh_3ob && a != b ? 1. : .5) * rep_3ob(pair_3ob(Z[a], Z[b]), r);
            if (r > internal::sk_cutoff_3ob(Z[a], Z[b]))
                return;
            // The SK writer sets both transposes. Separate the scratch
            // blocks even for a self-image, and sum only this direction.
            fill_sk_block_3ob(ea, eb, Z[a], Z[b], dx, dy, dz, r, block_h, block_s, 0, 4);
            if (mesh_3ob)
            {
                mesh_3ob->add_block(image, ia, ao0[b], ea.n_ao, eb.n_ao, block_h, block_s);
                return;
            }
            for (int j = 0; j < eb.n_ao; ++j)
            {
                for (int i = 0; i < ea.n_ao; ++i)
                {
                    H0(ia + i, ao0[b] + j) += block_h(i, 4 + j);
                    S(ia + i, ao0[b] + j) += block_s(i, 4 + j);
                }
            }
        };
        if (mesh_3ob)
        {
            images.translated_bonds(a, bond);
        }
        else
        {
            images.bonds(a, bond);
        }
    }
    if (!gamma_3ob)
        throw std::logic_error("DFTB2: periodic 3ob kernel was not prepared");
    const auto& [x, y, z] = coordinates_3ob;
    gamma_3ob->refresh_points(x.data(), y.data(), z.data(), images.box(), &images);
    return e_repulsive;
}

double DFTB2::Workspace::assemble_3ob(const internal::DftbImages* images, const PairList* molecule)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    const int n_at = gamma_atoms;
    const auto& [x_b, y_b, z_b] = coordinates_3ob;
    auto dist = [&](int i, int j, double& dx, double& dy, double& dz) {
        dx = x_b[static_cast<std::size_t>(j)] - x_b[static_cast<std::size_t>(i)];
        dy = y_b[static_cast<std::size_t>(j)] - y_b[static_cast<std::size_t>(i)];
        dz = z_b[static_cast<std::size_t>(j)] - z_b[static_cast<std::size_t>(i)];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    double e_repulsive = 0.;
    H0.fill(0.0);
    S.fill(0.0);

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[static_cast<std::size_t>(a)];
        const int ia = ao0[static_cast<std::size_t>(a)];
        H0(ia, ia) = ea.e_s;
        S(ia, ia) = 1.0;
        if (ea.n_ao == 4)
        {
            for (int p = 1; p < 4; ++p)
            {
                H0(ia + p, ia + p) = ea.e_p;
                S(ia + p, ia + p) = 1.0;
            }
        }
    }
    if (images)
        return assemble_periodic_3ob(*images);

    const auto* tables = owner->imported_set();

    for (int a = 0; a < n_at; ++a)
    {
        const auto& ea = *el[a];
        const int ia = ao0[a];
        auto direct = [&](int b) {
            const auto& eb = *el[static_cast<std::size_t>(b)];
            double dx = 0;
            double dy = 0;
            double dz = 0;
            const double r = dist(a, b, dx, dy, dz);
            if (molecule)
            {
                if (!(r > 1e-12))
                    throw std::invalid_argument("DFTB2: coincident molecular atoms");
                molecular_gamma(a, b) = molecular_gamma(b, a) =
                    internal::dftb_gamma::gamma_au(r, ea.hubbard_u, eb.hubbard_u);
            }
            e_repulsive += rep_3ob(pair_3ob(Z[a], Z[b], tables), r);
            if (r > internal::sk_cutoff_3ob(Z[a], Z[b], tables))
                return;
            fill_sk_block_3ob(ea, eb, Z[static_cast<std::size_t>(a)], Z[static_cast<std::size_t>(b)], dx, dy, dz, r, H0,
                              S, ia, ao0[static_cast<std::size_t>(b)], tables);
        };
        if (molecule)
        {
            molecular_gamma(a, a) = ea.hubbard_u;
            internal::molecular_bonds_3ob(*molecule, a, direct);
        }
        else
        {
            for (int b = a + 1; b < n_at; ++b)
                direct(b);
        }
    }

    return e_repulsive;
}

double DFTB2::Workspace::eigenvalue_sum_3ob(int n_alpha, int n_beta) const
{
    if (mesh_3ob)
        return mesh_3ob->eigenvalue_sum();
    const bool unpaired = n_alpha != n_beta;
    const int count = filling ? offsets_3ob.back() : n_alpha;
    double sum = 0.;
    for (int o = 0; o < count; ++o)
        sum += (filling ? filling->occupations()[o] : (unpaired ? 1. : 2.)) * eps(o);
    if (unpaired)
    {
        for (int o = 0; o < n_beta; ++o)
            sum += eps_beta(o);
    }
    return sum;
}

void DFTB2::Workspace::potentials_3ob()
{
    const auto& dq = mix_in;
    const int n_at = gamma_atoms;
    const auto& el = elements_3ob;
    if (gamma_3ob)
    {
        for (int a = 0; a < n_at; ++a)
            dV[a] = gamma_3ob->potential(dq, a) * units::kEvInHartree;
        return;
    }
    if (owner->multiplicity_ > 1 || owner->imported_set())
    {
        if (shells)
        {
            std::copy(dq.begin() + n_at, dq.end(), shell_in.begin());
            shells->contract(shell_in);
        }
        for (int a = 0; a < n_at; ++a)
            dV[a] = std::inner_product(dq.begin(), dq.begin() + n_at, &molecular_gamma(0, a), 0.);
        return;
    }
    const auto& [x, y, z] = coordinates_3ob;
    for (int a = 0; a < n_at; ++a)
    {
        double shift = 0.;
        for (int b = 0; b < n_at; ++b)
        {
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double g =
                a == b ? el[a]->hubbard_u : internal::dftb_gamma::gamma_au(r, el[a]->hubbard_u, el[b]->hubbard_u);
            shift += g * dq[b];
        }
        dV[a] = shift;
    }
}

double DFTB2::Workspace::magnetic_shift_3ob(int a, int i) const
{
    const double ev = shells ? shells->shift[shells->ao_shell[i]] : atomic_w[a] * mix_in[gamma_atoms + a];
    return ev * units::kEvInHartree;
}

void DFTB2::Workspace::shift_3ob()
{
    const bool unpaired = owner->multiplicity_ > 1;
    const auto& ao0 = offsets_3ob;
    if (mesh_3ob)
    {
        for (int a = 0; a < gamma_atoms; ++a)
            std::fill(shift_a.begin() + ao0[a], shift_a.begin() + ao0[a + 1], .5 * dV[a]);
        return;
    }
    for (int a = 0; a < gamma_atoms; ++a)
    {
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
        {
            const double spin = unpaired ? magnetic_shift_3ob(a, i) : 0.;
            shift_a[i] = dV[a] + spin;
            if (unpaired)
                shift_b[i] = dV[a] - spin;
        }
    }
    if (unpaired)
        apply_shift(H0, S, shift_b, Hb);
    apply_shift(H0, S, shift_a, H);
}

void DFTB2::Workspace::populations_3ob()
{
    const bool unpaired = owner->multiplicity_ > 1;
    const auto& ao0 = offsets_3ob;
    const int n_ao = ao0.back();
    const int n_at = gamma_atoms;
    auto& dq_out = mix_out;
    if (mesh_3ob)
    {
        mesh_3ob->populations(ps_diag);
    }
    else
    {
        ps_diagonal(P, S, n_ao, ps_diag);
    }
    if (unpaired)
    {
        ps_diagonal(Pb, S, n_ao, ps_diag_beta);
        std::fill(dq_out.begin() + n_at, dq_out.end(), 0.);
    }
    for (int a = 0; a < n_at; ++a)
    {
        double qa = 0;
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
        {
            const double beta = unpaired ? ps_diag_beta[i] : 0.;
            qa += ps_diag[i] + beta;
            if (unpaired)
                dq_out[n_at + (shells ? shells->ao_shell[i] : a)] += ps_diag[i] - beta;
        }
        dq_out[a] = qa - elements_3ob[a]->n_val;
    }
    double scc_residual = 0;
    for (std::size_t i = 0; i < mix_in.size(); ++i)
        scc_residual = std::max(scc_residual, std::abs(dq_out[i] - mix_in[i]));
    set_residual(scc_residual);
}

double DFTB2::Workspace::spin_energy_3ob()
{
    const int n_at = gamma_atoms;
    const auto& ao0 = offsets_3ob;
    const auto& dq = mix_in;
    double e_spin = 0;
    auto& spins = owner->last_spin_;
    spins.assign(n_at, 0.);
    if (owner->multiplicity_ > 1)
    {
        // E_spin = m^T W m / 2. Keep the converged AO shifts for the overlap derivative.
        for (int a = 0; a < n_at; ++a)
        {
            for (int i = ao0[a]; i < ao0[a + 1]; ++i)
                shift_a[i] = magnetic_shift_3ob(a, i);
            const int first = shells ? shells->offset[a] : a;
            const int end = shells ? shells->offset[a + 1] : a + 1;
            for (int i = first; i < end; ++i)
            {
                spins[a] += dq[n_at + i];
                const double shift = shells ? shells->shift[i] * units::kEvInHartree : shift_a[ao0[a]];
                e_spin += 0.5 * dq[n_at + i] * shift;
            }
        }
    }
    return e_spin;
}

Scc3obResult DFTB2::Workspace::scc_3ob(int n_occ, double tol, int max_iter, double mix_beta, Runtime* host,
                                       const internal::DftbImages* images, const double* guess,
                                       const PairList* molecule)
{
    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const int n_at = gamma_atoms;
    const int n_ao = ao0.back();
    const double e_repulsive = assemble_3ob(images, molecule);
    const int unpaired = owner->multiplicity_ - 1;
    const int n_beta = n_occ - unpaired;
    auto& dq = mix_in;
    auto& dq_out = mix_out;
    if (guess)
    {
        std::copy_n(guess, mix_in.size(), dq.begin());
    }
    else
    {
        // Scale the initial populations to N, keeping the neutral reference v fixed.
        // The excess sums to -Q since sum(v) = N + Q.
        const double charge = owner->charge_;
        const double excess = -charge / (2. * n_occ - unpaired + charge);
        for (int a = 0; a < n_at; ++a)
            dq[a] = excess * el[a]->n_val;
        if (unpaired)
        {
            std::fill(dq.begin() + n_at, dq.end(), 0.);
            for (int a = 0; a < n_at; ++a)
                dq[n_at + (shells ? shells->offset[a + 1] - 1 : a)] = static_cast<double>(unpaired) / n_at;
        }
    }
    if (mesh_3ob)
    {
        mesh_3ob->factor();
    }
    else
    {
        eigen->factor(S);
    }
    const auto& C = H;
    double e_scc = 0;
    mixer.reset(mix_in.size(), mix_beta);

    auto field = owner->electric_field_;
    for (double& component : field)
        component *= units::kEvPerAngstromInHartreePerBohr;
    auto apply_field = [&] {
        const auto& [x, y, z] = coordinates_3ob;
        for (int a = 0; a < n_at; ++a)
            dV[a] += internal::dftb2::field_shift(field, x[a], y[a], z[a]);
    };
    const SccOutcome outcome = solve(
        host, max_iter, tol,
        [&] {
            potentials_3ob();
            apply_field();
            shift_3ob();
        },
        [&] {
            if (mesh_3ob)
            {
                mesh_3ob->solve(shift_a);
                return;
            }
            // At zero temperature only occupied columns contribute to P and W.
            if (filling)
            {
                eigen->diagonalize(H, eps);
            }
            else
            {
                eigen->diagonalize(H, eps, [n_occ](const auto&) { return n_occ; });
            }
            if (!unpaired)
            {
                restricted_density(n_ao, n_occ, 1.);
                return;
            }
            eigen->backtransform(H, n_occ);
            internal::build_density(H, n_ao, n_occ, 1., P);
            eigen->diagonalize(Hb, eps_beta, [n_beta](const auto&) { return n_beta; });
            eigen->backtransform(Hb, n_beta);
            internal::build_density(Hb, n_ao, n_beta, 1., Pb);
        },
        [&] { populations_3ob(); }, [&] { dq = dq_out; }, [&] { dq = mixer.next(dq, dq_out); });
    require_scc_converged(outcome.converged, outcome.residual, tol, max_iter);

    potentials_3ob();
    for (int a = 0; a < n_at; ++a)
        e_scc += 0.5 * dq[a] * dV[a];
    // Only the quadratic SCC term carries a factor of 1/2. Keep the full
    // potential for the overlap derivative in analytic_forces_3ob.
    apply_field();
    double e_h0 = mesh_3ob ? mesh_3ob->band_energy() : trace_product(P, H0);
    if (unpaired)
        e_h0 += trace_product(Pb, H0);
    const double e_spin = spin_energy_3ob();

    Scc3obResult out;
    out.energy_ha = e_h0 + e_scc + e_spin + e_repulsive;
    out.e_band_ha = eigenvalue_sum_3ob(n_occ, n_beta);
    out.e_scc_ha = e_scc;
    out.e_rep_ha = e_repulsive;
    out.residual = outcome.residual;
    out.iterations = outcome.iterations;
    out.C = &C;
    out.eps = &eps;
    out.n_occ = n_occ;
    return out;
}

void DFTB2::Workspace::open_shell_force_densities_3ob(internal::ForceScratch3ob& scratch)
{
    const int n_ao = offsets_3ob.back();
    // Fold the spin part of dH/dS into the Pulay matrix. The shared
    // pair contraction then needs just P_total and the charge shift.
    auto& W = scratch.W;
    const int n_beta = pairs - (owner->multiplicity_ - 1);
    internal::weighted_density(Hb, eps_beta, n_ao, n_beta, 1., H0, scratch.scaled);
    internal::weighted_density(H, eps, n_ao, pairs, 1., W, scratch.scaled);
    for (int j = 0; j < n_ao; ++j)
    {
        for (int i = 0; i < n_ao; ++i)
        {
            W(i, j) += H0(i, j) - 0.5 * (shift_a[i] + shift_a[j]) * (P(i, j) - Pb(i, j));
            P(i, j) += Pb(i, j);
        }
    }
}

double DFTB2::Workspace::launch_3ob(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                                    bool with_stress, std::vector<double>& out_dq, std::array<double, 6>& out_stress,
                                    double& out_residual, int& out_iterations, EnergyTerms& out_terms, Runtime* host,
                                    const internal::DftbImages* images, const double* guess,
                                    const LaunchContext* mounted)
{
    const int n_at = f.nlocal();
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    out_stress.fill(0.0);

    const auto& el = elements_3ob;
    const auto& ao0 = offsets_3ob;
    const auto& Z = spin_species;
    auto& [xb, yb, zb] = coordinates_3ob;
    const std::array xyz{f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z)};
    // Periodic bonds are already in Bohr, while the screened kernel needs Å.
    const double scale = images ? 1. : units::kAngstromInBohr;
    for (int k = 0; k < 3; ++k)
    {
        for (int a = 0; a < n_at; ++a)
            coordinates_3ob[k][a] = xyz[k][a] * scale;
    }
    const int n_ao = ao0.back();
    // The molecular charge kernel has no cutoff. Standalone calls register
    // a list on the unwrapped positions without any periodic copies.
    const PairList* molecule = nullptr;
    std::optional<NeighborList<>> neighbor;
    std::optional<FramePairs> snapshot;
    if (owner->multiplicity_ > 1 || owner->imported_set())
    {
        if (mounted)
        {
            molecule = mounted->runtime.md.full_pair_list;
        }
        else
        {
            Frame positions(n_at);
            positions.box = Box{};
            double diameter2 = 0.;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                const auto* column = f.span(key).data();
                std::copy_n(column, n_at, positions.span(key).data());
                const auto [lo, hi] = std::minmax_element(column, column + n_at);
                const double span = static_cast<double>(*hi) - *lo;
                diameter2 += span * span;
            }
            neighbor.emplace(std::sqrt(diameter2) * 1.001 + .01, .01);
            snapshot.emplace(positions, *neighbor);
            molecule = snapshot->context().runtime.md.full_pair_list;
        }
        if (!molecule || molecule->inum != n_at)
            throw std::runtime_error("DFTB2: register a full NeighborList covering the entire molecule");
    }
    auto res = scc_3ob(pairs, tol, max_iter, mix_beta, host, images, guess, molecule);
    const double energy = res.energy_ha * units::kHartreeInEv;
    out_terms = {res.e_band_ha * units::kHartreeInEv, res.e_scc_ha * units::kHartreeInEv,
                 res.e_rep_ha * units::kHartreeInEv};
    out_residual = res.residual;
    out_iterations = res.iterations;
    out_dq.assign(mix_in.begin(), mix_in.begin() + n_at);

    // One post-SCC pair contraction serves both F and σ: the virial is the
    // same bond terms as the gradient (no multi-SCC strain-FD product path).
    if (with_forces || with_stress)
    {
        if (!force_3ob || !force_3ob->fits(n_ao, res.n_occ))
        {
            throw std::invalid_argument("DFTB2(ThreeOb): rebuild after "
                                        "changing the basis or occupation");
        }
        if (mesh_3ob)
        {
            mesh_3ob->weight_density();
        }
        else if (owner->multiplicity_ > 1)
        {
            open_shell_force_densities_3ob(*force_3ob);
        }
        else if (filling)
        {
            filling->density(*res.C, force_3ob->W, true);
        }
        else
        {
            internal::weighted_density(*res.C, *res.eps, n_ao, res.n_occ, 2., force_3ob->W, force_3ob->scaled);
        }
        analytic_forces_3ob(*force_3ob, n_at, el, ao0, Z, xb, yb, zb, out_dq, fx, fy, fz, with_forces,
                            with_stress ? out_stress.data() : nullptr, f.box.volume(), nullptr, dV, P, nullptr,
                            mesh_3ob ? &*mesh_3ob : nullptr, images, molecule, owner->imported_set());
        if (gamma_3ob)
        {
            // Bond stress is already intensive. The charge kernel adds a
            // strain derivative in eV with the same paired shear convention.
            std::array<double, 6> strain{};
            gamma_3ob->add_gradient(out_dq.data(), with_forces ? fx : nullptr, fy, fz,
                                    with_stress ? strain.data() : nullptr, images);
            if (with_stress)
            {
                for (int v = 0; v < 6; ++v)
                    out_stress[v] -= strain[v] / f.box.volume();
            }
        }
    }
    return energy + internal::dftb2::add_field(owner->electric_field_, out_dq, xyz[0].data(), xyz[1].data(),
                                               xyz[2].data(), f.box.volume(), with_forces, force,
                                               with_stress ? out_stress.data() : nullptr);
}

} // namespace ATV::cpu::semiempirical
