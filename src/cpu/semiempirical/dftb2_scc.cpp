/// @file src/cpu/semiempirical/dftb2_scc.cpp
/// @brief Charge loop of DFTB2 at Γ, closed and open shell, and the launch of the mio path.
#include "dftb2_forces.h"
#include "dftb2_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

Occupancy resolve_occupancy(double n_elec, int multiplicity)
{
    if (multiplicity < 1)
        throw std::runtime_error("DFTB2: multiplicity must be >= 1");
    if (std::fabs(n_elec - std::round(n_elec)) > 1e-9)
        throw std::runtime_error("DFTB2: non-integer valence electron count");
    const int n_e = static_cast<int>(std::lround(n_elec));
    if (n_e < 0)
        throw std::runtime_error("DFTB2: negative electron count after charge");
    const int n_unpaired = multiplicity - 1;
    if ((n_e - n_unpaired) % 2 != 0 || n_e < n_unpaired)
    {
        throw std::runtime_error("DFTB2: charge/multiplicity inconsistent with "
                                 "valence electron count");
    }
    Occupancy occ;
    occ.n_alpha = (n_e + n_unpaired) / 2;
    occ.n_beta = (n_e - n_unpaired) / 2;
    occ.unrestricted = (multiplicity > 1) || (n_e % 2 != 0);
    return occ;
}

void require_scc_converged(bool converged, double residual, double tol, int max_iter)
{
    if (converged)
        return;
    throw std::runtime_error(
        std::format("DFTB2: SCC did not converge in {} iterations (residual {:.6e} e > tol {:.6e} e). "
                    "Raise max_iter or lower the mixing fraction.",
                    max_iter, residual, tol));
}

double spin_energy(const std::vector<double>& spin_w_ev, const std::vector<double>& mspin)
{
    double energy = 0;
    for (std::size_t a = 0; a < mspin.size(); ++a)
        energy += 0.5 * spin_w_ev[a] * mspin[a] * mspin[a];
    return energy;
}

} // namespace ATV::cpu::semiempirical::internal::dftb2

namespace ATV::cpu::semiempirical
{
using basis_data::DftbElementRow;
using internal::build_density;
using internal::ps_diagonal;
using internal::trace_product;
using internal::weighted_density;
using internal::dftb2::analytic_forces_kmesh;
using internal::dftb2::analytic_forces_stress;
using internal::dftb2::apply_shift;
using internal::dftb2::build_gamma;
using internal::dftb2::build_h0_s;
using internal::dftb2::element_row;
using internal::dftb2::EnergyTerms;
using internal::dftb2::Occupancy;
using internal::dftb2::repulsive_energy;
using internal::dftb2::require_scc_converged;
using internal::dftb2::resolve_occupancy;
using internal::dftb2::SccResult;
using internal::dftb2::spin_energy;

namespace
{
void sum_shells(const std::vector<int>& offsets, const std::vector<double>& values, std::vector<double>& totals)
{
    totals.assign(offsets.size() - 1, 0.);
    for (std::size_t a = 0; a < totals.size(); ++a)
    {
        for (int i = offsets[a]; i < offsets[a + 1]; ++i)
            totals[a] += values[i];
    }
}
} // namespace

const double* DFTB2::Workspace::mio_atomic_shift(const std::vector<double>& dq, const double* probe_shift)
{
    // GBSA and +U are mutually exclusive. Both shift every shell on an atom equally.
    if (!solvent)
        return probe_shift;
    if (owner->shell_resolved_scc_)
        sum_shells(charge_offsets, dq, solvent_dq);
    const auto& atomic_dq = owner->shell_resolved_scc_ ? solvent_dq : dq;
    for (int a = 0; a < gamma_atoms; ++a)
        dV[a] = reaction.potential(atomic_dq, a);
    return dV.data();
}

double DFTB2::Workspace::charge_residual(const internal::GammaLattice& gam,
                                         const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                                         const std::vector<double>& dq, std::vector<double>& output,
                                         bool unrestricted) const
{
    double error = 0.;
    for (int a = 0; a < static_cast<int>(el.size()); ++a)
    {
        const int first = gam.first_site(a);
        const int end = gam.first_site(a + 1);
        for (int site = first; site < end; ++site)
        {
            const int begin = ao0[a] + (site - first);
            const int limit = site + 1 == end ? ao0[a + 1] : begin + 1;
            double alpha = 0.;
            double beta = 0.;
            for (int i = begin; i < limit; ++i)
            {
                alpha += ps_diag[i];
                if (unrestricted)
                    beta += ps_diag_beta[i];
            }
            output[site] = alpha + beta - (owner->shell_resolved_scc_ ? reference[site] : el[a]->n_val);
            error = std::max(error, std::abs(output[site] - dq[site]));
        }
    }
    return error;
}

double DFTB2::Workspace::spin_residual(const std::vector<int>& ao0, const std::vector<double>& mspin,
                                       std::vector<double>& output) const
{
    std::ranges::fill(output, 0.0);
    for (int a = 0; a < static_cast<int>(ao0.size()) - 1; ++a)
    {
        for (int i = ao0[a]; i < ao0[a + 1]; ++i)
            output[shells ? shells->ao_shell[i] : a] += ps_diag[i] - ps_diag_beta[i];
    }
    double error = 0.;
    for (std::size_t i = 0; i < mspin.size(); ++i)
        error = std::max(error, std::abs(output[i] - mspin[i]));
    return error;
}

void DFTB2::set_electric_field(const std::array<double, 3>& field)
{
    for (double component : field)
    {
        if (!std::isfinite(component))
            throw std::invalid_argument("DFTB2: electric field components must be finite [V/Å]");
    }
    if (range_separation_ && field != std::array<double, 3>{})
        throw std::invalid_argument("LC-DFTB does not support an electric field");
    if (field == electric_field_)
        return;
    if (boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB2: a uniform electric field needs boundary=cluster");
    electric_field_ = field;
    reset_predictor();
    invalidate_results();
}

SccResult DFTB2::Workspace::scc_energy_restricted(int n_at, int n_ao, int n_occ,
                                                  const std::vector<const DftbElementRow*>& el,
                                                  const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                                  const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                                  const internal::GammaLattice& gam, double tol, int max_iter,
                                                  double mix_beta, const double* dq_guess, Runtime* host,
                                                  const double* probe_shift)
{
    if (n_occ > n_ao)
        throw std::runtime_error("DFTB2: n_occ exceeds basis size");
    prepare_gamma(n_at, n_ao, false);
    pairs = n_occ;
    build_h0_s(n_at, n_ao, el, ao0, type, x, y, z, box, gam.periodic(), H0, S, gam.molecular_rows());

    const auto n = static_cast<std::size_t>(gam.size());
    // A neutral start is only the *default* guess; an MD caller can hand over
    // an extrapolated Δq from previous steps, which is what makes the SCC
    // cheap without changing where it converges.
    std::vector<double> dq(n, 0.0);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    std::vector<double> dq_out(onsite ? 0 : n, 0.0);
    eigen->factor(S);
    const auto& C = H;
    double scc_residual = 0;
    int iterations = 0;
    mixer.reset(onsite ? onsite->packed_size() : n, mix_beta);
    if (onsite)
        onsite->seed(dq);

    auto& scc = *this;
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol,
        [&] {
            const auto* atomic_shift = mio_atomic_shift(dq, probe_shift);
            for (int a = 0; a < n_at; ++a)
            {
                const int first = gam.first_site(a);
                const double external = internal::dftb2::field_shift(owner->electric_field_, x[a], y[a], z[a]) +
                                        (atomic_shift ? atomic_shift[a] : 0.);
                shift_a[ao0[a]] = gam.potential(dq, first) + external;
                if (ao0[a + 1] > ao0[a] + 1)
                {
                    const double p =
                        owner->shell_resolved_scc_ ? gam.potential(dq, first + 1) + external : shift_a[ao0[a]];
                    std::fill(shift_a.begin() + ao0[a] + 1, shift_a.begin() + ao0[a + 1], p);
                }
            }
            apply_shift(H0, S, shift_a, H);
            if (onsite)
                onsite->add_shift(S, ao0, 0.5, H);
        },
        [&] {
            // At zero temperature GBSA and shell SCC only need occupied orbitals.
            if (onsite || ((solvent || owner->shell_resolved_scc_) && !filling))
            {
                eigen->diagonalize(H, eps, [n_occ](const auto&) { return n_occ; });
            }
            else
            {
                eigen->diagonalize(H, eps);
            }
            restricted_density(n_ao, n_occ, 1. / units::kHartreeInEv);
        },
        [&] {
            if (onsite)
            {
                scc.set_residual(onsite->populations(P, S, ao0));
                return;
            }
            ps_diagonal(P, S, n_ao, ps_diag);
            scc_residual = charge_residual(gam, el, ao0, dq, dq_out, false);
            scc.set_residual(scc_residual);
        },
        [&] {
            if (onsite)
            {
                onsite->update(dq, nullptr);
            }
            else
            {
                dq = dq_out;
            }
        },
        [&] {
            if (onsite)
            {
                onsite->update(dq, &mixer);
            }
            else
            {
                dq = mixer.next(dq, dq_out);
            }
        });
    iterations = outcome.iterations;
    scc_residual = outcome.residual;
    require_scc_converged(outcome.converged, scc_residual, tol, max_iter);

    const double e_scc = gam.energy(dq);
    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic(), gam.molecular_rows());
    double e_band = 0;
    if (periodic_filling)
    {
        e_band = periodic_filling->band_energy();
    }
    else
    {
        for (int o = 0; o < (filling ? n_ao : n_occ); ++o)
            e_band += (filling ? filling->occupations()[o] : 2.) * eps(o);
    }

    SccResult out;
    // E = Tr(ρH⁰) + E² + E_rep. NOT E_band − E²: the band energy is
    // Tr(ρH⁰) + Σ_A V_A q_A with the GROSS Mulliken population, so that route
    // leaves a spurious Σ_A V_A q⁰_A which is linear in Δq.
    out.energy = trace_product(P, H0) + e_scc + e_rep;
    if (onsite)
        out.energy += onsite->energy();
    out.e_band = e_band;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = scc_residual;
    out.iterations = iterations;
    out.dq = std::move(dq);
    out.spin.assign(static_cast<std::size_t>(n_at), 0.0);
    out.C = &C;
    out.eps = &eps;
    out.n_occ = n_occ;
    return out;
}

int DFTB2::Workspace::spin_density(linalg::RealMatrix& h, linalg::RealVector& spectrum, linalg::RealMatrix& density,
                                   int count, int offset)
{
    const int n_ao = static_cast<int>(spectrum.size());
    int active = count;
    if (spin_occupations.empty())
    {
        eigen->diagonalize(h, spectrum);
    }
    else
    {
        const double width = owner->electronic_temperature_ * units::kB_ev_per_k;
        auto occ = std::span(spin_occupations).subspan(offset, n_ao);
        eigen->diagonalize(h, spectrum, [&](const auto& energies) {
            spin_entropy += internal::Gfn1Filling::channel({energies.data(), energies.size()}, width, count, 1, occ);
            active = n_ao;
            while (active && occ[active - 1] == 0)
                --active;
            return active;
        });
        // Absorb sqrt(f) into each column once. Both P and the Pulay
        // matrix W then use the same thermally weighted orbitals.
        for (int j = 0; j < active; ++j)
        {
            const double scale = std::sqrt(occ[j]);
            for (int i = 0; i < n_ao; ++i)
                h(i, j) *= scale;
        }
    }
    eigen->backtransform(h, active);
    build_density(h, n_ao, active, 1., density);
    return active;
}

SccResult DFTB2::Workspace::scc_energy_unrestricted(int n_at, int n_ao, int n_alpha, int n_beta,
                                                    const std::vector<const DftbElementRow*>& el,
                                                    const std::vector<int>& ao0, const int* type, const StorageReal* x,
                                                    const StorageReal* y, const StorageReal* z, const cpu::Box& box,
                                                    const internal::GammaLattice& gam, double tol, int max_iter,
                                                    double mix_beta, const double* dq_guess, const double* spin_guess,
                                                    const std::vector<double>& spin_w_ev, Runtime* host,
                                                    const double* probe_shift)
{
    if (n_alpha > n_ao || n_beta > n_ao)
        throw std::runtime_error("DFTB2: n_alpha/n_beta exceeds basis size");

    prepare_gamma(n_at, n_ao, true);
    build_h0_s(n_at, n_ao, el, ao0, type, x, y, z, box, gam.periodic(), H0, S, gam.molecular_rows());

    const auto n = static_cast<std::size_t>(gam.size());
    std::vector<double> dq(n, 0.0);
    const auto ns = mix_in.size() - n;
    std::vector<double> atomic_in;
    std::vector<double> atomic_out;
    auto& mspin = shells ? shell_in : atomic_in;
    auto& mspin_out = shells ? shell_out : atomic_out;
    mspin.assign(ns, 0.0);
    mspin_out.resize(ns);
    if (dq_guess)
        std::copy(dq_guess, dq_guess + n, dq.begin());
    if (spin_guess)
        std::copy(spin_guess, spin_guess + ns, mspin.begin());
    std::vector<double> dq_out(n, 0.0);

    // Place each atom’s share on its outer shell. Fixed spin counts and
    // affine mixing preserve the total magnetization.
    if (!spin_guess && n_alpha != n_beta)
    {
        const auto m_tot = static_cast<double>(n_alpha - n_beta);
        for (int a = 0; a < n_at; ++a)
            mspin[shells ? shells->offset[a + 1] - 1 : a] = m_tot / static_cast<double>(n_at);
    }

    // dq and m are coupled by the same density: mix them as one vector.
    mixer.reset(n + ns, mix_beta);
    auto& Pa = P;
    auto& Ha = H;
    // Both spins share S throughout SCC. Their Hamiltonians are rebuilt
    // each iteration, so retain the occupied orbitals in place for forces.
    eigen->factor(S);
    const bool thermal = !spin_occupations.empty();
    int active_a = n_alpha;
    int active_b = n_beta;
    const SccOutcome outcome = solve(
        host, max_iter, tol,
        [&] {
            if (shells)
                shells->contract(mspin);
            const auto* atomic_shift = mio_atomic_shift(dq, probe_shift);
            for (int a = 0; a < n_at; ++a)
            {
                const int first = gam.first_site(a);
                const double external = internal::dftb2::field_shift(owner->electric_field_, x[a], y[a], z[a]) +
                                        (atomic_shift ? atomic_shift[a] : 0.);
                double charge_shift = gam.potential(dq, first) + external;
                for (int i = ao0[a]; i < ao0[a + 1]; ++i)
                {
                    if (owner->shell_resolved_scc_ && i == ao0[a] + 1)
                        charge_shift = gam.potential(dq, first + 1) + external;
                    const double spin_shift = shells ? shells->shift[shells->ao_shell[i]] : spin_w_ev[a] * mspin[a];
                    shift_a[i] = charge_shift + spin_shift;
                    shift_b[i] = charge_shift - spin_shift;
                }
            }
            apply_shift(H0, S, shift_a, Ha);
            apply_shift(H0, S, shift_b, Hb);
        },
        [&] {
            spin_entropy = 0;
            active_a = spin_density(Ha, eps, Pa, n_alpha, 0);
            active_b = spin_density(Hb, eps_beta, Pb, n_beta, n_ao);
        },
        [&] {
            ps_diagonal(Pa, S, n_ao, ps_diag);
            ps_diagonal(Pb, S, n_ao, ps_diag_beta);
            const double charge_error = charge_residual(gam, el, ao0, dq, dq_out, true);
            const double spin_error = spin_residual(ao0, mspin, mspin_out);
            set_residual(std::max(charge_error, spin_error));
        },
        [&] {
            dq = dq_out;
            mspin = mspin_out;
        },
        [&] {
            std::ranges::copy(dq, mix_in.begin());
            std::ranges::copy(mspin, mix_in.begin() + gam.size());
            std::ranges::copy(dq_out, mix_out.begin());
            std::ranges::copy(mspin_out, mix_out.begin() + gam.size());
            const auto& mixed = mixer.next(mix_in, mix_out);
            std::copy_n(mixed.begin(), n, dq.begin());
            std::copy_n(mixed.begin() + gam.size(), ns, mspin.begin());
        });
    require_scc_converged(outcome.converged, outcome.residual, tol, max_iter);

    const double e_scc = gam.energy(dq);
    double e_spin = 0;
    if (shells)
    {
        shells->contract(mspin);
        for (std::size_t i = 0; i < ns; ++i)
            e_spin += 0.5 * mspin[i] * shells->shift[i];
    }
    else
    {
        e_spin = spin_energy(spin_w_ev, mspin);
    }

    const double e_rep = repulsive_energy(n_at, type, x, y, z, box, el, gam.periodic(), gam.molecular_rows());
    double e_band = 0;
    for (int o = 0; o < active_a; ++o)
        e_band += eps(o) * (thermal ? spin_occupations[o] : 1.);
    for (int o = 0; o < active_b; ++o)
        e_band += eps_beta(o) * (thermal ? spin_occupations[n_ao + o] : 1.);

    SccResult out;
    // E = Tr(ρH⁰) + E² + E_spin + E_rep (same convention as the restricted
    // path): Tr(ρ^σ H^σ) carries Σ_A V_A q_A on the GROSS population.
    out.energy = trace_product(Pa, H0) + trace_product(Pb, H0) + e_scc + e_spin + e_rep;
    out.e_band = e_band;
    out.e_scc = e_scc;
    out.e_rep = e_rep;
    out.residual = outcome.residual;
    out.iterations = outcome.iterations;
    out.dq = std::move(dq);
    if (!shells)
        out.spin = std::move(mspin);
    out.Ca = &Ha;
    out.Cb = &Hb;
    out.eps_a = &eps;
    out.eps_b = &eps_beta;
    out.n_alpha = active_a;
    out.n_beta = active_b;
    out.unrestricted = true;
    return out;
}

SccResult DFTB2::Workspace::scc_total(int n_at, int n_ao, const Occupancy& occ,
                                      const std::vector<const DftbElementRow*>& el, const std::vector<int>& ao0,
                                      const int* type, const StorageReal* x, const StorageReal* y, const StorageReal* z,
                                      const cpu::Box& box, const internal::GammaLattice& gam, double tol, int max_iter,
                                      double mix_beta, const double* dq_guess, const double* spin_guess,
                                      const ATV::electronic::MonkhorstPack& k_points,
                                      const std::vector<double>& spin_w_ev, Runtime* host, const double* probe_shift)
{
    const bool multi_k = !k_points.is_gamma_only();
    if (multi_k)
    {
        if (occ.unrestricted)
        {
            return scc_energy_unrestricted_kmesh(n_at, n_ao, occ.n_alpha, occ.n_beta, el, ao0, type, x, y, z, box, gam,
                                                 tol, max_iter, mix_beta, dq_guess, spin_guess, k_points, spin_w_ev,
                                                 host);
        }
        return scc_energy_restricted_kmesh(n_at, n_ao, occ.n_alpha, el, ao0, type, x, y, z, box, gam, tol, max_iter,
                                           mix_beta, dq_guess, k_points, host);
    }
    if (!occ.unrestricted)
    {
        return scc_energy_restricted(n_at, n_ao, occ.n_alpha, el, ao0, type, x, y, z, box, gam, tol, max_iter, mix_beta,
                                     dq_guess, host, probe_shift);
    }
    return scc_energy_unrestricted(n_at, n_ao, occ.n_alpha, occ.n_beta, el, ao0, type, x, y, z, box, gam, tol, max_iter,
                                   mix_beta, dq_guess, spin_guess, spin_w_ev, host, probe_shift);
}

void DFTB2::Workspace::store_mio_populations(const SccResult& res, bool displaced, std::vector<double>& out_dq,
                                             std::vector<double>& out_spin)
{
    if (owner->shell_resolved_scc_)
    {
        sum_shells(charge_offsets, res.dq, out_dq);
        if (!displaced)
        {
            shell_dq = res.dq;
            auto& populations = owner->last_shell_populations_;
            populations.resize(shell_dq.size());
            for (std::size_t i = 0; i < shell_dq.size(); ++i)
                populations[i] = shell_dq[i] + reference[i];
        }
    }
    else
    {
        out_dq = res.dq;
    }
    if (!shells)
    {
        out_spin = res.spin;
    }
    else if (!displaced)
    {
        // Displaced +U probes need only charges. Sum the accepted shell
        // populations directly into the atomic output reserved at setup.
        sum_shells(shells->offset, shell_in, out_spin);
    }
}

double DFTB2::Workspace::launch_mio(const cpu::Frame& f, double tol, int max_iter, double mix_beta, bool with_forces,
                                    bool with_stress, int charge, int multiplicity,
                                    const ATV::electronic::MonkhorstPack& k_points, bool periodic, double ewald_cutoff,
                                    double ewald_accuracy, const double* dq_guess, const double* spin_guess,
                                    const std::vector<double>& spin_w_ev, std::vector<double>& out_dq,
                                    std::vector<double>& out_spin, std::array<double, 6>& out_stress,
                                    double& out_residual, int& out_iterations, EnergyTerms& out_terms, Runtime* host,
                                    const std::array<std::vector<StorageReal>, 3>* positions, const PairList* neighbors)
{
    const int n_at = f.nlocal();
    const int* type = spin_species.data();
    // The SK and Ewald image bounds assume central-cell positions. Direct
    // calls can start many cells away. Keep the caller's image flags intact.
    const bool standalone_lattice = periodic && host == nullptr && positions == nullptr;
    if (standalone_lattice)
    {
        copy_positions(f);
        positions = &probe_positions;
    }
    const StorageReal* x = positions ? (*positions)[0].data() : f.span(kAtom_x).data();
    const StorageReal* y = positions ? (*positions)[1].data() : f.span(kAtom_y).data();
    const StorageReal* z = positions ? (*positions)[2].data() : f.span(kAtom_z).data();
    AccReal* fx = force[0].data();
    AccReal* fy = force[1].data();
    AccReal* fz = force[2].data();
    out_stress.fill(0.0);

    const bool multi_k = !k_points.is_gamma_only();

    std::vector<const DftbElementRow*> el(static_cast<std::size_t>(n_at));
    std::vector<int> ao0(static_cast<std::size_t>(n_at) + 1, 0);
    double n_elec = -static_cast<double>(charge);
    for (int a = 0; a < n_at; ++a)
    {
        el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += el[static_cast<std::size_t>(a)]->n_val;
        ao0[static_cast<std::size_t>(a) + 1] = ao0[static_cast<std::size_t>(a)] + el[static_cast<std::size_t>(a)]->n_ao;
    }
    const int n_ao = ao0[static_cast<std::size_t>(n_at)];
    if (n_ao < 1)
        throw std::runtime_error("DFTB2: no basis functions");

    const Occupancy occ = resolve_occupancy(n_elec, multiplicity);
    if (owner->shell_resolved_scc_ && !neighbors)
        throw std::invalid_argument("DFTB2: shell SCC needs a full molecular NeighborList");
    const internal::GammaLattice gam = owner->shell_resolved_scc_
                                           ? internal::GammaLattice(charge_offsets, hubbard, x, y, z, *neighbors)
                                           : build_gamma(el, x, y, z, f.box, periodic, ewald_cutoff, ewald_accuracy);
    auto res = scc_total(n_at, n_ao, occ, el, ao0, type, x, y, z, f.box, gam, tol, max_iter, mix_beta, dq_guess,
                         spin_guess, k_points, spin_w_ev, host);
    store_mio_populations(res, positions != nullptr, out_dq, out_spin);
    if (standalone_lattice)
        freeze_bands(f, gam);
    out_residual = res.residual;
    out_iterations = res.iterations;
    out_terms = {res.e_band, res.e_scc, res.e_rep};
    const double energy = res.energy;
    double* const stress = with_stress ? out_stress.data() : nullptr;

    // Multi-k: the analytic gradient (and pair virial) contracts the Bloch
    // pair (P(k), W(k)) instead of the real Γ orbitals. Open shell passes
    // the dual α/β densities for spin-resolved Pulay.
    if (multi_k)
    {
        if (with_forces || with_stress)
        {
            analytic_forces_kmesh(res, el, ao0, type, x, y, z, f.box, gam, spin_w_ev, k_points.time_reversal, fx, fy,
                                  fz, with_forces, stress);
        }
        return energy;
    }

    // Closed shell and collinear open shell take the SAME closed-form gradient
    // + pair virial: the restricted case is the α/β-degenerate limit.
    const bool have_orbitals = occ.unrestricted ? (res.Ca != nullptr) : (res.C != nullptr);
    const auto& field = owner->electric_field_;
    if (!((with_forces || with_stress) && have_orbitals))
        return energy + internal::dftb2::add_field(field, out_dq, x, y, z, f.box.volume(), false, force, nullptr);

    auto gradient = [&](const SccResult& solution, double* tensor, const double* probe_shift) {
        // The gradient uses pair derivatives and the converged densities only.
        // Reuse H0 and S after their last read in the SCC energy.
        const auto* atomic_shift = mio_atomic_shift(solution.dq, probe_shift);
        auto& Wa = H0;
        auto& Wb = S;
        if (occ.unrestricted)
        {
            weighted_density(*solution.Ca, *solution.eps_a, n_ao, solution.n_alpha, 1., Wa, scaled);
            weighted_density(*solution.Cb, *solution.eps_b, n_ao, solution.n_beta, 1., Wb, scaled);
            analytic_forces_stress(n_at, el, ao0, type, x, y, z, f.box, gam, solution.dq, solution.spin, spin_w_ev, Wa,
                                   Wb, fx, fy, fz, with_forces, tensor, P, Pb, shells ? &*shells : nullptr, field,
                                   atomic_shift);
        }
        else
        {
            // Both spin channels share half of the restricted P and W.
            if (filling)
            {
                filling->density(*solution.C, Wa, true);
                Wa *= 0.5 * units::kHartreeInEv;
            }
            else
            {
                const int active = periodic_filling ? periodic_filling->active_columns(0) : solution.n_occ;
                weighted_density(*solution.C, *solution.eps, n_ao, active, 1., Wa, scaled);
            }
            // dE_on/dS = (TP + PT)/2. The gradient subtracts Wa once per spin.
            if (onsite)
                onsite->add_shift(P, ao0, -0.25, Wa);
            const auto half_density = 0.5 * P;
            analytic_forces_stress(n_at, el, ao0, type, x, y, z, f.box, gam, solution.dq, solution.spin, spin_w_ev, Wa,
                                   Wa, fx, fy, fz, with_forces, tensor, half_density, half_density, nullptr, field,
                                   atomic_shift);
        }
    };
    gradient(res, stress, nullptr);
    if (with_stress && owner->has_hubbard_u())
    {
        // For the stationary SCC energy with an extra λ v·n, dE/dλ = v·n.
        // Interchange strain and λ derivatives, holding v = dE_U/dn fixed.
        // Two field solves give all six components including charge relaxation.
        const double step = hubbard_field(f, out_dq);
        auto probe = [&] {
            const auto shifted = scc_total(n_at, n_ao, occ, el, ao0, type, x, y, z, f.box, gam, tol, max_iter, mix_beta,
                                           out_dq.data(), out_spin.data(), k_points, spin_w_ev, host, dV.data());
            std::array<double, 6> tensor{};
            gradient(shifted, tensor.data(), dV.data());
            return tensor;
        };
        const auto plus = probe();
        for (double& v : dV)
            v = -v;
        const auto minus = probe();
        for (std::size_t i = 0; i < out_stress.size(); ++i)
            out_stress[i] += (plus[i] - minus[i]) / (2. * step);
    }

    return energy + internal::dftb2::add_field(field, out_dq, x, y, z, f.box.volume(), with_forces, force, stress);
}

} // namespace ATV::cpu::semiempirical
