/// @file src/cpu/semiempirical/gfn1.cpp
/// GFN1-xTB energy and analytic nuclear forces (H/C/N/O/P/S).
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_geometry.h"
#include "gfn1_lattice.h"
#include "gfn1_mixing.h"
#include "gfn1_predictor.h"
#include "gfn1_symmetry.h"
#include "gfn_born.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <spdlog/fmt/fmt.h>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV::cpu::semiempirical
{
namespace
{
using ATV::electronic::internal::kPairRangeBohr;
using ATV::electronic::internal::kShortRangeBohr;
using ATV::electronic::internal::kSwitchWidthBohr;

using basis_data::kGfn1D3a1;
using basis_data::kGfn1D3a2;
using basis_data::kGfn1D3k1;
using basis_data::kGfn1D3s6;
using basis_data::kGfn1D3s8;
using basis_data::kGfn1GExp;
using basis_data::kGfn1RepKExp;
using internal::Gfn1System;

using internal::basis::element_row;
using internal::basis::hscale_pair;
using internal::basis::Shell;

constexpr internal::PairTerms kPairTerms{kGfn1GExp, kGfn1D3k1, kGfn1RepKExp, kShortRangeBohr};

} // namespace

namespace internal
{
void prepare_basis(Gfn1System& sys, const int* type, int n_at, int charge, int multiplicity)
{
    sys.el.resize(static_cast<std::size_t>(n_at));
    BigInt n_elec = -static_cast<BigInt>(charge);
    BigInt capacity = 0;
    for (int a = 0; a < n_at; ++a)
    {
        sys.el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += sys.el[a]->n_val;
        capacity += 2 * static_cast<BigInt>(sys.el[a]->n_ao);
    }
    if (n_elec < 0 || n_elec > capacity)
        throw std::invalid_argument("GFN1: charge puts electron count outside orbital capacity");
    if (multiplicity < 1)
        throw std::invalid_argument("GFN1: multiplicity must be positive");
    sys.unpaired = multiplicity - 1;
    if (sys.unpaired > n_elec || (n_elec - sys.unpaired) % 2 != 0 || sys.unpaired > capacity - n_elec)
    {
        throw std::invalid_argument("GFN1: multiplicity incompatible with "
                                    "electron count or orbital capacity");
    }
    sys.n_occ = static_cast<int>((n_elec - sys.unpaired) / 2);

    place_shells(sys);
    // The parameter is for positive charge, q here is electron excess.
    for (auto& sh : sys.sh)
        sh.gam3 = -sh.gam3;
}

void update_geometry(Gfn1System& sys, const StorageReal* x, const StorageReal* y, const StorageReal* z, const int* type,
                     double length, const std::array<double, 3>& field)
{
    place_atoms(sys, x, y, z, type, length, kPairTerms, hscale_pair, field);
}

} // namespace internal

namespace
{
struct SccOut
{
    double entropy = 0, electron_count = 0;
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    linalg::RealMatrix P;
    linalg::RealMatrix W;
    std::vector<double> q;
    std::vector<double> V;
};

struct ThermalScc
{
    Gfn1System sys;
    SccOut out;
    std::optional<internal::GfnBorn> solvent;
    double solvation = 0;
    std::unique_ptr<internal::ChargeMixer> mixer;
    std::vector<double> q_out, q_at, ao_shift;
    std::vector<double> field_shift;
    std::vector<std::size_t> ao_atom;
    linalg::RealMatrix H;
    linalg::RealVector energies;
    std::unique_ptr<internal::FactoredOrbitals> orbitals;
    std::unique_ptr<internal::Gfn1Filling> filling;
    internal::Gfn1Predictor predictor;
    int overlap_band = 0;
    double target = 0, tolerance = 0;
    double shell_boost = 0, relaxation = 0;
    internal::SccResidual criterion{out.residual, tolerance};
    SccDriver scc;

    void prepare()
    {
        const int n = sys.n_ao;
        predictor.resize(n);
        orbitals = std::make_unique<internal::FactoredOrbitals>(n);
        energies.resize({static_cast<std::size_t>(n)});
        for (auto* matrix : {&H, &out.P, &out.W})
            matrix->resize(sys.S.shape());
        ao_atom.resize(n);
        for (const auto& shell : sys.sh)
            std::fill_n(ao_atom.begin() + shell.ao0, shell.nao, shell.atom);
        ao_shift.resize(n);
        q_out.resize(sys.n_sh);
        q_at.resize(sys.n_at);
        field_shift.resize(sys.n_at);
        out.V.resize(sys.n_sh);
        out.q.resize(sys.n_sh);
        mixer = std::make_unique<internal::ChargeMixer>(0.4, internal::gfn1_history_depth(sys.n_sh));
        mixer->reset(sys.n_sh, 0.4);
        using ATV::scc::Phase;
        using internal::SccStep;
        scc.on(Phase::shift)
            .add(SccStep{Phase::shift, "scc_shift", [this] {
                             auto& q = out.q;
                             std::ranges::fill(q_at, 0.);
                             for (int i = 0; i < sys.n_sh; ++i)
                             {
                                 q_at[static_cast<std::size_t>(sys.sh[static_cast<std::size_t>(i)].atom)] +=
                                     q[static_cast<std::size_t>(i)];
                             }
                             auto& V = out.V;
                             for (int i = 0; i < sys.n_sh; ++i)
                             {
                                 double v = 0;
                                 for (int j = 0; j < sys.n_sh; ++j)
                                 {
                                     v += sys.gamma[static_cast<std::size_t>(i) * sys.n_sh + j] *
                                          q[static_cast<std::size_t>(j)];
                                 }
                                 const int ia = sys.sh[static_cast<std::size_t>(i)].atom;
                                 v += sys.sh[static_cast<std::size_t>(i)].gam3 * q_at[static_cast<std::size_t>(ia)] *
                                      q_at[static_cast<std::size_t>(ia)];
                                 V[static_cast<std::size_t>(i)] = v + field_shift[ia];
                             }
                             if (solvent)
                             {
                                 const auto potential = solvent->potential(q_at);
                                 for (int i = 0; i < sys.n_sh; ++i)
                                     V[i] -= potential[sys.sh[i].atom];
                             }
                             // Expand each shell shift once, then stream contiguous AO columns.
                             for (int i = 0; i < sys.n_sh; ++i)
                             {
                                 const Shell& sh = sys.sh[i];
                                 std::fill_n(ao_shift.data() + sh.ao0, sh.nao, V[i]);
                             }
                             for (int j = 0; j < sys.n_ao; ++j)
                             {
                                 for (int i = 0; i < sys.n_ao; ++i)
                                     H(i, j) = sys.H0(i, j) + 0.5 * (ao_shift[i] + ao_shift[j]) * sys.S(i, j);
                             }
                         }});
        scc.on(Phase::diagonalize).add(SccStep{Phase::diagonalize, "scc_diagonalize", [this] {
                                                   // A predictor iteration can never satisfy SccResidual.
                                                   tolerance = predictor.active() ? 0. : target;
                                                   if (predictor.active())
                                                   {
                                                       predictor.density(sys.S, H, energies, *filling, out.P, out.W);
                                                       return;
                                                   }
                                                   orbitals->diagonalize(H, energies, [this](const auto& spectrum) {
                                                       filling->fill(spectrum);
                                                       return filling->active_columns();
                                                   });
                                                   orbitals->backtransform(H, filling->active_columns());
                                                   filling->density(H, out.P, false, overlap_band);
                                               }});
        scc.on(Phase::charges).add(SccStep{Phase::charges, "scc_charges", [this] {
                                               auto& q = out.q;
                                               out.electron_count = 0;
                                               for (int i = 0; i < sys.n_sh; ++i)
                                               {
                                                   const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                                                   double pop = 0;
                                                   for (int ia = 0; ia < si.nao; ++ia)
                                                   {
                                                       const int mu = si.ao0 + ia;
                                                       const int end = std::min(sys.n_ao, mu + overlap_band + 1);
                                                       for (int nu = std::max(0, mu - overlap_band); nu < end; ++nu)
                                                           pop += out.P(nu, mu) * sys.S(nu, mu);
                                                   }
                                                   out.electron_count += pop;
                                                   // Electron excess Δn = pop − n0 (DFTB2 / GFN2 SCC).
                                                   q_out[static_cast<std::size_t>(i)] = pop - si.n0;
                                               }
                                               out.residual = 0;
                                               for (int i = 0; i < sys.n_sh; ++i)
                                               {
                                                   const auto shell = static_cast<std::size_t>(i);
                                                   const double delta = std::fabs(q_out[shell] - q[shell]);
                                                   // Preserve invalid inputs for SccResidual::accepts().
                                                   if (!std::isfinite(delta))
                                                   {
                                                       out.residual = delta;
                                                       break;
                                                   }
                                                   out.residual = std::max(out.residual, delta);
                                               }
                                           }});
        scc.on(Phase::mix).add(SccStep{Phase::mix, "scc_mix", [this] { mix(); }});
        scc.add_criterion_ref(criterion);
    }
    // Mayer extension of the Wiberg index. Reduce the AO matrix
    // (PS) .* (PS)^T by atom, including entries beyond the support of S.
    // After the gradient, H0 and W are available as scratch matrices.
    void bond_orders(std::span<double> orders)
    {
        using linalg::internal::gemm;
        const int n = sys.n_ao;
        const std::size_t atoms = sys.n_at;
        auto& ps = sys.H0;
        std::ranges::fill(orders, 0.);
        const auto accumulate = [&](const linalg::RealMatrix& density) {
            // Restrict the contraction index to the measured overlap band.
            const int block = overlap_band == n - 1 ? n : 128;
            for (int j = 0; j < n; j += block)
            {
                const int width = std::min(block, n - j);
                const int first = std::max(0, j - overlap_band);
                const int end = std::min(n, j + width + overlap_band);
                gemm('N', 'N', n, width, end - first, 1., &density(0, first), n, &sys.S(first, j), n, 0., &ps(0, j), n);
            }
            for (int mu = 0; mu < n; ++mu)
            {
                const auto a = ao_atom[mu];
                for (int nu = 0; nu < mu; ++nu)
                {
                    const auto b = ao_atom[nu];
                    if (a == b)
                        continue;
                    const double term = ps(mu, nu) * ps(nu, mu);
                    orders[a * atoms + b] += term;
                    orders[b * atoms + a] += term;
                }
            }
        };
        accumulate(out.P);
        if (sys.unpaired)
        {
            // P = P_alpha + P_beta. Adding the spin-density contraction
            // gives twice the sum of the two separate spin contractions.
            const int active = filling->active_columns();
            for (int j = 0; j < active; ++j)
            {
                const double spin = filling->spin_occupation(j);
                for (int i = 0; i < n; ++i)
                    ps(i, j) = spin * H(i, j);
            }
            gemm('N', 'T', n, n, active, 1., ps.data(), n, H.data(), n, 0., out.W.data(), n);
            accumulate(out.W);
        }
    }

    void mix()
    {
        if (criterion.accepts())
        {
            out.q = q_out;
            return;
        }
        // Approximate each atom's on-site Coulomb block by η 11ᵀ (atomic
        // units). Apply (1+b)(I+bη 11ᵀ)^-1 to the residual in O(shells),
        // b = 1-β. Neutral shell contrasts retain the factor 1+b, while
        // harder atoms take a smaller monopole step. Project the correction
        // onto zero total charge. Only the raw residual judges convergence.
        double drift = 0;
        for (int a = 0; a < sys.n_at; ++a)
        {
            const int first = sys.atom_sh0[a];
            const int end = sys.atom_sh0[a + 1];
            double sum = 0;
            for (int i = first; i < end; ++i)
                sum += q_out[i] - out.q[i];
            const double eta = sys.el[a]->gam;
            const double shift = (1 + shell_boost) * eta * sum / (1 + shell_boost * eta * (end - first));
            drift += sum - (end - first) * shift;
            for (int i = first; i < end; ++i)
                q_out[i] += shell_boost * (q_out[i] - out.q[i] - shift);
        }
        const double correction = shell_boost * drift / sys.n_sh;
        for (double& q : q_out)
            q -= correction;
        out.q = mixer->next(out.q, q_out);
        if (predictor.active())
        {
            predictor.advance(out.residual);
            if (!predictor.active())
                mixer->reset(sys.n_sh, relaxation);
        }
    }
    void solve(Runtime& host, int max_iter, double tol, double mix_beta, bool want_grad)
    {
        if (max_iter < 0 || !std::isfinite(tol) || !(tol > 0))
            throw std::invalid_argument("GFN1: invalid SCC budget or tolerance");
        target = tol;
        relaxation = mix_beta;
        predictor.start(sys, max_iter);
        auto& q = out.q;
        std::ranges::fill(q, 0.);
        mixer->reset(sys.n_sh, mix_beta);
        shell_boost = 1 - mix_beta; // Neutral relaxation 1 - (1 - β)².
        // S = L L^T is independent of the SCC charge shifts.
        orbitals->factor(sys.S);
        // Measure exact support once. Wide panels cost more than dense SYRK.
        overlap_band = 0;
        for (int j = 0; j < sys.n_ao; ++j)
        {
            for (int i = sys.n_ao - 1; i > j + overlap_band; --i)
            {
                if (sys.S(i, j) != 0.)
                {
                    overlap_band = i - j;
                    break;
                }
            }
        }
        if (overlap_band + 128 >= sys.n_ao / 2)
            overlap_band = sys.n_ao - 1;
        out.residual = 0;
        out.iterations = static_cast<int>(scc.run_nested(host.context(), host.frame(), max_iter));
        if (!scc.converged())
        {
            throw std::runtime_error(fmt::format("GFN1: SCC did not converge in {} iterations (residual {:.12e} "
                                                 "e >= tol {:.12e}); raise max_iter or lower the mixing fraction",
                                                 max_iter, out.residual, tol));
        }

        // H0 and its derivatives can extend beyond nonzero overlaps.
        if (overlap_band < sys.n_ao - 1)
            filling->density(H, out.P, false);
        // At fixed N the occupation derivative cancels against -T dS.
        if (want_grad)
            filling->density(H, out.W, true);
        out.entropy = filling->entropy();

        double e_h0 = 0;
        for (int mu = 0; mu < sys.n_ao; ++mu)
        {
            for (int nu = 0; nu < sys.n_ao; ++nu)
                e_h0 += out.P(mu, nu) * sys.H0(mu, nu);
        }
        double e2 = 0;
        for (int i = 0; i < sys.n_sh; ++i)
        {
            for (int j = 0; j < sys.n_sh; ++j)
            {
                e2 += 0.5 * q[static_cast<std::size_t>(i)] * sys.gamma[static_cast<std::size_t>(i) * sys.n_sh + j] *
                      q[static_cast<std::size_t>(j)];
            }
        }
        std::ranges::fill(q_at, 0.);
        for (int i = 0; i < sys.n_sh; ++i)
            q_at[static_cast<std::size_t>(sys.sh[static_cast<std::size_t>(i)].atom)] += q[static_cast<std::size_t>(i)];
        double e3 = 0;
        for (int a = 0; a < sys.n_at; ++a)
        {
            const int s0 = sys.atom_sh0[static_cast<std::size_t>(a)];
            const double qa = q_at[static_cast<std::size_t>(a)];
            e3 += (1.0 / 3.0) * sys.sh[static_cast<std::size_t>(s0)].gam3 * qa * qa * qa;
        }
        solvation = solvent ? solvent->energy(q_at) : 0.;
        const double e_field = std::inner_product(q_at.begin(), q_at.end(), field_shift.begin(), 0.);
        out.energy_eh = e_h0 + e2 + e3 + solvation + e_field;
    }
};

} // namespace

struct GFN1::Workspace
{
    ThermalScc thermal;
    std::optional<internal::Gfn1Lattice> lattice;
    gpw::D3MolecularWorkspace d3;
    std::vector<std::array<double, 3>> forces, grad_ha_bohr;
    std::optional<Runtime> local;
    std::optional<Runtime::ScopedFrame> binding;
    std::exception_ptr invalid_basis;
    double length = 1, energy = 1, force = 1, charge = 1;

    double evaluate(const LaunchContext& ctx, const GFN1& method, bool want_grad)
    {
        auto& f = ctx.frame;
        const int* type = f.span(kAtom_atomic_number);
        const int n_at = f.nlocal();
        if (invalid_basis)
            std::rethrow_exception(invalid_basis);
        if (n_at != thermal.sys.n_at || !std::equal(d3.z.begin(), d3.z.end(), type))
            throw std::runtime_error("GFN1: rebuild after changing species");
        auto& sys = thermal.sys;
        const auto& field = method.electric_field();
        double pair_energy = 0;
        if (lattice)
        {
            pair_energy = lattice->geometry(ctx, sys, d3, grad_ha_bohr, want_grad);
        }
        else
        {
            update_geometry(sys, f.span(kAtom_x), f.span(kAtom_y), f.span(kAtom_z), type, length, field);
            if (thermal.solvent)
                thermal.solvent->update(ctx, d3.z, sys.xyz, want_grad);
            // q_at is electron excess. Its conjugate potential +F dot R enters
            // both the SCC Hamiltonian and the overlap derivative through out.V.
            // The remaining dipole about the AO midpoint is already in H0.
            for (int a = 0; a < n_at; ++a)
                thermal.field_shift[a] = std::inner_product(field.begin(), field.end(), sys.xyz[a].begin(), 0.);
        }
        thermal.solve(local ? *local : *ctx.runtime.exec.runtime, method.max_iter(), method.tol(), method.mix_beta(),
                      want_grad);
        if (lattice)
        {
            const auto& out = thermal.out;
            if (want_grad)
                lattice->gradient(sys, out.P, out.W, out.V, out.q, grad_ha_bohr);
            return (out.energy_eh + pair_energy) * units::kHartreeInEv;
        }
        const double e_rep = repulsive_energy(sys, kPairTerms);
        // The compact table lacks C and N. Use the full molecular BJ
        // references.
        d3.pos = sys.xyz;
        double e_disp = 0;
        d3.evaluate(gpw::d3_molecular_reference(), kGfn1D3s6, kGfn1D3s8, kGfn1D3a1, kGfn1D3a2, kShortRangeBohr,
                    kPairRangeBohr, e_disp, forces, nullptr, kSwitchWidthBohr);
        if (want_grad)
        {
            const auto& out = thermal.out;
            nuclear_gradient(sys, out.P, out.W, out.V, out.q, type, kPairTerms, hscale_pair, grad_ha_bohr, field);
            if (thermal.solvent)
                thermal.solvent->add_gradient(sys.xyz, grad_ha_bohr);
            internal::Gfn1Symmetry symmetry{};
            for (int k = 0; k < 3; ++k)
            {
                auto [lo, hi] =
                    std::ranges::minmax_element(sys.xyz, [k](const auto& a, const auto& b) { return a[k] < b[k]; });
                symmetry.center[k] = 0.5 * ((*lo)[k] + (*hi)[k]);
            }
            // A uniform field can break the symmetry of the nuclear positions.
            unsigned group = field == std::array<double, 3>{} ? 0xff : 1;
            for (int i = 0; i < n_at && group != 1; ++i)
            {
                unsigned row = 0;
                for (int j = 0; j < n_at; ++j)
                {
                    if (type[i] == type[j])
                        row |= symmetry.matches(sys.xyz[i].data(), sys.xyz[j].data());
                }
                group &= row;
            }
            for (int a = 0; a < n_at; ++a)
            {
                for (int k = 0; k < 3; ++k)
                    grad_ha_bohr[a][k] += thermal.q_at[a] * field[k] - forces[a][k];
            }
            for (int a = 0; a < n_at; ++a)
                symmetry.project(group, sys.xyz[a].data(), grad_ha_bohr[a].data());
        }
        return (thermal.out.energy_eh + e_rep + e_disp) * units::kHartreeInEv;
    }
};

GFN1::GFN1(int charge, int multiplicity, double electronic_temperature, DftbBoundary boundary)
    : SccControls("GFN1", 250, 0.4), charge_(charge), multiplicity_(multiplicity),
      electronic_temperature_(electronic_temperature), boundary_(boundary)
{
    if (boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice)
        throw std::invalid_argument("GFN1: unknown boundary");
    if (boundary == DftbBoundary::lattice && charge != 0)
        throw std::invalid_argument("GFN1 lattice requires a neutral cell");
    electronic::internal::Gfn1Fermi::width(electronic_temperature);
}

void GFN1::set_solvation(std::optional<Solvation> model)
{
    if (auto* gbsa = model ? std::get_if<GBSA>(&*model) : nullptr)
    {
        if (!gbsa->solvent)
            throw std::invalid_argument("GFN1: choose a fitted GBSA solvent by name");
        const auto& fit = internal::GfnBorn::gbsa_parameters(*gbsa->solvent, internal::GbsaFit::gfn1);
        // Accept either the named input or a previously retrieved GFN1 fit.
        GBSA named{*gbsa->solvent};
        const bool original = *gbsa == named;
        named.dielectric = fit.dielectric;
        named.probe_radius = fit.probe_angstrom;
        named.radii.erase(9); // GFN1 has no fluorine basis.
        if (!original && *gbsa != named)
            throw std::invalid_argument("GFN1: use the fitted GBSA parameters without changes");
        *gbsa = std::move(named);
    }
    if (solvation_ == model)
        return;
    if (model && boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN1 solvation requires the cluster boundary");
    if (work_)
        throw std::logic_error("GFN1: set solvation before build");
    solvation_ = std::move(model);
    reach_.reset();
    clear_results_();
}

// The molecular reaction field has no distance cutoff. The standalone driver registers a full list
// spanning the bounding box in electronic length units.
void GFN1::prepare_cutoff_(const Frame& frame)
{
    reach_.reset();
    if (!solvation_ || frame.nlocal() < 1)
        return;
    clear_results_();
    reach_ = internal::molecular_cutoff(frame);
}

ATV::electronic::EnergyResult GFN1::calc_energy(Frame& frame)
{
    prepare_cutoff_(frame);
    return Semiempirical::calc_energy(frame);
}

void GFN1::calc_forces(Frame& frame)
{
    prepare_cutoff_(frame);
    Semiempirical::calc_forces(frame);
}

std::array<double, 6> GFN1::calc_stress(Frame& frame)
{
    if (!provides_system_stress())
        throw std::invalid_argument("GFN1 stress requires lattice boundary");
    evaluate_alone_(frame, false, true);
    const auto run = units::has_frame_units(frame) ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                                                                      units::reduced_reference(frame))
                                                   : units::PhysicalUnits::from_style("electronic");
    const auto length = run.length();
    const units::Conversion pressure(run.energy() / (length * length * length), run.pressure());
    auto stress = frame.meta.get(kStress);
    for (auto& value : stress)
        value = pressure(value / frame.box.volume());
    return stress;
}

void GFN1::set_electric_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("GFN1: electric field components must be finite");
    if (field == electric_field_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN1: a nonzero electric field requires the cluster boundary");
    electric_field_ = field;
    clear_results_();
}

double GFN1::last_homo_lumo_gap() const
{
    if (n_alpha_ == 0 || n_alpha_ >= orbital_energies_.size())
        return std::numeric_limits<double>::quiet_NaN();
    return orbital_energies_[n_alpha_] - orbital_energies_[n_alpha_ - 1];
}

void GFN1::clear_results_()
{
    Semiempirical::clear_results_();
    mutable_scc_iterations_() = 0;
    orbital_energies_.clear();
    occupations_.clear();
    bond_orders_.clear();
    n_alpha_ = 0;
    electron_count_ = 0;
    entropy_ = 0;
    scc_residual_ = 0;
}

void GFN1::prepare_neighbor_cell(const Frame& frame) const
{
    if (boundary_ != DftbBoundary::lattice)
        return;
    // Every displacement has an image in the centred parallelepiped.
    // Include its farthest corner and pad for the strict CSR cutoff.
    double radius = 0.;
    for (double j : {-0.5, 0.5})
    {
        for (double k : {-0.5, 0.5})
            radius = std::max(radius, frame.box.to_cartesian({0.5, j, k}).norm());
    }
    const double length = work_ ? work_->length : 1.;
    lattice_reach_ = std::max(kPairRangeBohr / units::kAngstromInBohr / length,
                              radius * (1 + 16 * std::numeric_limits<StorageReal>::epsilon()));
}

std::optional<double> GFN1::native_neighbor_cutoff_() const
{
    if (boundary_ == DftbBoundary::lattice)
        return kPairRangeBohr / units::kAngstromInBohr;
    return reach_;
}

std::span<const GhostField> GFN1::declare_ghosts() const
{
    static constexpr std::array fields{GhostField::read_each_step(kAtom_x, "GFN1"),
                                       GhostField::read_each_step(kAtom_y, "GFN1"),
                                       GhostField::read_each_step(kAtom_z, "GFN1")};
    if (boundary_ != DftbBoundary::lattice)
        return {};
    return fields;
}

void GFN1::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (work_ && work_->lattice && has_input_change(changes, InputChange::Cell))
        work_->lattice->prepare(ctx.frame.box);
}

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
    if (as_neighbor_consumer())
    {
        // The orbital basis and its shell offsets belong to the build order.
        if (auto* sort = ctx.runtime.md.atom_sort)
            sort->disable();
    }
    if (solvation_)
    {
        if (const auto* alpb = std::get_if<ALPB>(&*solvation_))
            w.thermal.solvent.emplace(internal::AlpbFit::gfn1, alpb->solvent(), n);
        else
            w.thermal.solvent.emplace(std::get<GBSA>(*solvation_).solvent.value(), n, internal::GbsaFit::gfn1);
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

void GFN1::launch(const LaunchContext& ctx)
{
    clear_results_();
    std::optional<cpu::internal::OpenPositions> open;
    if (boundary_ == DftbBoundary::cluster)
        open.emplace(ctx.frame);
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN1: empty frame");
    if (!work_)
        throw std::logic_error("GFN1: build before launch");
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = ctx.forces_requested;
    const bool do_stress = ctx.stress_requested && provides_system_stress();
    internal_energy_ = work_->evaluate(ctx, *this, do_f || do_stress);
    auto& thermal = work_->thermal;
    const auto& out = thermal.out;
    solvation_ev_ = thermal.solvation * units::kHartreeInEv;
    // Only a full diagonalization can pass SccResidual. The eigenvalues
    // include the virtual levels even when only occupied vectors were transformed.
    occupations_ = thermal.filling->occupations();
    n_alpha_ = thermal.sys.n_occ + thermal.sys.unpaired;
    orbital_energies_.resize(thermal.energies.size());
    constexpr double ev_per_hartree = 1. / basis_data::kXtbEvInHartree;
    for (std::size_t i = 0; i < orbital_energies_.size(); ++i)
        orbital_energies_[i] = thermal.energies[i] * ev_per_hartree;
    auto& charges = mutable_charges_();
    charges.resize(n_at);
    bond_orders_.resize(charges.size() * charges.size());
    thermal.bond_orders(bond_orders_);
    for (int i = 0; i < n_at; ++i)
        charges[i] = -thermal.q_at[i];
    auto charge_column = f.span(kAtom_charge);
    for (int i = 0; i < n_at; ++i)
        charge_column[i] = charges[i] * work_->charge;
    electron_count_ = out.electron_count;
    entropy_ = out.entropy;

    set_energy_ev_(internal_energy_ - thermal.filling->ts_eh() * units::kHartreeInEv);
    accept_results_(f);
    scc_residual_ = out.residual;
    mutable_scc_iterations_() = out.iterations;
    f.meta.get(kEnergy) += energy_ev_() * work_->energy;
    f.meta.get(kEnergyElectronic) += energy_ev_() * work_->energy;

    if (do_stress && work_->lattice)
    {
        auto& virial = f.meta.get(kStress);
        const auto& strain = work_->lattice->strain();
        for (std::size_t k = 0; k < strain.size(); ++k)
            virial[k] -= strain[k] * units::kHartreeInEv * work_->energy;
    }
    if (do_f)
    {
        const double fac = units::kHartreePerBohrInEvPerAngstrom * work_->force;
        const auto& grad_ha_bohr = work_->grad_ha_bohr;
        for (int a = 0; a < n_at; ++a)
        {
            fx[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-grad_ha_bohr[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace ATV::cpu::semiempirical
