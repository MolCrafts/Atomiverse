/// @file src/cpu/semiempirical/ipea.cpp
/// IPEA-xTB energy, analytic nuclear forces, and ΔSCC VIP/VEA (H/B/C/N/O/F/Si/P/S/Cl/Br/I).
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/dynamics/atom_sort.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn1_mixing.h"
#include "xtb_bond_orders.h"
#include "xtb_dispersion.h"
#include "xtb_input.h"
#include "xtb_qm_rows.h"
#include "xtb_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "atomiverse/cpu/semiempirical/internal/ipea_cubic.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include "atomiverse/semiempirical/nddo_parameters.h"

namespace ATV::cpu::semiempirical
{
namespace
{
using internal::Gfn1Filling;
using internal::basis::Shell;

using basis_data::IpeaElement;
using basis_data::kIpeaD3a1;
using basis_data::kIpeaD3a2;
using basis_data::kIpeaD3k1;
using basis_data::kIpeaD3s6;
using basis_data::kIpeaD3s8;
using basis_data::kIpeaElements;
using basis_data::kIpeaEtempK;
using basis_data::kIpeaGExp;
using basis_data::kIpeaKd;
using basis_data::kIpeaKdiff;
using basis_data::kIpeaKEn;
using basis_data::kIpeaKp;
using basis_data::kIpeaKs;
using basis_data::kIpeaKsp;
using basis_data::kIpeaRepKExp;
using basis_data::kIpeaShiftEv;

constexpr double kHa2eV = units::kHartreeInEv;

const IpeaElement& element_row(int z)
{
    for (const auto& kIpeaElement : kIpeaElements)
    {
        if (kIpeaElement.z == z)
            return kIpeaElement;
    }
    throw std::runtime_error("IPEA: unsupported element Z=" + std::to_string(z) +
                             ". Use H/B/C/N/O/F/Si/P/S/Cl/Br/I or extend basis_data/ipea_tables.h.");
}

double kshell(int la, int lb)
{
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kIpeaKsp;
    constexpr std::array factors{kIpeaKs, kIpeaKp, kIpeaKd};
    return 0.5 * (factors.at(la) + factors.at(lb));
}

double hscale_pair(const IpeaElement& ea, int ish, const IpeaElement& eb, int jsh)
{
    const bool va = ea.valence[ish];
    const bool vb = eb.valence[jsh];
    const int la = ea.ang[ish];
    const int lb = eb.ang[jsh];
    if (va && vb)
    {
        const double den = (ea.en - eb.en) * (ea.en - eb.en);
        return kshell(la, lb) * (1.0 + kIpeaKEn * den);
    }
    if (va && !vb)
        return 0.5 * (kshell(la, la) + kIpeaKdiff);
    if (!va && vb)
        return 0.5 * (kshell(lb, lb) + kIpeaKdiff);
    return kIpeaKdiff;
}

struct IpeaSystem : internal::ShellSystem<IpeaElement>
{
    long long n_elec = 0;
    std::vector<std::array<double, 3>> moments;

    [[nodiscard]] int pairs(int delta, int multiplicity) const
    {
        const auto electrons = n_elec + delta;
        const int unpaired = multiplicity - 1;
        if (delta == -1 && electrons == 0 && !unpaired)
            return 0;
        return ATV::semiempirical::internal::nddo_alpha_count<std::runtime_error>(
                   electrons, unpaired, n_ao, "IPEA: too few electrons for multiplicity",
                   "IPEA: electron count and multiplicity have incompatible parity",
                   "IPEA: spin population exceeds orbital capacity") -
               unpaired;
    }
};

constexpr internal::PairTerms kPairTerms{kIpeaGExp, kIpeaD3k1, kIpeaRepKExp, std::numeric_limits<double>::infinity()};

void prepare_basis(IpeaSystem& sys, const int* type, int n_at, int charge)
{
    sys.el.resize(static_cast<std::size_t>(n_at));
    sys.n_elec = -static_cast<long long>(charge);
    for (int a = 0; a < n_at; ++a)
    {
        sys.el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        sys.n_elec += sys.el[static_cast<std::size_t>(a)]->n_val;
    }
    place_shells(sys);
    sys.moments.resize(static_cast<std::size_t>(sys.n_ao) * (sys.n_ao - 1) / 2);
}

std::optional<int> daughter_spin(int parent, bool enabled, std::optional<int> requested)
{
    if (!enabled)
    {
        if (requested)
            throw std::invalid_argument("IPEA: omit daughter multiplicity when disabled");
        return std::nullopt;
    }
    const int spin = requested.value_or(parent == 1 ? 2 : parent - 1);
    if (spin < 1 || std::abs(spin - parent) != 1)
        throw std::invalid_argument("IPEA: daughter multiplicity must be positive and differ by one");
    return spin;
}

struct SccOut
{
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    linalg::RealMatrix P;
    linalg::RealMatrix W;
    std::vector<double> q;
    std::vector<double> V;
};

} // namespace

struct IPEA::Workspace
{
    IpeaSystem sys;
    internal::FactoredOrbitals solver;
    internal::XtbInput input;
    std::optional<internal::XtbQmRows> qm;
    gpw::D3MolecularWorkspace d3;
    std::vector<std::array<double, 3>> forces, gradient;
    std::vector<double> q_at, q_out, ao_shift;
    Gfn1Filling filling;
    std::vector<double> equilibrium_q, parent_q;
    std::vector<double> parent_levels, parent_occupations;
    std::optional<std::size_t> parent_alpha;
    std::optional<Frame> equilibrium;
    double length = 1.;
    internal::ChargeMixer mixer;
    linalg::RealMatrix C;
    linalg::RealVector eps;
    SccOut out;
    std::vector<double> parent_orders;
    std::array<double, 3> parent_dipole{};

    Workspace(IpeaSystem basis, const int* type, double beta)
        : sys(std::move(basis)), solver(sys.n_ao), forces(sys.n_at), gradient(sys.n_at), q_at(sys.n_at),
          q_out(sys.n_sh), ao_shift(sys.n_ao),
          filling(sys.n_ao, 0, Gfn1Filling::HartreeWidth{kIpeaEtempK * Gfn1Filling::reference_kb_eh}),
          parent_q(sys.n_sh), parent_levels(sys.n_ao), parent_occupations(sys.n_ao),
          mixer(beta, internal::gfn1_history_depth(sys.n_sh))
    {
        mixer.reset(sys.n_sh, beta);
        d3.resize(sys.n_at);
        std::copy_n(type, sys.n_at, d3.z.begin());
        out.q.resize(sys.n_sh);
        out.V.resize(sys.n_sh);
        C.resize(sys.S.shape());
        eps.resize({static_cast<std::size_t>(sys.n_ao)});
        out.P.resize(sys.S.shape());
        out.W.resize(sys.S.shape());
        parent_orders.resize(static_cast<std::size_t>(sys.n_at) * sys.n_at);
    }

    void parent_observables(bool open_shell);
    double electrostatic(const std::vector<double>& x);
    double solve(const IPEA& method, int delta, int multiplicity, bool want_grad, Runtime* host);
};

/// x = population − reference = −q. Return the electrostatic energy and
/// keep its derivative in out.V for both H and the overlap force.
double IPEA::Workspace::electrostatic(const std::vector<double>& x)
{
    double energy = 0;
    std::ranges::fill(q_at, 0.);
    for (int i = 0; i < sys.n_sh; ++i)
        q_at[sys.sh[i].atom] += x[i];
    for (int i = 0; i < sys.n_sh; ++i)
    {
        const auto& shell = sys.sh[i];
        const double v = shell_potential(sys, i, x);
        energy += 0.5 * x[i] * v;
        out.V[i] = v + internal::IpeaCubic{shell.gam3}.potential(q_at[shell.atom]);
    }
    for (int a = 0; a < sys.n_at; ++a)
        energy += internal::IpeaCubic{sys.sh[sys.atom_sh0[a]].gam3}.energy(q_at[a]);
    return energy;
}

double IPEA::Workspace::solve(const IPEA& method, int delta, int multiplicity, bool want_grad, Runtime* host)
{
    filling.reset_counts(sys.pairs(delta, multiplicity), multiplicity - 1);
    const double tol = method.tol();
    const int max_iter = method.max_iter();
    mixer.reset(sys.n_sh, method.mix_beta());
    auto& q = out.q;
    // The first ion diagonalization fills the parent Hamiltonian with the
    // changed spin counts. Each ion has its own fresh mixer history.
    if (delta != 0)
    {
        q = parent_q;
    }
    else if (!equilibrium_q.empty())
    {
        q = equilibrium_q;
    }
    else
    {
        std::ranges::fill(q, 0.);
    }
    auto& V = out.V;
    double previous = std::numeric_limits<double>::infinity();
    double best_residual = std::numeric_limits<double>::infinity();
    int stalled = 0;
    SccDriver scc;
    scc.energy_tol_ = 1e-8; // Hartree
    const SccOutcome outcome = scc.solve(
        host, max_iter, tol,
        [&] {
            electrostatic(q);
            for (int i = 0; i < sys.n_sh; ++i)
                std::fill_n(ao_shift.data() + sys.sh[i].ao0, sys.sh[i].nao, V[i]);
            for (int j = 0; j < sys.n_ao; ++j)
            {
                for (int i = 0; i < sys.n_ao; ++i)
                    C(i, j) = sys.H0(i, j) + 0.5 * (ao_shift[i] + ao_shift[j]) * sys.S(i, j);
            }
        },
        [&] {
            solver.diagonalize(C, eps, [&](const auto& spectrum) {
                filling.fill(spectrum);
                return filling.active_columns();
            });
            solver.backtransform(C, filling.active_columns());
            filling.density(C, out.P, false);
        },
        [&] {
            for (int i = 0; i < sys.n_sh; ++i)
            {
                const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                double pop = 0;
                for (int ia = 0; ia < si.nao; ++ia)
                {
                    for (int nu = 0; nu < sys.n_ao; ++nu)
                        pop += out.P(nu, si.ao0 + ia) * sys.S(nu, si.ao0 + ia);
                }
                q_out[static_cast<std::size_t>(i)] = pop - si.n0;
            }
            out.residual = 0;
            for (int i = 0; i < sys.n_sh; ++i)
            {
                out.residual = std::max(out.residual,
                                        std::fabs(q_out[static_cast<std::size_t>(i)] - q[static_cast<std::size_t>(i)]));
            }
            out.energy_eh = electrostatic(q_out) - filling.ts_eh();
            for (std::size_t i = 0; i < out.P.size(); ++i)
                out.energy_eh += out.P.data()[i] * sys.H0.data()[i];
            scc.set_residual(out.residual);
            scc.energy_change_ = std::abs(out.energy_eh - previous);
        },
        [&] { q = q_out; },
        [&] {
            // Pulay extrapolation can trap a strongly polarizing ion at a
            // nonzero residual. After a full history without improvement,
            // take damped steps while the free energy decreases. Resume
            // extrapolation once the residual improves or descent stops.
            if (out.residual < best_residual || (stalled >= mixer.depth() && out.energy_eh >= previous))
            {
                best_residual = out.residual;
                stalled = 0;
            }
            else if (++stalled >= mixer.depth())
            {
                mixer.reset(sys.n_sh, method.mix_beta());
            }
            previous = out.energy_eh;
            q = mixer.next(q, q_out);
        });
    out.iterations = outcome.iterations;
    if (!outcome.converged)
    {
        throw std::runtime_error("IPEA: SCC did not converge in " + std::to_string(max_iter) +
                                 " iterations (residual " + std::to_string(out.residual) +
                                 " e, energy tolerance 1e-8 Eh, tol " + std::to_string(tol) +
                                 "); raise max_iter or lower the mixing fraction");
    }

    // At fixed spin counts the entropy derivative cancels occupation response.
    if (want_grad)
        filling.density(C, out.W, true);
    return out.energy_eh;
}

IPEA::IPEA(int charge, int multiplicity) : SccControls("IPEA", 250, 0.4), charge_(charge), multiplicity_(multiplicity)
{
    if (multiplicity < 1)
        throw std::invalid_argument("IPEA: multiplicity must be positive");
}

void IPEA::set_compute_vip(bool enabled, std::optional<int> daughter_multiplicity)
{
    vip_multiplicity_ = daughter_spin(multiplicity_, enabled, daughter_multiplicity);
    vip_ = std::numeric_limits<double>::quiet_NaN();
}

void IPEA::set_compute_vea(bool enabled, std::optional<int> daughter_multiplicity)
{
    vea_multiplicity_ = daughter_spin(multiplicity_, enabled, daughter_multiplicity);
    vea_ = std::numeric_limits<double>::quiet_NaN();
}

IPEA::~IPEA() = default;
IPEA::IPEA(IPEA&&) noexcept = default;
IPEA::IPEA(const IPEA& other)
    : Semiempirical(other), QmEvaluator(other), SccControls(other),
      workspace_(other.workspace_ ? std::make_unique<Workspace>(*other.workspace_) : nullptr),
      scc_residual_(other.scc_residual_), vip_(other.vip_), vea_(other.vea_), charge_(other.charge_),
      multiplicity_(other.multiplicity_), vip_multiplicity_(other.vip_multiplicity_),
      vea_multiplicity_(other.vea_multiplicity_)
{
}

std::span<const double> IPEA::last_orbital_energies() const
{
    if (!workspace_ || !workspace_->parent_alpha)
        return {};
    return workspace_->parent_levels;
}

std::span<const double> IPEA::last_occupations() const
{
    if (!workspace_ || !workspace_->parent_alpha)
        return {};
    return workspace_->parent_occupations;
}

double IPEA::last_homo_lumo_gap() const
{
    if (!workspace_ || !workspace_->parent_alpha)
        return std::numeric_limits<double>::quiet_NaN();
    const auto alpha = *workspace_->parent_alpha;
    const auto& levels = workspace_->parent_levels;
    if (alpha == 0 || alpha >= levels.size())
        return std::numeric_limits<double>::quiet_NaN();
    return levels[alpha] - levels[alpha - 1];
}

void IPEA::clear_orbitals_() noexcept
{
    if (workspace_)
        workspace_->parent_alpha.reset();
}

void IPEA::clear_results_() noexcept
{
    Semiempirical::clear_results_();
    clear_orbitals_();
    vip_ = vea_ = std::numeric_limits<double>::quiet_NaN();
    scc_residual_ = 0;
    mutable_scc_iterations_() = 0;
}

std::span<const double> IPEA::last_bond_orders() const
{
    if (last_charges().empty())
        return {};
    return workspace_->parent_orders;
}

std::array<double, 3> IPEA::last_dipole() const
{
    if (last_charges().empty())
        throw std::logic_error("IPEA: call calc_energy or calc_forces before reading the molecular dipole");
    return workspace_->parent_dipole;
}

void IPEA::Workspace::parent_observables(bool open_shell)
{
    // q_at holds electron excesses. Subtract the electronic moment
    // about each AO midpoint from the Mulliken point-charge dipole.
    parent_dipole.fill(0.);
    for (int a = 0; a < sys.n_at; ++a)
    {
        for (std::size_t k = 0; k < parent_dipole.size(); ++k)
            parent_dipole[k] -= q_at[a] * sys.xyz[a][k];
    }
    const int n = sys.n_ao;
    std::size_t index = 0;
    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < mu; ++nu)
        {
            const double weight = 2. * out.P(nu, mu);
            const auto& moment = sys.moments[index++];
            for (std::size_t k = 0; k < parent_dipole.size(); ++k)
                parent_dipole[k] -= weight * moment[k];
        }
    }
    // After the gradient W can hold PS. Each ion rebuilds P.
    auto& ps = out.W;
    std::ranges::fill(parent_orders, 0.);
    const auto accumulate = [&] {
        linalg::internal::gemm('N', 'N', n, n, n, 1., out.P.data(), n, sys.S.data(), n, 0., ps.data(), n);
        internal::accumulate_wiberg(ps, sys, parent_orders);
    };
    accumulate();
    if (open_shell)
    {
        internal::spin_density(filling, C, ps, out.P);
        accumulate();
    }
}

void IPEA::prepare(const BuildContext& qm_ctx)
{
    const cpu::internal::FrameEvaluation evaluation(*this);
    internal::XtbQmRows qm(qm_ctx.frame, native_neighbor_cutoff_(qm_ctx.frame));
    build({qm.runtime(), qm_ctx.frame});
    workspace_->qm.emplace(std::move(qm));
}

void IPEA::evaluate(const LaunchContext& qm_ctx)
{
    const cpu::internal::FrameEvaluation evaluation(*this);
    if (!workspace_ || !workspace_->qm)
        throw std::logic_error("IPEA: prepare the private QM frame before evaluation");
    workspace_->qm->evaluate(*this, qm_ctx, native_neighbor_cutoff_(qm_ctx.frame));
}

std::optional<double> IPEA::native_neighbor_cutoff_(Frame& frame) const
{
    if (frame.nlocal() < 1)
        throw std::invalid_argument("IPEA: empty frame");
    const cpu::internal::OpenPositions open(frame);
    return molecular_cutoff_(frame, "IPEA");
}

void IPEA::build(const BuildContext& ctx)
{
    clear_results_();
    const int n = ctx.frame.nlocal();
    if (n < 1)
        throw std::invalid_argument("IPEA: empty frame");
    const auto type = ctx.frame.span(kAtom_atomic_number);
    IpeaSystem basis;
    prepare_basis(basis, type.data(), n, charge_);
    (void)basis.pairs(0, multiplicity_);
    if (!ctx.runtime.exec.runtime && !ctx.runtime.md.full_pair_list)
        throw std::invalid_argument("IPEA requires a registered full NeighborList");
    if (auto* sort = ctx.runtime.md.atom_sort)
        sort->disable();
    workspace_ = std::make_unique<Workspace>(std::move(basis), type.data(), mix_beta());

    auto& w = *workspace_;
    w.input.save(ctx);
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        const auto from =
            units::PhysicalUnits::from_style(units::frame_profile(ctx.frame), units::reduced_reference(ctx.frame));
        w.length = units::convert(1., from.length(), units::PhysicalUnits::from_style("electronic").length());
    }
    // At build the vibration driver has R0 but no published neighbor rows.
    // Keep R0 for the common SCC seed of both displacement signs.
    if (const auto* host = ctx.runtime.exec.runtime; host && host->active_kind() == PhaseKind::Vib)
    {
        w.equilibrium.emplace(ctx.frame);
        w.equilibrium_q.reserve(w.sys.n_sh);
    }
}

void IPEA::destroy(const DestroyContext& ctx)
{
    if (workspace_)
        workspace_->input.restore(ctx.frame);
}

void IPEA::launch(const LaunchContext& ctx)
{
    clear_results_();
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("IPEA: empty frame");
    const auto type = f.span(kAtom_atomic_number);
    if (!workspace_ || n_at != workspace_->sys.n_at ||
        !std::equal(workspace_->d3.z.begin(), workspace_->d3.z.end(), type.data()))
        throw std::logic_error("IPEA: rebuild after changing atom count or species");
    auto& w = *workspace_;
    auto& sys = w.sys;
    if (vip_multiplicity_)
        (void)sys.pairs(-1, *vip_multiplicity_);
    if (vea_multiplicity_)
        (void)sys.pairs(1, *vea_multiplicity_);
    sys.rows.read(ctx, "IPEA");
    w.input.check(ctx, sys.rows, w.length, sys.points);
    if (w.equilibrium && w.equilibrium_q.empty())
        w.input.check({ctx.runtime, *w.equilibrium}, sys.rows, w.length, sys.points);
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch_native_({ctx.runtime, native, ctx.stage, ctx.step, ctx.forces_requested, ctx.stress_requested});
        });
        accept_results_(ctx.frame);
        return;
    }
    launch_native_(ctx);
}

void IPEA::launch_native_(const LaunchContext& ctx)
{
    const cpu::internal::OpenPositions open(ctx.frame);
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    const auto type = f.span(kAtom_atomic_number);
    auto& w = *workspace_;
    auto& sys = w.sys;
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = ctx.forces_requested;
    if (w.equilibrium && w.equilibrium_q.empty())
    {
        auto& ref = *w.equilibrium;
        const cpu::internal::OpenPositions reference(ref);
        place_atoms(sys, ref.span(kAtom_x), ref.span(kAtom_y), ref.span(kAtom_z), type, w.length, kPairTerms,
                    hscale_pair);
        w.solver.factor(sys.S);
        w.solve(*this, 0, multiplicity_, false, nullptr);
        w.equilibrium_q = w.out.q;
    }
    place_atoms(sys, x, y, z, type, 1., kPairTerms, hscale_pair, {}, sys.moments);
    w.solver.factor(sys.S);
    auto* host = ctx.runtime.exec.runtime;
    const double parent = w.solve(*this, 0, multiplicity_, do_f, host);
    auto& d3 = w.d3;
    auto& forces = w.forces;
    const double dispersion =
        internal::molecular_dispersion(sys, d3, {kIpeaD3s6, kIpeaD3s8, kIpeaD3a1, kIpeaD3a2}, forces);
    const double residual = w.out.residual;
    const int iterations = w.out.iterations;
    w.parent_q = w.out.q;
    // The ion solves overwrite both the full spectrum and the thermal filling.
    w.parent_occupations = w.filling.occupations();
    for (std::size_t i = 0; i < w.parent_levels.size(); ++i)
        w.parent_levels[i] = w.eps[i] * kHa2eV;
    // Consume the parent density before reusing the SCC buffers for ions.
    if (do_f)
        nuclear_gradient(sys, w.out.P, w.out.W, w.out.V, w.out.q, type, kPairTerms, hscale_pair, w.gradient);
    w.parent_observables(multiplicity_ > 1);
    // Geometry-only repulsion and D3 cancel in both vertical differences.
    const double vip = vip_multiplicity_
                           ? (w.solve(*this, -1, *vip_multiplicity_, false, host) - parent) * kHa2eV - kIpeaShiftEv
                           : std::numeric_limits<double>::quiet_NaN();
    if (vea_multiplicity_)
        vea_ = (parent - w.solve(*this, 1, *vea_multiplicity_, false, host)) * kHa2eV - kIpeaShiftEv;
    vip_ = vip;
    set_energy_ev_((parent + repulsive_energy(sys, kPairTerms) + dispersion) * kHa2eV);
    scc_residual_ = residual;
    mutable_scc_iterations_() = iterations;
    f.meta.get(kEnergy) += energy_ev_();
    f.meta.get(kEnergyElectronic) += energy_ev_();
    auto& charges = mutable_charges_();
    charges.assign(static_cast<std::size_t>(n_at), 0.);
    for (int i = 0; i < sys.n_sh; ++i)
        charges[sys.sh[i].atom] -= w.parent_q[i];
    std::copy_n(charges.data(), n_at, f.span(kAtom_charge).data());
    if (do_f)
    {
        const auto& gradient = w.gradient;
        const double fac = units::kHartreePerBohrInEvPerAngstrom;
        for (int a = 0; a < n_at; ++a)
        {
            fx[a] += static_cast<AccReal>((forces[a][0] - gradient[a][0]) * fac);
            fy[a] += static_cast<AccReal>((forces[a][1] - gradient[a][1]) * fac);
            fz[a] += static_cast<AccReal>((forces[a][2] - gradient[a][2]) * fac);
        }
    }
    accept_results_(f);
    w.parent_alpha = sys.pairs(0, multiplicity_) + (multiplicity_ - 1);
}

} // namespace ATV::cpu::semiempirical
