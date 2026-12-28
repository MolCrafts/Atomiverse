/// @file src/cpu/semiempirical/ipea.cpp
/// IPEA-xTB energy, analytic nuclear forces, and ΔSCC VIP/VEA (organic H/C/N/O).
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/units/frame.h"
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
#include "atomiverse/cpu/semiempirical/internal/ipea_cubic.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"
#include <xtensor/generators/xbuilder.hpp>

namespace ATV {
namespace cpu {
namespace semiempirical {
namespace {
using ATV::electronic::internal::kPairRangeBohr;
using ATV::electronic::internal::kShortRangeBohr;
using ATV::electronic::internal::kSwitchWidthBohr;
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
using basis_data::kIpeaKdiff;
using basis_data::kIpeaKEn;
using basis_data::kIpeaKp;
using basis_data::kIpeaKs;
using basis_data::kIpeaKsp;
using basis_data::kIpeaNElements;
using basis_data::kIpeaRepKExp;
using basis_data::kIpeaShiftEv;

constexpr double kHa2eV = units::kHartreeInEv;

const IpeaElement& element_row(int z) {
    for (std::size_t i = 0; i < kIpeaNElements; ++i)
        if (kIpeaElements[i].z == z)
            return kIpeaElements[i];
    throw std::runtime_error(
        "IPEA: unsupported element Z=" + std::to_string(z)
        + " (static organic tables cover H/C/N/O only; add a row to "
          "basis_data/ipea_tables.h)");
}

double kshell(int la, int lb) {
    if ((la == 0 && lb == 1) || (la == 1 && lb == 0))
        return kIpeaKsp;
    const double ka = (la == 0) ? kIpeaKs : kIpeaKp;
    const double kb = (lb == 0) ? kIpeaKs : kIpeaKp;
    return 0.5 * (ka + kb);
}

double hscale_pair(const IpeaElement& ea, int ish, const IpeaElement& eb,
                   int jsh) {
    const bool va = ea.valence[ish];
    const bool vb = eb.valence[jsh];
    const int la = ea.ang[ish];
    const int lb = eb.ang[jsh];
    if (va && vb) {
        const double den = (ea.en - eb.en) * (ea.en - eb.en);
        return kshell(la, lb) * (1.0 + kIpeaKEn * den);
    }
    if (va && !vb)
        return 0.5 * (kshell(la, la) + kIpeaKdiff);
    if (!va && vb)
        return 0.5 * (kshell(lb, lb) + kIpeaKdiff);
    return kIpeaKdiff;
}

struct IpeaSystem : internal::ShellSystem<IpeaElement> {
    int n_elec = 0;
};

constexpr internal::PairTerms kPairTerms{
    kIpeaGExp, kIpeaD3k1, kIpeaRepKExp,
    std::numeric_limits<double>::infinity()};

void prepare_basis(IpeaSystem& sys, const int* type, int n_at, int charge) {
    sys.el.resize(static_cast<std::size_t>(n_at));
    double n_elec = -static_cast<double>(charge);
    for (int a = 0; a < n_at; ++a) {
        sys.el[static_cast<std::size_t>(a)] = &element_row(type[a]);
        n_elec += sys.el[static_cast<std::size_t>(a)]->n_val;
    }
    if (n_elec < 0.5 || std::fabs(n_elec - std::round(n_elec)) > 1e-9)
        throw std::runtime_error(
            "IPEA: non-integer valence electron count not supported");
    sys.n_elec = static_cast<int>(std::lround(n_elec));

    place_shells(sys);
}

void update_geometry(IpeaSystem& sys, const StorageReal* x,
                     const StorageReal* y, const StorageReal* z,
                     const int* type) {
    place_atoms(sys, x, y, z, type, 1., kPairTerms, hscale_pair);
}

/// Aufbau (kT=0) or degenerate-shell sharing (ionized ΔSCC).
///
/// The hole of the CH4 cation is shared by the three t2 orbitals (5/3 each) at
/// 300 K while the integrals keep Td degeneracy. The residual of the Stewart
/// fit and the integral cutoff splits t2 by ≫ kT, so 300 K Fermi occupation
/// collapses to 2+2+1 and drops E(N-1) by ~0.1 eV. Sharing the remaining
/// electrons equally across MOs within `deg_tol` (0.05 Eh, between intra-t2
/// noise and the ~0.23 Eh a1–t2 gap) restores the occupations 1.6667.
void occupations(const linalg::RealVector& eps, int n_ao, int n_elec,
                 double kT_ha, std::vector<double>& n) {
    std::fill(n.begin(), n.end(), 0.);
    if (n_elec < 0 || n_elec > 2 * n_ao)
        throw std::runtime_error(
            "IPEA: n_elec out of range for the AO basis (n_elec="
            + std::to_string(n_elec) + ", n_ao=" + std::to_string(n_ao) + ")");
    if (!(kT_ha > 1e-12)) {
        const int nd = n_elec / 2;
        const int rem = n_elec % 2;
        for (int i = 0; i < nd; ++i)
            n[static_cast<std::size_t>(i)] = 2.0;
        if (rem)
            n[static_cast<std::size_t>(nd)] = 1.0;
        return;
    }
    constexpr double deg_tol = 0.05; // Hartree
    int remaining = n_elec;
    int i = 0;
    while (remaining > 0 && i < n_ao) {
        int j = i + 1;
        while (j < n_ao && std::fabs(eps(j) - eps(i)) < deg_tol)
            ++j;
        const int nlev = j - i;
        const int cap = 2 * nlev;
        const int take = std::min(remaining, cap);
        const double per =
            static_cast<double>(take) / static_cast<double>(nlev);
        for (int k = i; k < j; ++k)
            n[static_cast<std::size_t>(k)] = per;
        remaining -= take;
        i = j;
    }
}

struct SccOut {
    double energy_eh = 0;
    double residual = 0;
    int iterations = 0;
    linalg::RealMatrix P;
    linalg::RealMatrix W;
    std::vector<double> q;
    std::vector<double> V;
};

} // namespace

struct IPEA::Workspace {
    IpeaSystem sys;
    internal::FactoredOrbitals solver;
    gpw::D3MolecularWorkspace d3;
    std::vector<std::array<double, 3>> forces, gradient;
    std::vector<double> q_at, q_out, occ;
    std::vector<double> equilibrium_q;
    internal::ChargeMixer mixer;
    linalg::RealMatrix H, C;
    linalg::RealVector eps;
    SccOut out;

    Workspace(IpeaSystem basis, const int* type, double beta)
        : sys(std::move(basis)), solver(sys.n_ao), forces(sys.n_at),
          gradient(sys.n_at), q_at(sys.n_at), q_out(sys.n_sh), occ(sys.n_ao),
          mixer(beta, 6) {
        mixer.reset(sys.n_sh, beta);
        d3.resize(sys.n_at);
        std::copy_n(type, sys.n_at, d3.z.begin());
        out.q.resize(sys.n_sh);
        out.V.resize(sys.n_sh);
        H.resize(sys.S.shape());
        C.resize(sys.S.shape());
        eps.resize({static_cast<std::size_t>(sys.n_ao)});
        out.P.resize(sys.S.shape());
        out.W.resize(sys.S.shape());
    }

    double solve(const IPEA& method, int electrons, double kT_ha,
                 bool want_grad, Runtime* host);
};

double IPEA::Workspace::solve(const IPEA& method, int electrons, double kT_ha,
                              bool want_grad, Runtime* host) {
    const int n = sys.n_ao;
    const double scc_tol = method.scc_tol;
    const int max_scc = method.max_scc;
    mixer.reset(sys.n_sh, method.mix_beta);
    auto& q = out.q;
    if (electrons == sys.n_elec && !equilibrium_q.empty())
        q = equilibrium_q;
    else
        std::fill(q.begin(), q.end(), 0.);
    auto& V = out.V;
    // x = population - reference = -q. Return the electrostatic energy and
    // retain its derivative for both H and the overlap force.
    auto electrostatic = [&](const std::vector<double>& x) {
        double energy = 0;
        std::fill(q_at.begin(), q_at.end(), 0.);
        for (int i = 0; i < sys.n_sh; ++i)
            q_at[sys.sh[i].atom] += x[i];
        for (int i = 0; i < sys.n_sh; ++i) {
            const auto& shell = sys.sh[i];
            double v = 0;
            for (int j = 0; j < sys.n_sh; ++j)
                v += sys.gamma[i * sys.n_sh + j] * x[j];
            energy += 0.5 * x[i] * v;
            V[i] =
                v + internal::IpeaCubic{shell.gam3}.potential(q_at[shell.atom]);
        }
        for (int a = 0; a < sys.n_at; ++a)
            energy += internal::IpeaCubic{sys.sh[sys.atom_sh0[a]].gam3}.energy(
                q_at[a]);
        return energy;
    };
    double previous = std::numeric_limits<double>::infinity();
    int occupied = 0;
    SccDriver scc;
    scc.energy_tol_ = 1e-8; // Hartree
    const SccOutcome outcome = scc.solve(
        host, max_scc, scc_tol,
        [&] {
            electrostatic(q);
            std::copy_n(sys.H0.data(), sys.H0.size(), C.data());
            for (int i = 0; i < sys.n_sh; ++i) {
                const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                for (int j = 0; j < sys.n_sh; ++j) {
                    const Shell& sj = sys.sh[static_cast<std::size_t>(j)];
                    const double vij = 0.5
                                       * (V[static_cast<std::size_t>(i)]
                                          + V[static_cast<std::size_t>(j)]);
                    for (int ia = 0; ia < si.nao; ++ia)
                        for (int ja = 0; ja < sj.nao; ++ja)
                            C(si.ao0 + ia, sj.ao0 + ja) +=
                                vij * sys.S(si.ao0 + ia, sj.ao0 + ja);
                }
            }
        },
        [&] {
            solver.diagonalize(C, eps);
            occupations(eps, n, electrons, kT_ha, occ);
            // Column-major C. Use H for C sqrt(occ).
            occupied = 0;
            while (occupied < n && occ[occupied] > 0)
                ++occupied;
            solver.backtransform(C, occupied);
            for (int j = 0; j < occupied; ++j) {
                const double weight = std::sqrt(occ[j]);
                for (int i = 0; i < n; ++i)
                    H(i, j) = C(i, j) * weight;
            }
            linalg::internal::syrk_lower('N', n, occupied, 1., H.data(), n, 0.,
                                         out.P.data(), n);
            for (int j = 0; j < n; ++j)
                for (int i = j + 1; i < n; ++i)
                    out.P(j, i) = out.P(i, j);
        },
        [&] {
            for (int i = 0; i < sys.n_sh; ++i) {
                const Shell& si = sys.sh[static_cast<std::size_t>(i)];
                double pop = 0;
                for (int ia = 0; ia < si.nao; ++ia)
                    for (int nu = 0; nu < sys.n_ao; ++nu)
                        pop += out.P(nu, si.ao0 + ia) * sys.S(nu, si.ao0 + ia);
                q_out[static_cast<std::size_t>(i)] = pop - si.n0;
            }
            out.residual = 0;
            for (int i = 0; i < sys.n_sh; ++i)
                out.residual = std::max(
                    out.residual, std::fabs(q_out[static_cast<std::size_t>(i)]
                                            - q[static_cast<std::size_t>(i)]));
            out.energy_eh = electrostatic(q_out);
            for (std::size_t i = 0; i < out.P.size(); ++i)
                out.energy_eh += out.P.data()[i] * sys.H0.data()[i];
            scc.set_residual(out.residual);
            scc.energy_change_ = std::abs(out.energy_eh - previous);
            previous = out.energy_eh;
        },
        [&] { q = q_out; }, [&] { q = mixer.next(q, q_out); });
    out.iterations = outcome.iterations;
    if (!outcome.converged)
        throw std::runtime_error(
            "IPEA: SCC did not converge in " + std::to_string(max_scc)
            + " iterations (residual " + std::to_string(out.residual)
            + " e, energy tolerance 1e-8 Eh, scc_tol " + std::to_string(scc_tol)
            + "); raise max_scc or lower mix_beta");

    if (want_grad) {
        for (int j = 0; j < occupied; ++j)
            for (int i = 0; i < n; ++i)
                H(i, j) = C(i, j) * occ[j] * eps(j);
        linalg::internal::gemm('N', 'T', n, n, occupied, 1., H.data(), n,
                               C.data(), n, 0., out.W.data(), n);
    }
    return out.energy_eh;
}

IPEA::IPEA(int charge, int multiplicity)
    : charge(charge), multiplicity(multiplicity) {}
IPEA::~IPEA() = default;
IPEA::IPEA(IPEA&&) noexcept = default;
IPEA::IPEA(const IPEA& m)
    : Semiempirical(m), QmEvaluator(m), scc_tol(m.scc_tol), max_scc(m.max_scc),
      mix_beta(m.mix_beta), charge(m.charge), multiplicity(m.multiplicity),
      compute_vip(m.compute_vip), compute_vea(m.compute_vea),
      workspace_(m.workspace_ ? std::make_unique<Workspace>(*m.workspace_)
                              : nullptr),
      scc_residual_(m.scc_residual_), scc_iterations_(m.scc_iterations_),
      vip_(m.vip_), vea_(m.vea_) {}

void IPEA::build(const BuildContext& ctx) {
    const int n = ctx.frame.nlocal();
    if (n < 1)
        throw std::invalid_argument("IPEA: empty frame");
    const auto type = ctx.frame.span(kAtom_atomic_number);
    IpeaSystem basis;
    prepare_basis(basis, type.data(), n, charge);
    workspace_ =
        std::make_unique<Workspace>(std::move(basis), type.data(), mix_beta);

    // The vibration driver builds at R0 before displacing any coordinate.
    // Give both signs the same SCC seed, independent of traversal order.
    auto* host = ctx.runtime.exec.runtime;
    auto& w = *workspace_;
    if (host && host->active_kind() == PhaseKind::Vib && multiplicity == 1
        && w.sys.n_elec % 2 == 0 && mix_beta > 0 && mix_beta <= 1) {
        auto seed = [&](Frame& frame) {
            update_geometry(w.sys, frame.span(kAtom_x), frame.span(kAtom_y),
                            frame.span(kAtom_z), type.data());
            w.solver.factor(w.sys.S);
            w.solve(*this, w.sys.n_elec, 0., false, nullptr);
            w.equilibrium_q = w.out.q;
        };
        if (units::needs_conversion(ctx.frame, "electronic")) {
            auto native = units::convert(ctx.frame, "electronic");
            seed(native);
        } else {
            seed(ctx.frame);
        }
    }
}

void IPEA::launch(const LaunchContext& ctx) {
    if (units::needs_conversion(ctx.frame, "electronic")) {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            launch({ctx.runtime, native, ctx.stage, ctx.step,
                    ctx.forces_requested, ctx.stress_requested});
        });
        accept_results_(ctx.frame);
        return;
    }
    const cpu::internal::OpenPositions open(
        ctx.frame, cpu::internal::OpenPositions::From::images);

    clear_results_();
    vip_ = vea_ = std::numeric_limits<double>::quiet_NaN();
    auto& f = ctx.frame;
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("IPEA: empty frame");
    if (!(mix_beta > 0.0) || mix_beta > 1.0)
        throw std::invalid_argument("IPEA: mix_beta must be in (0, 1]");
    if (multiplicity != 1)
        throw std::runtime_error(
            "IPEA: open shell (multiplicity!=1) is not a product path; "
            "closed-shell only. VIP/VEA start from "
            "a closed-shell N-electron state (set compute_vip/compute_vea)");
    const auto type = f.span(kAtom_atomic_number);
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    const bool do_f = ctx.forces_requested;
    if (!workspace_ || n_at != workspace_->sys.n_at
        || !std::equal(workspace_->d3.z.begin(), workspace_->d3.z.end(),
                       type.data()))
        throw std::logic_error(
            "IPEA: rebuild after changing atom count or species");
    auto& w = *workspace_;
    auto& sys = w.sys;
    if (sys.n_elec % 2)
        throw std::runtime_error(
            "IPEA: closed-shell ground state requires an even valence count");
    update_geometry(sys, x, y, z, type);
    w.solver.factor(sys.S);
    auto* host = ctx.runtime.exec.runtime;
    const double neutral = w.solve(*this, sys.n_elec, 0., do_f, host);
    auto& d3 = w.d3;
    auto& forces = w.forces;
    d3.pos = sys.xyz;
    double dispersion = 0;
    d3.evaluate(gpw::d3_molecular_reference(), kIpeaD3s6, kIpeaD3s8, kIpeaD3a1,
                kIpeaD3a2, kShortRangeBohr, kPairRangeBohr, dispersion, forces,
                nullptr, kSwitchWidthBohr);
    energy_ =
        (neutral + repulsive_energy(sys, kPairTerms) + dispersion) * kHa2eV;
    scc_residual_ = w.out.residual;
    scc_iterations_ = w.out.iterations;
    f.meta.get(kEnergy) += energy_;
    f.meta.get(kEnergyElectronic) += energy_;
    // Shell charges are populations minus reference.
    charges_.assign(static_cast<std::size_t>(n_at), 0.);
    for (int i = 0; i < sys.n_sh; ++i)
        charges_[sys.sh[i].atom] -= w.out.q[i];
    std::copy_n(charges_.data(), n_at, f.span(kAtom_charge).data());

    // Consume the neutral density before reusing the SCC buffers for ions.
    if (do_f)
        nuclear_gradient(sys, w.out.P, w.out.W, w.out.V, w.out.q, type,
                         kPairTerms, hscale_pair, w.gradient);
    // Geometry-only repulsion and D3 cancel in both vertical differences.
    const double kt = units::kB_ev_per_k * kIpeaEtempK / kHa2eV;
    if (compute_vip)
        vip_ =
            (w.solve(*this, sys.n_elec - 1, kt, false, host) - neutral) * kHa2eV
            - kIpeaShiftEv;
    if (compute_vea)
        vea_ =
            (neutral - w.solve(*this, sys.n_elec + 1, kt, false, host)) * kHa2eV
            - kIpeaShiftEv;
    if (do_f) {
        const auto& gradient = w.gradient;
        const double fac = units::kHartreePerBohrInEvPerAngstrom;
        for (int a = 0; a < n_at; ++a) {
            fx[a] +=
                static_cast<AccReal>((forces[a][0] - gradient[a][0]) * fac);
            fy[a] +=
                static_cast<AccReal>((forces[a][1] - gradient[a][1]) * fac);
            fz[a] +=
                static_cast<AccReal>((forces[a][2] - gradient[a][2]) * fac);
        }
    }
    accept_results_(f);
}

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
