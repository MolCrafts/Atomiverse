#include "atomiverse/cpu/units/frame.h"
/// @file cpu/gpw/internal/gpw_stress.cpp
/// @brief GPW cell stress: Hellmann–Feynman fixed-P product path + multi-SCF FD.
///
/// Fixed-P product path (GpwDft::stress / gpw_stress_at_state_impl):
///   1. One full SCF at the reference geometry → density matrix P (Γ RKS),
///      spin pair {Pα,Pβ,Wα,Wβ} (Γ UKS), per-k {P_k, W_k} from C_occ_k /
///      eps_k (multi-k RKS, occ=2), or per-k spin {P_k^σ, W_k^σ} from
///      C_occ_k / C_occ_k_beta (multi-k UKS, occ=1). Dudarev DFT+U
///      (`plus_u`) is supported on Γ and multi-k: \(E_U[n(P,S)]\) (Γ) or
///      BZ-averaged \(E_U[n^\sigma(\{P_k^\sigma\},\{S_k\})]\) (k-path) enters
///      the fixed-P Lagrangian (Mulliken \(n\) at strained \(S\)/\(S_k\)).
///   2. Central FD of the *non-self-consistent* total energy E[P; ε] under
///      orthorhombic diagonal strain at fixed fractional coordinates. Geometry-
///      dependent T, V_pp / S_k,T_k,V_nl^k, grid, Poisson, XC (and optional
///      D3/D4/TS/XDM/MBD geometry-only dispersion and density-dependent
///      nonlocal vdW-DF/DF2/rVV10 \(E_{\mathrm{c}}^{\mathrm{nl}}\) at fixed
///      \(\rho_P\)) are rebuilt; the SCF is *not* re-converged. This is the
///      GPW form of the Hellmann–Feynman cell theorem used for plane-wave
///      Nielsen–Martin in this tree (Nielsen & Martin, PRB 32, 3780 (1985);
///      Quickstep energy surface). Multi-k sums the fixed-P Lagrangian over
///      sampled k.
///
/// Check path (gpw_stress_fd / gpw_stress_fd_impl): one unstrained reference
/// supplies a common density guess, then full multi-SCF strain-FD of E_tot
/// (2 independent SCFs per diagonal axis).
///
/// Off-diagonal shear remains 0 (orthorhombic GPW cell only). Sign matches
/// CP2K STRESS_TENSOR: σ_aa = −(1/Ω) ∂E/∂ε_aa.

#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_stress.h"

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/core_overlap.h"
#include "atomiverse/cpu/gpw/internal/dft_plus_u.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/local_pp.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"
#include "atomiverse/cpu/gpw/internal/mt_poisson.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/gpw/internal/one_electron.h"
#include "atomiverse/cpu/gpw/internal/periodic.h"
#include "atomiverse/cpu/gpw/internal/poisson_fft.h"
#include "atomiverse/cpu/gpw/internal/ts_dispersion.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"
#include "atomiverse/cpu/gpw/internal/xc_grid.h"
#include "atomiverse/cpu/gpw/internal/xc_grid_gga.h"
#include "atomiverse/cpu/gpw/internal/xdm_dispersion.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV {
namespace cpu {
namespace gpw {
namespace internal {
namespace {

using linalg::RealMatrix;

/// Cell with edge `ax` scaled by `s` [Bohr].
std::array<double, 3> strained_cell(std::array<double, 3> cell, int ax,
                                    double s) {
    cell[static_cast<std::size_t>(ax)] *= s;
    return cell;
}

/// Scale atom positions and all basis-function centers along axis `ax` by
/// factor `s` (fixed fractional coordinates under orthorhombic strain).
std::vector<GpwAtom> scale_axis(const std::vector<GpwAtom>& atoms, int ax,
                                double s) {
    std::vector<GpwAtom> out = atoms;
    for (auto& a : out) {
        a.pos[ax] *= s;
        for (auto& bf : a.basis)
            for (auto& p : bf)
                p.center[ax] *= s;
    }
    return out;
}

Prim to_prim(const GridPrimitive& p) {
    Prim q;
    q.alpha = p.alpha;
    q.center[0] = p.center[0];
    q.center[1] = p.center[1];
    q.center[2] = p.center[2];
    q.l[0] = p.l[0];
    q.l[1] = p.l[1];
    q.l[2] = p.l[2];
    return q;
}

std::vector<GridBasisFunction> global_basis(const std::vector<GpwAtom>& atoms) {
    std::vector<GridBasisFunction> b;
    for (const auto& a : atoms)
        for (const auto& bf : a.basis)
            b.push_back(bf);
    return b;
}

// Γ-point periodic <a | Σ_C v_C | b> — same convention as gpw_forces / SCF.
double vpp_images(const GridBasisFunction& a, const GridBasisFunction& b,
                  const std::vector<const GpwAtom*>& centers, const double L[3],
                  const int m[3], double reach, bool with_local) {
    if (a.empty() || b.empty())
        return 0.0;
    const double* ac = a[0].center;
    const double* bc = b[0].center;
    const double reach2 = reach * reach;
    const bool per = m[0] || m[1] || m[2];
    double v = 0.0;
    for (const auto& p : a) {
        const Prim pp = to_prim(p);
        for (const auto& q0 : b) {
            const double cc = p.coeff * q0.coeff;
            if (cc == 0.0)
                continue;
            const double aa = p.alpha;
            for (int tx = -m[0]; tx <= m[0]; ++tx)
                for (int ty = -m[1]; ty <= m[1]; ++ty)
                    for (int tz = -m[2]; tz <= m[2]; ++tz) {
                        const double sx = ac[0] - bc[0] - tx * L[0];
                        const double sy = ac[1] - bc[1] - ty * L[1];
                        const double sz = ac[2] - bc[2] - tz * L[2];
                        if (sx * sx + sy * sy + sz * sz > reach2)
                            continue;
                        GridPrimitive q = q0;
                        q.center[0] += tx * L[0];
                        q.center[1] += ty * L[1];
                        q.center[2] += tz * L[2];
                        const double bb = q.alpha, g = aa + bb;
                        double P[3];
                        for (int d = 0; d < 3; ++d)
                            P[d] = (aa * p.center[d] + bb * q.center[d]) / g;
                        const Prim qq = to_prim(q);
                        for (const GpwAtom* Cp : centers) {
                            const GpwAtom& C = *Cp;
                            double apos[3];
                            for (int d = 0; d < 3; ++d) {
                                apos[d] = C.pos[d];
                                if (per && L[d] > 0.0)
                                    apos[d] -= L[d]
                                               * std::nearbyint(
                                                   (C.pos[d] - P[d]) / L[d]);
                            }
                            if (with_local && !C.cloc.empty())
                                v += cc
                                     * gth_local_sr(pp, qq, apos, C.rloc,
                                                    C.cloc);
                            for (const auto& ch : C.nonlocal)
                                v += cc * gth_nonlocal(pp, qq, apos, ch);
                        }
                    }
        }
    }
    return v;
}

double core_self_energy(const GpwAtom& a) {
    return a.z_val * a.z_val / (2.0 * a.rloc * std::sqrt(M_PI));
}

bool uses_kpath(const GpwDft& cfg) {
    // Match SCF dispatch: metallic smear always uses the Bloch path.
    return !cfg.k_points.empty() || cfg.k_mesh[0] != 1 || cfg.k_mesh[1] != 1
           || cfg.k_mesh[2] != 1
           || cfg.smearing != ATV::electronic::Smearing::none;
}

double scf_energy_ha(const std::vector<GpwAtom>& atoms, const GpwDft& method,
                     const GpwResult& reference) {
    GpwDft solver = GpwDftAccess::clone(method);
    GpwDftAccess::build(solver, atoms);
    const bool kpath = uses_kpath(method);
    const bool uks = method.is_uks();
    const GpwResult& r = GpwDftAccess::run(
        solver, atoms, nullptr, kpath ? nullptr : &reference.P,
        !kpath && uks ? &reference.P_beta : nullptr,
        kpath ? &reference.P_k : nullptr,
        kpath && uks ? &reference.P_k_beta : nullptr);
    if (!r.converged)
        throw std::runtime_error("gpw_stress_fd: SCF did not converge");
    return r.e_total;
}

constexpr double kBuildScreen = 1e-12;

using Cplx = std::complex<double>;
using CplxMatrix = internal::CplxMatrix;
using KPoint = internal::KPoint;
using internal::add_nonlocal_kb_k;
using internal::build_overlap_kinetic_k;
using internal::collocate_density_k;
using internal::energy_weighted_from_frac;
using internal::monkhorst_pack;

double ctrace_re(const CplxMatrix& P, const CplxMatrix& M, int nb) {
    double s = 0.0;
    for (int i = 0; i < nb; ++i)
        for (int j = 0; j < nb; ++j)
            s += (P(i, j) * M(j, i)).real();
    return s;
}

/// Occupied Bloch density \(P = \mathrm{occ}\sum_o c_o c_o^\dagger\).
/// RKS uses occ=2; UKS per-spin uses occ=1.
CplxMatrix density_from_occ(const std::vector<Cplx>& C_occ, int nb, int n_occ,
                            double occ = 2.0) {
    CplxMatrix P = xt::zeros<Cplx>({nb, nb});
    if (n_occ <= 0)
        return P;
    for (int i = 0; i < nb; ++i)
        for (int o = 0; o < n_occ; ++o) {
            const Cplx ci = occ
                            * C_occ[static_cast<std::size_t>(i) * n_occ
                                    + static_cast<std::size_t>(o)];
            for (int j = 0; j < nb; ++j)
                P(i, j) += ci
                           * std::conj(C_occ[static_cast<std::size_t>(j) * n_occ
                                             + static_cast<std::size_t>(o)]);
        }
    return P;
}

/// Density from full Bloch MOs + fractional band occupations (metallic
/// free-energy path; matches forces: \(P=\sum_b f_b c_b c_b^\dagger\)).
CplxMatrix density_from_frac(const CplxMatrix& C,
                             const std::vector<double>& f) {
    const int nb = static_cast<int>(C.shape(0));
    const int m = static_cast<int>(C.shape(1));
    const int nfill = std::min(m, static_cast<int>(f.size()));
    CplxMatrix P = xt::zeros<Cplx>({nb, nb});
    for (int o = 0; o < nfill; ++o) {
        const double fo = f[static_cast<std::size_t>(o)];
        if (!(std::abs(fo) > 1e-14))
            continue;
        for (int i = 0; i < nb; ++i) {
            const Cplx ci = fo * C(i, o);
            for (int j = 0; j < nb; ++j)
                P(i, j) += ci * std::conj(C(j, o));
        }
    }
    return P;
}

/// @brief Hellmann–Feynman fixed-{P_k,W_k} Lagrangian energy on a k mesh.
///
/// RKS:
///   E_L = Σ_k w_k [ Re Tr(P_k T_k) + Re Tr(P_k V_nl^k) − Re Tr(W_k S_k) ]
///       + E_locgrid[ρ] + E_es[ρ−n_c] + E_xc[ρ] + E_disp + E_U[n(P/2,{S_k})]
/// UKS (optional Pa_k / Pb_k for spin densities; P_k/W_k are spin totals):
///   E_L = Σ_k w_k [ Re Tr(P^tot T) + Re Tr(P^tot V_nl) − Re Tr(W^tot S) ]
///       + E_locgrid[ρα+ρβ] + E_es + E_xc[ρα,ρβ] + E_disp
///       + E_U[n^α({Pa_k},{S_k})] + E_U[n^β({Pb_k},{S_k})]
///
/// Dudarev \(E_U\) uses BZ-averaged Mulliken occupations at fixed spin
/// densities and strained \(S_k\) (same formula as multi-k SCF). \(W_k\) is
/// built from KS eigenvalues that already include \(V_U\).
///
/// Density via collocate_density_k. Requires local_pp_on_grid (k foothold).
double energy_fixed_P_k(const GpwGeometry& geometry, const GpwDft& cfg,
                        const std::vector<CplxMatrix>& P_k,
                        const std::vector<CplxMatrix>& W_k,
                        const std::vector<CplxMatrix>* Pa_k = nullptr,
                        const std::vector<CplxMatrix>* Pb_k = nullptr,
                        const std::vector<double>* vol_ratio = nullptr) {
    const bool uks = Pa_k != nullptr;
    if (uks && Pb_k == nullptr)
        throw std::invalid_argument(
            "gpw_stress analytic k: UKS requires Pa_k and Pb_k");
    if (!uks && cfg.is_uks())
        throw std::invalid_argument(
            "gpw_stress analytic k: UKS requires spin densities Pa_k/Pb_k");
    if (cfg.nonperiodic)
        throw std::invalid_argument(
            "gpw_stress analytic k: nonperiodic not supported");
    if (!cfg.local_pp_on_grid)
        throw std::invalid_argument(
            "gpw_stress analytic k: requires local_pp_on_grid");
    // Spin XC path matches multi-k UKS SCF / forces and Γ-UKS stress
    // (PADE LSD + pure GGA spin: PBE / PBEsol / RevPBE / RPBE / BLYP / OptB88).
    if (uks && cfg.xc != xc::XCType::PADE && cfg.xc != xc::XCType::PBE
        && cfg.xc != xc::XCType::PBEsol && cfg.xc != xc::XCType::RevPBE
        && cfg.xc != xc::XCType::RPBE && cfg.xc != xc::XCType::BLYP
        && cfg.xc != xc::XCType::OptB88VdW)
        throw std::invalid_argument(
            "gpw_stress analytic k UKS: xc::XCType must be PADE, PBE, PBEsol, "
            "RevPBE, RPBE, BLYP, or OptB88VdW");
    const int n_disp = (cfg.d3 ? 1 : 0) + (cfg.d3bj ? 1 : 0) + (cfg.d4 ? 1 : 0)
                       + (cfg.ts ? 1 : 0) + (cfg.xdm ? 1 : 0)
                       + (cfg.mbd ? 1 : 0);
    if (n_disp > 1)
        throw std::invalid_argument(
            "gpw_stress analytic k: d3, d3bj, d4, ts, xdm, and mbd are "
            "mutually exclusive");

    const double eps = cfg.eps_default;
    const auto& atoms = geometry.atoms;
    const auto& cell = geometry.cell;
    const auto& kpts = geometry.kpoints;
    const auto& ao = geometry.ao;
    const auto& basis = ao.basis;
    const auto& radii = ao.radii;
    const auto* mimg = ao.mimg;
    const int nb = ao.nb();
    const int nk = static_cast<int>(kpts.size());
    if (static_cast<int>(P_k.size()) != nk
        || static_cast<int>(W_k.size()) != nk)
        throw std::invalid_argument(
            "gpw_stress analytic k: P_k/W_k size mismatch vs kpts");
    if (uks
        && (static_cast<int>(Pa_k->size()) != nk
            || static_cast<int>(Pb_k->size()) != nk))
        throw std::invalid_argument(
            "gpw_stress analytic k: Pa_k/Pb_k size mismatch vs kpts");

    std::vector<CplxMatrix> S_k, T_k;
    build_overlap_kinetic_k(basis, radii, cell.data(), mimg, kBuildScreen, kpts,
                            S_k, T_k);
    std::vector<CplxMatrix> Vnl_k(static_cast<std::size_t>(nk),
                                  CplxMatrix(xt::zeros<Cplx>({nb, nb})));
    add_nonlocal_kb_k(Vnl_k, basis, atoms, radii, cell.data(), mimg,
                      kBuildScreen, kpts);

    double e_kin = 0.0, e_nl = 0.0, e_pulay = 0.0;
    for (int ik = 0; ik < nk; ++ik) {
        const double wk = kpts[static_cast<std::size_t>(ik)].weight;
        e_kin += wk
                 * ctrace_re(P_k[static_cast<std::size_t>(ik)],
                             T_k[static_cast<std::size_t>(ik)], nb);
        e_nl += wk
                * ctrace_re(P_k[static_cast<std::size_t>(ik)],
                            Vnl_k[static_cast<std::size_t>(ik)], nb);
        e_pulay += wk
                   * ctrace_re(W_k[static_cast<std::size_t>(ik)],
                               S_k[static_cast<std::size_t>(ik)], nb);
    }

    const auto& grid = geometry.grid;
    const long ng = grid.npts();
    const double wgt = grid.weight();
    auto collocate = [&](const std::vector<CplxMatrix>& density) {
        if (!geometry.product_grid.levels.empty())
            return multigrid_collocate_rho_cells(
                geometry.product_grid, geometry.products, nb,
                build_bloch_density_stack(geometry, density), eps);
        std::vector<double> rho(static_cast<std::size_t>(ng), 0.0);
        for (int ik = 0; ik < nk; ++ik)
            collocate_density_k(geometry.kbg, ik,
                                density[static_cast<std::size_t>(ik)],
                                kpts[static_cast<std::size_t>(ik)].weight, rho);
        return rho;
    };

    std::vector<double> rho(static_cast<std::size_t>(ng), 0.0);
    std::vector<double> rho_a, rho_b;
    if (uks) {
        rho_a = collocate(*Pa_k);
        rho_b = collocate(*Pb_k);
        for (std::size_t g = 0; g < rho.size(); ++g)
            rho[g] = rho_a[g] + rho_b[g];
    } else {
        rho = collocate(P_k);
    }

    // Ionic core density n_c (min-image; matches SCF / forces).
    std::vector<double> n_ion(static_cast<std::size_t>(ng), 0.0);
    double e_self = 0.0;
    for (const auto& a : atoms)
        e_self += core_self_energy(a);
    for (long g = 0; g < ng; ++g) {
        double r[3];
        grid.point(g, r);
        double s = 0.0;
        for (const auto& a : atoms) {
            const double s2 = a.rloc * a.rloc;
            const double norm = a.z_val * std::pow(2.0 * M_PI * s2, -1.5);
            double dx = r[0] - a.pos[0], dy = r[1] - a.pos[1],
                   dz = r[2] - a.pos[2];
            dx -= grid.L[0] * std::nearbyint(dx / grid.L[0]);
            dy -= grid.L[1] * std::nearbyint(dy / grid.L[1]);
            dz -= grid.L[2] * std::nearbyint(dz / grid.L[2]);
            s += norm * std::exp(-(dx * dx + dy * dy + dz * dz) / (2.0 * s2));
        }
        n_ion[static_cast<std::size_t>(g)] = s;
    }

    std::vector<double> n_tot(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g)
        n_tot[g] = rho[g] - n_ion[g];

    const PoissonResult es = solve_poisson(grid, n_tot);
    // Fixed-P Lagrangian energies do not request V_xc or its divergence FFTs.
    const double e_xc =
        cfg.xc == xc::XCType::PADE
            ? (uks ? xc_grid_pade_lsd(grid, rho_a, rho_b).e_xc
                   : xc_grid_pade(grid, rho).e_xc)
            : (uks ? xc_grid_gga_spin(grid, rho_a, rho_b, cfg.xc,
                                      electronic::XcOrder::Energy)
                         .e_xc
                   : xc_grid_gga(grid, rho, cfg.xc, electronic::XcOrder::Energy)
                         .e_xc);

    const std::vector<double> v_locsr =
        local_pp_grid(grid, atoms, /*periodic=*/true);
    double e_locgrid = 0.0;
    for (std::size_t g = 0; g < rho.size(); ++g)
        e_locgrid += rho[g] * v_locsr[g];
    e_locgrid *= wgt;

    const double e_es =
        es.e_hartree - e_self + core_overlap_energy(atoms, cell.data(), true);

    double e_disp = 0.0;
    if (cfg.vdw_df || cfg.vdw_df2 || cfg.rvv10) {
        // Density-dependent nonlocal correlation at fixed ρ_P on the strained
        // cell (Hellmann–Feynman fixed-P; matches multi-SCF FD of E_nl).
        e_disp = nonlocal_vdw_on_grid(grid, rho, cfg.vdw_df, cfg.vdw_df2,
                                      cfg.rvv10, /*potential=*/false)
                     .energy;
    } else if (cfg.d3 || cfg.d3bj || cfg.d4 || cfg.ts || cfg.xdm || cfg.mbd) {
        const int na = static_cast<int>(atoms.size());
        std::vector<int> Z(static_cast<std::size_t>(na));
        std::vector<std::array<double, 3>> pos(static_cast<std::size_t>(na));
        for (int i = 0; i < na; ++i) {
            Z[static_cast<std::size_t>(i)] =
                atoms[static_cast<std::size_t>(i)].z;
            pos[static_cast<std::size_t>(i)] = {
                atoms[static_cast<std::size_t>(i)].pos[0],
                atoms[static_cast<std::size_t>(i)].pos[1],
                atoms[static_cast<std::size_t>(i)].pos[2]};
        }
        constexpr double kAng2Bohr = 1.0 / 0.52917720859;
        if (cfg.mbd) {
            // Geometry-only MBD@rsSCS, rebuilt at the strained cell exactly
            // as on the Gamma path (energy_fixed_P). The k path is already
            // periodic-only, so no nonperiodic guard is needed here;
            // mbd_k_mesh all-zero selects isolated free-atom MBD, non-zero
            // the Ewald + MBD k-mesh lattice sum.
            const bool mbd_per = cfg.mbd_k_mesh[0] > 0 || cfg.mbd_k_mesh[1] > 0
                                 || cfg.mbd_k_mesh[2] > 0;
            // Fixed Hirshfeld volumes from the reference SCF (density-chain
            // out of scope — same policy as ionic forces).
            const std::vector<double> empty;
            const std::vector<double>& vr =
                (vol_ratio != nullptr) ? *vol_ratio : empty;
            if (cfg.hirshfeld && vr.empty())
                throw std::runtime_error(
                    "gpw_stress MBD: hirshfeld requires SCF volume_ratios");
            e_disp = mbd_rsscs_energy(Z, pos, cell.data(), mbd_per, 0.83, 6.0,
                                      vr, mbd_per ? cfg.mbd_k_mesh : nullptr);
        } else if (cfg.xdm) {
            constexpr double kRcutXdm = 50.0 * kAng2Bohr;
            e_disp = xdm_pbe(Z, pos, cell.data(), /*periodic=*/true, kRcutXdm)
                         .energy;
        } else if (cfg.ts) {
            constexpr double kRcutTs = 50.0 * kAng2Bohr;
            const std::vector<double> empty;
            const std::vector<double>& vr =
                (vol_ratio != nullptr) ? *vol_ratio : empty;
            if (cfg.hirshfeld && vr.empty())
                throw std::runtime_error(
                    "gpw_stress TS: hirshfeld requires SCF volume_ratios");
            e_disp = ts_pbe(Z, pos, cell.data(), /*periodic=*/true, kRcutTs,
                            0.94, 20.0, vr)
                         .energy;
        } else if (cfg.d4) {
            const double s9 = cfg.d4_atm ? 1.0 : 0.0;
            e_disp = cpu::scf::dftd4_energy(
                Z, pos, cell.data(), /*periodic=*/true, /*s6=*/1.0,
                /*s8=*/0.95948085, /*a1=*/0.38574991, /*a2=*/4.80688534,
                /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0, /*charge=*/0.0,
                /*cn_cut=*/30.0, /*disp2_cut=*/60.0, s9);
        } else {
            const D3Result d3 =
                cfg.d3 ? dftd3_pbe(Z, pos, cell.data(), true,
                                   dispersion::D3Params{}, cfg.d3_rcut_bohr,
                                   cfg.d3_atm)
                       : dftd3_pbe_bj(Z, pos, cell.data(), true,
                                      dispersion::D3Params{}, cfg.d3_rcut_bohr,
                                      1.0, 0.7875, 0.4289, 4.4407,
                                      /*cp2k_cn=*/true, cfg.d3_atm);
            e_disp = d3.energy;
        }
    }

    // Dudarev DFT+U at fixed spin densities and strained S_k (BZ-averaged
    // Mulliken n({P_k},{S_k})). Serial: all k, no MPI allreduce on occ.
    double e_dftu = 0.0;
    if (!cfg.plus_u.empty()) {
        std::vector<int> z_keys;
        std::vector<PlusUHa> slots;
        z_keys.reserve(cfg.plus_u.size());
        slots.reserve(cfg.plus_u.size());
        for (const auto& pu : cfg.plus_u) {
            if (!(pu.u_minus_j_ev > 0.0) || pu.l < 0)
                continue;
            z_keys.push_back(static_cast<int>(pu.element));
            PlusUHa s;
            s.l = pu.l;
            s.U_ha = pu.u_minus_j_ev / ATV::units::kHartreeInEv;
            slots.push_back(s);
        }
        if (!slots.empty()) {
            std::vector<AoShellTag> tags;
            tags.reserve(static_cast<std::size_t>(nb));
            std::vector<int> z_of_atom(atoms.size());
            for (int ia = 0; ia < static_cast<int>(atoms.size()); ++ia) {
                const auto& a = atoms[static_cast<std::size_t>(ia)];
                z_of_atom[static_cast<std::size_t>(ia)] = a.z;
                const int nbf = static_cast<int>(a.basis.size());
                const int nl = static_cast<int>(a.basis_l.size());
                for (int k = 0; k < nbf; ++k) {
                    AoShellTag t;
                    t.atom = ia;
                    t.l =
                        (k < nl) ? a.basis_l[static_cast<std::size_t>(k)] : -1;
                    tags.push_back(t);
                }
            }
            if (static_cast<int>(tags.size()) != nb)
                throw std::invalid_argument(
                    "gpw_stress analytic k: AO shell tags size != basis size");
            std::vector<double> weights(static_cast<std::size_t>(nk));
            for (int ik = 0; ik < nk; ++ik)
                weights[static_cast<std::size_t>(ik)] =
                    kpts[static_cast<std::size_t>(ik)].weight;
            RealMatrix V_discard;
            if (uks) {
                e_dftu += build_dftu_potential_k(
                    *Pa_k, S_k, weights, /*ik_begin=*/0, /*ik_stride=*/1,
                    /*allreduce_occ=*/false, tags, z_of_atom, slots, z_keys,
                    V_discard);
                e_dftu += build_dftu_potential_k(
                    *Pb_k, S_k, weights, /*ik_begin=*/0, /*ik_stride=*/1,
                    /*allreduce_occ=*/false, tags, z_of_atom, slots, z_keys,
                    V_discard);
            } else {
                // Closed-shell: two equal spin channels from P_k/2.
                std::vector<CplxMatrix> Pspin_k(static_cast<std::size_t>(nk));
                for (int ik = 0; ik < nk; ++ik)
                    Pspin_k[static_cast<std::size_t>(ik)] =
                        0.5 * P_k[static_cast<std::size_t>(ik)];
                e_dftu = 2.0
                         * build_dftu_potential_k(
                             Pspin_k, S_k, weights, /*ik_begin=*/0,
                             /*ik_stride=*/1, /*allreduce_occ=*/false, tags,
                             z_of_atom, slots, z_keys, V_discard);
            }
        }
    }

    return e_kin + e_nl + e_locgrid + e_es + e_xc + e_disp + e_dftu - e_pulay;
}

/// @brief Hellmann–Feynman Lagrangian energy at fixed (P, W) and geometry.
///
/// RKS:
///   E_L = Tr(P T) + Tr(P V_pp) + E_es[ρ_P] + E_xc[ρ_P] + E_disp
///         + E_U[n(P/2,S)] − Tr(W S)
/// UKS (P = Pα, optional P_beta / W_beta):
///   E_L = Tr((Pα+Pβ) T) + Tr((Pα+Pβ) V_pp) + E_es[ρα+ρβ−n_c]
///         + E_xc[ρα,ρβ] + E_disp + E_U[n(Pα,S)] + E_U[n(Pβ,S)]
///         − Tr(Wα S) − Tr(Wβ S)
///
/// Dudarev \(E_U\) is evaluated at fixed spin density and the strained
/// overlap (Mulliken occupation depends on \(S\)). \(W\) is built from KS
/// eigenvalues that already include \(V_U\).
///
/// At the SCF stationary point the total-energy derivative w.r.t. a geometry
/// parameter equals ∂E_L/∂λ at fixed P and energy-weighted density W
/// (Pulay −W·dS). Dropping −Tr(W S) leaves an incomplete fixed-P surface whose
/// strain FD does not match multi-SCF FD.
double energy_fixed_P(const GpwGeometry& geometry, const GpwDft& cfg,
                      const RealMatrix& P, const RealMatrix& W,
                      const RealMatrix* P_beta = nullptr,
                      const RealMatrix* W_beta = nullptr,
                      const std::vector<double>* vol_ratio = nullptr) {
    const int n_disp = (cfg.d3 ? 1 : 0) + (cfg.d3bj ? 1 : 0) + (cfg.d4 ? 1 : 0)
                       + (cfg.ts ? 1 : 0) + (cfg.mbd ? 1 : 0)
                       + (cfg.xdm ? 1 : 0);
    if (n_disp > 1)
        throw std::invalid_argument(
            "gpw_stress analytic: d3, d3bj, d4, ts, xdm, and mbd are mutually "
            "exclusive");

    const bool uks = P_beta != nullptr;
    if (uks && W_beta == nullptr)
        throw std::invalid_argument(
            "gpw_stress analytic: UKS requires W_beta with P_beta");
    if (!uks && cfg.is_uks())
        throw std::invalid_argument(
            "gpw_stress analytic: UKS configuration requires spin densities");

    const auto& atoms = geometry.atoms;
    const auto& cell = geometry.cell;
    const auto& basis = geometry.ao.basis;
    const int nb = geometry.ao.nb();
    if (static_cast<int>(P.shape(0)) != nb || static_cast<int>(P.shape(1)) != nb
        || static_cast<int>(W.shape(0)) != nb
        || static_cast<int>(W.shape(1)) != nb)
        throw std::invalid_argument(
            "gpw_stress analytic: P/W shape does not match basis");
    if (uks
        && (static_cast<int>(P_beta->shape(0)) != nb
            || static_cast<int>(P_beta->shape(1)) != nb
            || static_cast<int>(W_beta->shape(0)) != nb
            || static_cast<int>(W_beta->shape(1)) != nb))
        throw std::invalid_argument(
            "gpw_stress analytic: P_beta/W_beta shape does not match basis");

    const bool periodic = !cfg.nonperiodic;
    const double eps = cfg.eps_default;
    const bool analytic_loc = !cfg.local_pp_on_grid;

    const auto& radii = geometry.ao.radii;
    const auto* mimg = geometry.ao.mimg;

    std::vector<const GpwAtom*> all(atoms.size());
    for (std::size_t a = 0; a < atoms.size(); ++a)
        all[a] = &atoms[a];

    // One-electron: Tr(Ptot T) + Tr(Ptot V_pp) − Tr(Wtot S) (Pulay).
    // RKS: Ptot = P (closed-shell total), Wtot = W.
    // UKS: Ptot = Pα+Pβ, Wtot = Wα+Wβ (factor-1 energy-weighted densities).
    // Also assemble S for Dudarev Mulliken occupations when plus_u is on.
    const bool do_dftu = !cfg.plus_u.empty();
    RealMatrix Smat =
        do_dftu ? RealMatrix(xt::zeros<double>({nb, nb})) : RealMatrix();
    double e_kin = 0.0;
    double e_pp = 0.0;
    double e_pulay = 0.0;
    std::vector<std::array<double, 3>> row_energy(nb, {0.0, 0.0, 0.0});
    // Integral scratch is local/thread-local; each row owns its S entries
    // and energy sums. Fold rows in basis order after the parallel work.
#pragma omp parallel for schedule(dynamic, 1)
    for (int mu = 0; mu < nb; ++mu) {
        if (basis[static_cast<std::size_t>(mu)].empty())
            continue;
        for (int nu = 0; nu < nb; ++nu) {
            if (basis[static_cast<std::size_t>(nu)].empty())
                continue;
            const double reach = radii[static_cast<std::size_t>(mu)]
                                 + radii[static_cast<std::size_t>(nu)];
            double s = 0.0, t = 0.0;
            contracted_ST_periodic(basis[mu], basis[nu], cell.data(), mimg,
                                   reach, s, t);
            const double vpp =
                vpp_images(basis[mu], basis[nu], all, cell.data(), mimg, reach,
                           analytic_loc);
            const double p_tot =
                uks ? (P(mu, nu) + (*P_beta)(mu, nu)) : P(mu, nu);
            const double w_tot =
                uks ? (W(mu, nu) + (*W_beta)(mu, nu)) : W(mu, nu);
            row_energy[mu][0] += p_tot * t;
            row_energy[mu][1] += p_tot * vpp;
            row_energy[mu][2] += w_tot * s;
            if (do_dftu)
                Smat(mu, nu) = s;
        }
    }
    for (const auto& row : row_energy) {
        e_kin += row[0];
        e_pp += row[1];
        e_pulay += row[2];
    }

    const auto& grid = geometry.grid;
    const long ng = grid.npts();
    const double wgt = grid.weight();
    const auto& cbg = geometry.cbg;
    const auto& mg = geometry.product_grid;
    const auto& products = geometry.products;
    const bool use_prod = !mg.levels.empty();

    auto mat_to_vec = [nb](const RealMatrix& M) {
        std::vector<double> v(static_cast<std::size_t>(nb) * nb);
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
                v[static_cast<std::size_t>(i) * nb + j] = M(i, j);
        return v;
    };

    std::vector<double> rho;
    std::vector<double> rho_a, rho_b;
    auto collocate = [&](const RealMatrix& density) {
        const auto values = mat_to_vec(density);
        return use_prod ? multigrid_collocate_rho(mg, products, nb, values, eps)
                        : collocate_density(cbg, nb, values);
    };
    if (uks) {
        rho_a = collocate(P);
        rho_b = collocate(*P_beta);
        rho.resize(rho_a.size());
        for (std::size_t g = 0; g < rho.size(); ++g)
            rho[g] = rho_a[g] + rho_b[g];
    } else {
        rho = collocate(P);
    }

    // Ionic core density n_c (min-image; matches SCF / forces).
    std::vector<double> n_ion(static_cast<std::size_t>(ng), 0.0);
    double e_self = 0.0;
    for (const auto& a : atoms)
        e_self += core_self_energy(a);
    for (long g = 0; g < ng; ++g) {
        double r[3];
        grid.point(g, r);
        double s = 0.0;
        for (const auto& a : atoms) {
            const double s2 = a.rloc * a.rloc;
            const double norm = a.z_val * std::pow(2.0 * M_PI * s2, -1.5);
            double dx = r[0] - a.pos[0], dy = r[1] - a.pos[1],
                   dz = r[2] - a.pos[2];
            if (periodic) {
                dx -= grid.L[0] * std::nearbyint(dx / grid.L[0]);
                dy -= grid.L[1] * std::nearbyint(dy / grid.L[1]);
                dz -= grid.L[2] * std::nearbyint(dz / grid.L[2]);
            }
            s += norm * std::exp(-(dx * dx + dy * dy + dz * dz) / (2.0 * s2));
        }
        n_ion[static_cast<std::size_t>(g)] = s;
    }

    std::vector<double> n_tot(rho.size());
    for (std::size_t g = 0; g < rho.size(); ++g)
        n_tot[g] = rho[g] - n_ion[g];

    const PoissonResult es = cfg.nonperiodic ? solve_poisson_mt(grid, n_tot)
                                             : solve_poisson(grid, n_tot);

    // Fixed-P Lagrangian energies do not request V_xc or its divergence FFTs.
    const double e_xc =
        cfg.xc == xc::XCType::PADE
            ? (uks ? xc_grid_pade_lsd(grid, rho_a, rho_b).e_xc
                   : xc_grid_pade(grid, rho).e_xc)
            : (uks ? xc_grid_gga_spin(grid, rho_a, rho_b, cfg.xc,
                                      electronic::XcOrder::Energy)
                         .e_xc
                   : xc_grid_gga(grid, rho, cfg.xc, electronic::XcOrder::Energy)
                         .e_xc);

    double e_locgrid = 0.0;
    if (!analytic_loc) {
        const std::vector<double> v_locsr =
            local_pp_grid(grid, atoms, periodic);
        for (std::size_t g = 0; g < rho.size(); ++g)
            e_locgrid += rho[g] * v_locsr[g];
        e_locgrid *= wgt;
    }

    const double e_es = es.e_hartree - e_self
                        + core_overlap_energy(atoms, cell.data(), periodic);

    double e_disp = 0.0;
    if (cfg.vdw_df || cfg.vdw_df2 || cfg.rvv10) {
        e_disp = nonlocal_vdw_on_grid(grid, rho, cfg.vdw_df, cfg.vdw_df2,
                                      cfg.rvv10, /*potential=*/false)
                     .energy;
    } else if (cfg.d3 || cfg.d3bj || cfg.d4 || cfg.ts || cfg.xdm || cfg.mbd) {
        const int na = static_cast<int>(atoms.size());
        std::vector<int> Z(static_cast<std::size_t>(na));
        std::vector<std::array<double, 3>> pos(static_cast<std::size_t>(na));
        for (int i = 0; i < na; ++i) {
            Z[static_cast<std::size_t>(i)] =
                atoms[static_cast<std::size_t>(i)].z;
            pos[static_cast<std::size_t>(i)] = {
                atoms[static_cast<std::size_t>(i)].pos[0],
                atoms[static_cast<std::size_t>(i)].pos[1],
                atoms[static_cast<std::size_t>(i)].pos[2]};
        }
        constexpr double kAng2Bohr = 1.0 / 0.52917720859;
        if (cfg.mbd) {
            const bool mbd_per = cfg.mbd_k_mesh[0] > 0 || cfg.mbd_k_mesh[1] > 0
                                 || cfg.mbd_k_mesh[2] > 0;
            if (mbd_per && cfg.nonperiodic)
                throw std::runtime_error(
                    "gpw_stress MBD: mbd_k_mesh requires a periodic cell");
            const std::vector<double> empty;
            const std::vector<double>& vr =
                (vol_ratio != nullptr) ? *vol_ratio : empty;
            if (cfg.hirshfeld && vr.empty())
                throw std::runtime_error(
                    "gpw_stress MBD: hirshfeld requires SCF volume_ratios");
            e_disp = mbd_rsscs_energy(Z, pos, cell.data(), mbd_per, 0.83, 6.0,
                                      vr, mbd_per ? cfg.mbd_k_mesh : nullptr);
        } else if (cfg.xdm) {
            constexpr double kRcutXdm = 50.0 * kAng2Bohr;
            e_disp = xdm_pbe(Z, pos, cell.data(), periodic, kRcutXdm).energy;
        } else if (cfg.ts) {
            constexpr double kRcutTs = 50.0 * kAng2Bohr;
            const std::vector<double> empty;
            const std::vector<double>& vr =
                (vol_ratio != nullptr) ? *vol_ratio : empty;
            if (cfg.hirshfeld && vr.empty())
                throw std::runtime_error(
                    "gpw_stress TS: hirshfeld requires SCF volume_ratios");
            e_disp =
                ts_pbe(Z, pos, cell.data(), periodic, kRcutTs, 0.94, 20.0, vr)
                    .energy;
        } else if (cfg.d4) {
            const double s9 = cfg.d4_atm ? 1.0 : 0.0;
            e_disp = cpu::scf::dftd4_energy(
                Z, pos, cell.data(), periodic, /*s6=*/1.0,
                /*s8=*/0.95948085,
                /*a1=*/0.38574991, /*a2=*/4.80688534, /*ga=*/3.0, /*gc=*/2.0,
                /*wf=*/6.0, /*charge=*/0.0, /*cn_cut=*/30.0, /*disp2_cut=*/60.0,
                s9);
        } else {
            const D3Result d3 =
                cfg.d3 ? dftd3_pbe(Z, pos, cell.data(), periodic,
                                   dispersion::D3Params{}, cfg.d3_rcut_bohr,
                                   cfg.d3_atm)
                       : dftd3_pbe_bj(Z, pos, cell.data(), periodic,
                                      dispersion::D3Params{}, cfg.d3_rcut_bohr,
                                      1.0, 0.7875, 0.4289, 4.4407,
                                      /*cp2k_cn=*/true, cfg.d3_atm);
            e_disp = d3.energy;
        }
    }

    // Dudarev DFT+U at fixed spin density and strained S (Mulliken n(P,S)).
    double e_dftu = 0.0;
    if (do_dftu) {
        std::vector<int> z_keys;
        std::vector<PlusUHa> slots;
        z_keys.reserve(cfg.plus_u.size());
        slots.reserve(cfg.plus_u.size());
        for (const auto& pu : cfg.plus_u) {
            if (!(pu.u_minus_j_ev > 0.0) || pu.l < 0)
                continue;
            z_keys.push_back(static_cast<int>(pu.element));
            PlusUHa s;
            s.l = pu.l;
            s.U_ha = pu.u_minus_j_ev / ATV::units::kHartreeInEv;
            slots.push_back(s);
        }
        if (!slots.empty()) {
            std::vector<AoShellTag> tags;
            tags.reserve(static_cast<std::size_t>(nb));
            std::vector<int> z_of_atom(atoms.size());
            for (int ia = 0; ia < static_cast<int>(atoms.size()); ++ia) {
                const auto& a = atoms[static_cast<std::size_t>(ia)];
                z_of_atom[static_cast<std::size_t>(ia)] = a.z;
                const int nbf = static_cast<int>(a.basis.size());
                const int nl = static_cast<int>(a.basis_l.size());
                for (int k = 0; k < nbf; ++k) {
                    AoShellTag t;
                    t.atom = ia;
                    t.l =
                        (k < nl) ? a.basis_l[static_cast<std::size_t>(k)] : -1;
                    tags.push_back(t);
                }
            }
            if (uks) {
                e_dftu +=
                    dft_plus_u_energy(P, Smat, tags, z_of_atom, slots, z_keys);
                e_dftu += dft_plus_u_energy(*P_beta, Smat, tags, z_of_atom,
                                            slots, z_keys);
            } else {
                // Closed-shell: two equal spin channels from P/2.
                RealMatrix Pspin = xt::zeros<double>({nb, nb});
                for (int i = 0; i < nb; ++i)
                    for (int j = 0; j < nb; ++j)
                        Pspin(i, j) = 0.5 * P(i, j);
                e_dftu = 2.0
                         * dft_plus_u_energy(Pspin, Smat, tags, z_of_atom,
                                             slots, z_keys);
            }
        }
    }

    // −Tr(W S): Pulay contribution to the Lagrangian (constant −Tr(W S0) drops
    // out of the strain FD; only ∂S/∂ε matters).
    return e_kin + e_pp + e_locgrid + e_es + e_xc + e_disp + e_dftu - e_pulay;
}

/// Energy-weighted density W = Σ_i n_i ε_i c_i c_iᵀ (one spin channel).
RealMatrix energy_weighted_gamma(const RealMatrix& C,
                                 const std::vector<double>& eps, int n_occ,
                                 double occ) {
    const int nb = static_cast<int>(C.shape(0));
    RealMatrix W = xt::zeros<double>({nb, nb});
    for (int i = 0; i < n_occ; ++i) {
        const double w = occ * eps[static_cast<std::size_t>(i)];
        for (int mu = 0; mu < nb; ++mu) {
            const double cmu = w * C(mu, i);
            for (int nu = 0; nu < nb; ++nu)
                W(mu, nu) += cmu * C(nu, i);
        }
    }
    return W;
}

void validate_stress_projector(const GpwDft& method) {
    for (const auto& pu : method.plus_u)
        if (pu.projector == PlusUProjector::NetMulliken)
            throw std::invalid_argument(
                "Net Mulliken image strain is unsupported");
}

void validate_stress_args(const std::vector<GpwAtom>& atoms, double h,
                          const std::array<bool, 3>& axes, const char* tag) {
    if (atoms.empty())
        throw std::invalid_argument(std::string(tag) + ": empty atom list");
    validate_stress_probe(h, axes, tag);
}

} // namespace

void validate_stress_probe(double h, const std::array<bool, 3>& axes,
                           const char* tag) {
    if (!(h > 0.0) || !(h < 0.1))
        throw std::invalid_argument(std::string(tag)
                                    + ": strain step h out of range");
    if (!axes[0] && !axes[1] && !axes[2])
        throw std::invalid_argument(std::string(tag) + ": all axes masked");
}

std::array<double, 6>
gpw_stress_at_state_impl(const GpwGeometry& geometry, const GpwDft& method,
                         const GpwResult& scf, const GpwWorkspace& workspace,
                         double h, const std::array<bool, 3>& axes) {
    const auto& atoms = geometry.atoms;
    const auto& cell = geometry.cell;
    validate_stress_projector(method);
    validate_stress_args(atoms, h, axes, "gpw_stress");

    const double vol = cell[0] * cell[1] * cell[2];
    if (!(vol > 0.0))
        throw std::invalid_argument("gpw_stress: non-positive cell volume");
    if (!scf.converged)
        throw std::invalid_argument(
            "gpw_stress: supplied state is not a stationary payload "
            "(converged=false) — hand a converged SCF result or the "
            "linearized-XL shadow payload");

    const bool kpath = !geometry.kpoints.empty();
    const bool uks = method.is_uks();
    const int n_occ = method.n_occ;
    if (!uks && n_occ <= 0)
        throw std::invalid_argument(
            "gpw_stress analytic: n_occ must be positive for RKS");
    if (uks && method.n_alpha + method.n_beta < 1)
        throw std::invalid_argument(
            "gpw_stress analytic: UKS requires n_alpha+n_beta >= 1");

    const auto& P_gamma = scf.P;
    RealMatrix W_gamma, W_beta;
    const RealMatrix* P_beta_ptr = nullptr;
    const RealMatrix* W_beta_ptr = nullptr;
    const bool borrow_density =
        kpath && !uks
        && (scf.f_k.empty() || !geometry.product_grid.levels.empty());
    const bool borrow_spin = kpath && uks && scf.iters > 0;
    const auto& accepted_P_k = scf.iters > 0 ? workspace.accepted_P_k : scf.P_k;
    std::vector<CplxMatrix> rebuilt_P_k, W_k;
    const auto& P_k = borrow_density ? accepted_P_k : rebuilt_P_k;
    std::vector<CplxMatrix> rebuilt_Pa_k, rebuilt_Pb_k;
    const auto& Pa_k = borrow_spin ? workspace.accepted_P_k : rebuilt_Pa_k;
    const auto& Pb_k = borrow_spin ? workspace.accepted_P_k_beta : rebuilt_Pb_k;
    const std::vector<CplxMatrix>* Pa_k_ptr = nullptr;
    const std::vector<CplxMatrix>* Pb_k_ptr = nullptr;
    const auto& kpts = geometry.kpoints;
    if (kpath) {
        if (scf.C_occ_k.empty() || scf.eps_k.empty()
            || scf.C_occ_k.size() != scf.eps_k.size())
            throw std::runtime_error(
                "gpw_stress analytic k: missing C_occ_k / eps_k payload");
        if (static_cast<int>(kpts.size())
            != static_cast<int>(scf.C_occ_k.size()))
            throw std::runtime_error(
                "gpw_stress analytic k: k-point count mismatch vs C_occ_k");
        const int nk = static_cast<int>(kpts.size());
        const int n_occ_a = uks ? method.n_alpha : n_occ;
        const int n_occ_b = uks ? method.n_beta : 0;
        // Metallic free-energy: full C_k + fractional f_k (same as forces).
        const bool frac =
            !scf.f_k.empty() && static_cast<int>(scf.f_k.size()) == nk;
        if (frac) {
            if (static_cast<int>(scf.C_k.size()) != nk)
                throw std::runtime_error(
                    "gpw_stress analytic k: metallic free-energy needs C_k + "
                    "f_k from store_k_payload");
            if (uks
                && (static_cast<int>(scf.C_k_beta.size()) != nk
                    || static_cast<int>(scf.f_k_beta.size()) != nk
                    || static_cast<int>(scf.eps_k_beta.size()) != nk))
                throw std::runtime_error(
                    "gpw_stress analytic k: UKS metallic needs C_k_beta / "
                    "f_k_beta / eps_k_beta");
        }
        // Rebuild nb from occupied payload (row-major nb * n_occ) or C_k.
        // When n_alpha==0 (edge), fall back to β payload or total basis.
        int nb = 0;
        if (frac) {
            nb = static_cast<int>(scf.C_k[0].shape(0));
            if (nb < 1)
                throw std::runtime_error(
                    "gpw_stress analytic k: empty C_k under smear");
        } else if (n_occ_a > 0) {
            nb = static_cast<int>(scf.C_occ_k[0].size()) / n_occ_a;
            if (nb * n_occ_a != static_cast<int>(scf.C_occ_k[0].size())
                || nb < 1)
                throw std::runtime_error(
                    "gpw_stress analytic k: C_occ_k shape is not nb * n_occ");
        } else if (uks && n_occ_b > 0 && !scf.C_occ_k_beta.empty()) {
            nb = static_cast<int>(scf.C_occ_k_beta[0].size()) / n_occ_b;
            if (nb * n_occ_b != static_cast<int>(scf.C_occ_k_beta[0].size())
                || nb < 1)
                throw std::runtime_error("gpw_stress analytic k: C_occ_k_beta "
                                         "shape is not nb * n_beta");
        } else {
            throw std::runtime_error("gpw_stress analytic k: cannot recover AO "
                                     "dimension from C_occ");
        }
        if (uks
            && (static_cast<int>(scf.C_occ_k_beta.size()) != nk
                || static_cast<int>(scf.eps_k_beta.size()) != nk))
            throw std::runtime_error("gpw_stress analytic k: missing "
                                     "C_occ_k_beta / eps_k_beta for UKS");
        if (borrow_density) {
            if (static_cast<int>(accepted_P_k.size()) != nk)
                throw std::logic_error(
                    "GPW k-point stress requires the accepted density");
        } else {
            rebuilt_P_k.resize(static_cast<std::size_t>(nk));
        }
        W_k.resize(static_cast<std::size_t>(nk));
        if (borrow_spin) {
            if (Pa_k.size() != kpts.size() || Pb_k.size() != kpts.size())
                throw std::logic_error("GPW k-point UKS stress requires both "
                                       "accepted spin densities");
        } else if (uks) {
            rebuilt_Pa_k.resize(static_cast<std::size_t>(nk));
            rebuilt_Pb_k.resize(static_cast<std::size_t>(nk));
        }
        for (int ik = 0; ik < nk; ++ik) {
            const auto k = static_cast<std::size_t>(ik);
            if (borrow_spin) {
                rebuilt_P_k[k] = Pa_k[k] + Pb_k[k];
                if (frac) {
                    W_k[k] = energy_weighted_from_frac(scf.C_k[k], scf.eps_k[k],
                                                       scf.f_k[k])
                             + energy_weighted_from_frac(scf.C_k_beta[k],
                                                         scf.eps_k_beta[k],
                                                         scf.f_k_beta[k]);
                } else {
                    W_k[k] = energy_weighted_from_occ(
                                 scf.C_occ_k[k], scf.eps_k[k], nb, n_occ_a, 1.0)
                             + energy_weighted_from_occ(scf.C_occ_k_beta[k],
                                                        scf.eps_k_beta[k], nb,
                                                        n_occ_b, 1.0);
                }
            } else if (uks) {
                if (frac) {
                    const auto& fa = scf.f_k[static_cast<std::size_t>(ik)];
                    const auto& fb = scf.f_k_beta[static_cast<std::size_t>(ik)];
                    rebuilt_Pa_k[static_cast<std::size_t>(ik)] =
                        density_from_frac(scf.C_k[static_cast<std::size_t>(ik)],
                                          fa);
                    CplxMatrix Wa = energy_weighted_from_frac(
                        scf.C_k[static_cast<std::size_t>(ik)],
                        scf.eps_k[static_cast<std::size_t>(ik)], fa);
                    rebuilt_Pb_k[static_cast<std::size_t>(ik)] =
                        fb.empty()
                            ? CplxMatrix(xt::zeros<Cplx>({nb, nb}))
                            : density_from_frac(
                                  scf.C_k_beta[static_cast<std::size_t>(ik)],
                                  fb);
                    CplxMatrix Wb =
                        fb.empty()
                            ? CplxMatrix(xt::zeros<Cplx>({nb, nb}))
                            : energy_weighted_from_frac(
                                  scf.C_k_beta[static_cast<std::size_t>(ik)],
                                  scf.eps_k_beta[static_cast<std::size_t>(ik)],
                                  fb);
                    rebuilt_P_k[static_cast<std::size_t>(ik)] =
                        Pa_k[static_cast<std::size_t>(ik)]
                        + Pb_k[static_cast<std::size_t>(ik)];
                    W_k[static_cast<std::size_t>(ik)] = Wa + Wb;
                } else {
                    if (static_cast<int>(
                            scf.eps_k[static_cast<std::size_t>(ik)].size())
                        < n_occ_a)
                        throw std::runtime_error("gpw_stress analytic k: eps_k "
                                                 "shorter than n_alpha");
                    if (n_occ_b > 0
                        && static_cast<int>(
                               scf.eps_k_beta[static_cast<std::size_t>(ik)]
                                   .size())
                               < n_occ_b)
                        throw std::runtime_error(
                            "gpw_stress analytic k: eps_k_beta shorter than "
                            "n_beta");
                    // Factor-1 per spin (matches gpw_forces multi-k UKS).
                    rebuilt_Pa_k[static_cast<std::size_t>(ik)] =
                        density_from_occ(
                            scf.C_occ_k[static_cast<std::size_t>(ik)], nb,
                            n_occ_a,
                            /*occ=*/1.0);
                    CplxMatrix Wa = energy_weighted_from_occ(
                        scf.C_occ_k[static_cast<std::size_t>(ik)],
                        scf.eps_k[static_cast<std::size_t>(ik)], nb, n_occ_a,
                        /*occ=*/1.0);
                    rebuilt_Pb_k[static_cast<std::size_t>(ik)] =
                        n_occ_b > 0
                            ? density_from_occ(
                                  scf.C_occ_k_beta[static_cast<std::size_t>(
                                      ik)],
                                  nb, n_occ_b, /*occ=*/1.0)
                            : CplxMatrix(xt::zeros<Cplx>({nb, nb}));
                    CplxMatrix Wb =
                        n_occ_b > 0
                            ? energy_weighted_from_occ(
                                  scf.C_occ_k_beta[static_cast<std::size_t>(
                                      ik)],
                                  scf.eps_k_beta[static_cast<std::size_t>(ik)],
                                  nb, n_occ_b, /*occ=*/1.0)
                            : CplxMatrix(xt::zeros<Cplx>({nb, nb}));
                    rebuilt_P_k[static_cast<std::size_t>(ik)] =
                        Pa_k[static_cast<std::size_t>(ik)]
                        + Pb_k[static_cast<std::size_t>(ik)];
                    W_k[static_cast<std::size_t>(ik)] = Wa + Wb;
                }
            } else if (frac) {
                const auto& f = scf.f_k[static_cast<std::size_t>(ik)];
                if (!borrow_density)
                    rebuilt_P_k[static_cast<std::size_t>(ik)] =
                        density_from_frac(scf.C_k[static_cast<std::size_t>(ik)],
                                          f);
                W_k[static_cast<std::size_t>(ik)] = energy_weighted_from_frac(
                    scf.C_k[static_cast<std::size_t>(ik)],
                    scf.eps_k[static_cast<std::size_t>(ik)], f);
            } else {
                if (static_cast<int>(
                        scf.eps_k[static_cast<std::size_t>(ik)].size())
                    < n_occ)
                    throw std::runtime_error(
                        "gpw_stress analytic k: eps_k shorter than n_occ");
                if (!borrow_density)
                    rebuilt_P_k[static_cast<std::size_t>(ik)] =
                        density_from_occ(
                            scf.C_occ_k[static_cast<std::size_t>(ik)], nb,
                            n_occ);
                W_k[static_cast<std::size_t>(ik)] = energy_weighted_from_occ(
                    scf.C_occ_k[static_cast<std::size_t>(ik)],
                    scf.eps_k[static_cast<std::size_t>(ik)], nb, n_occ);
            }
        }
        if (uks) {
            Pa_k_ptr = &Pa_k;
            Pb_k_ptr = &Pb_k;
        }
    } else if (uks) {
        if (scf.P.size() == 0 || scf.P_beta.size() == 0)
            throw std::runtime_error(
                "gpw_stress analytic UKS: missing P_alpha / P_beta");
        const int nb = static_cast<int>(P_gamma.shape(0));
        if (static_cast<int>(scf.C.shape(0)) != nb
            || static_cast<int>(scf.C.shape(1)) < method.n_alpha
            || static_cast<int>(scf.eps.size()) < method.n_alpha)
            throw std::runtime_error(
                "gpw_stress analytic UKS: converged C/eps (α) missing for W");
        if (method.n_beta > 0
            && (static_cast<int>(scf.C_beta.shape(0)) != nb
                || static_cast<int>(scf.C_beta.shape(1)) < method.n_beta
                || static_cast<int>(scf.eps_beta.size()) < method.n_beta))
            throw std::runtime_error(
                "gpw_stress analytic UKS: converged C/eps (β) missing for W");
        // Factor-1 energy-weighted densities (matches gpw_forces UKS).
        W_gamma =
            energy_weighted_gamma(scf.C, scf.eps, method.n_alpha, /*occ=*/1.0);
        if (method.n_beta > 0)
            W_beta = energy_weighted_gamma(scf.C_beta, scf.eps_beta,
                                           method.n_beta, /*occ=*/1.0);
        else
            W_beta = xt::zeros<double>({nb, nb});
        P_beta_ptr = &scf.P_beta;
        W_beta_ptr = &W_beta;
    } else {
        if (scf.P.size() == 0)
            throw std::runtime_error(
                "gpw_stress: reference SCF produced empty density matrix");
        const int nb = static_cast<int>(P_gamma.shape(0));
        if (static_cast<int>(scf.eps.size()) < n_occ
            || static_cast<int>(scf.C.shape(0)) != nb
            || static_cast<int>(scf.C.shape(1)) < n_occ)
            throw std::runtime_error(
                "gpw_stress analytic: converged C/eps missing for W build");
        W_gamma = energy_weighted_gamma(scf.C, scf.eps, n_occ, /*occ=*/2.0);
    }

    std::array<double, 6> stress{};
    for (int a = 0; a < 3; ++a) {
        if (!axes[static_cast<std::size_t>(a)])
            continue;
        const double sp = 1.0 + h;
        const double sm = 1.0 - h;

        std::vector<GpwAtom> plus = scale_axis(atoms, a, sp);
        std::vector<GpwAtom> minus = scale_axis(atoms, a, sm);

        const auto cell_plus = strained_cell(cell, a, sp);
        const auto cell_minus = strained_cell(cell, a, sm);

        // Fixed-v Hirshfeld ratios from the reference SCF (empty ⇒ free-atom).
        const std::vector<double>* vr_ptr =
            (method.hirshfeld && (method.ts || method.mbd)
             && !scf.volume_ratios.empty())
                ? &scf.volume_ratios
                : nullptr;
        if (method.hirshfeld && (method.ts || method.mbd) && vr_ptr == nullptr)
            throw std::runtime_error(
                "gpw_stress: hirshfeld set but SCF volume_ratios empty");

        double ep = 0.0, em = 0.0;
        if (kpath) {
            const auto& hierarchy = geometry.product_grid.levels;
            const auto tables = hierarchy.empty() ? GpwGridTables::none
                                                  : GpwGridTables::products;
            auto sample = [&](std::vector<GpwAtom> atoms_at_strain,
                              const std::array<double, 3>& cell_at_strain) {
                GpwGeometry strained(
                    std::move(atoms_at_strain), cell_at_strain,
                    method.cutoff_ry, method.eps_default,
                    /*periodic=*/true, tables,
                    static_cast<int>(hierarchy.size()),
                    geometry.product_rel_cutoff, method.progression_factor,
                    method.subgrid_cutoffs_ry, method.commensurate);
                strained.assemble_bloch_grid(kpts, method.eps_default);
                return energy_fixed_P_k(strained, method, P_k, W_k, Pa_k_ptr,
                                        Pb_k_ptr, vr_ptr);
            };
            ep = sample(std::move(plus), cell_plus);
            em = sample(std::move(minus), cell_minus);
        } else {
            // Follow the accepted geometry's density representation at each
            // strain. The CUDA single-grid product solver uses compact AO
            // quadrature for stress, as on the CPU single-grid path.
            const auto tables = geometry.cbg.npts > 0 ? GpwGridTables::compact
                                                      : GpwGridTables::products;
            const int levels =
                static_cast<int>(geometry.product_grid.levels.size());
            auto sample = [&](std::vector<GpwAtom> atoms_at_strain,
                              const std::array<double, 3>& cell_at_strain) {
                const GpwGeometry strained(
                    std::move(atoms_at_strain), cell_at_strain,
                    method.cutoff_ry, method.eps_default, !method.nonperiodic,
                    tables, levels, geometry.product_rel_cutoff,
                    method.progression_factor, method.subgrid_cutoffs_ry,
                    method.commensurate);
                return energy_fixed_P(strained, method, P_gamma, W_gamma,
                                      P_beta_ptr, W_beta_ptr, vr_ptr);
            };
            ep = sample(std::move(plus), cell_plus);
            em = sample(std::move(minus), cell_minus);
        }
        // σ_aa = −(1/Ω) ∂E/∂ε_aa  (CP2K STRESS_TENSOR convention).
        stress[static_cast<std::size_t>(a)] = -(ep - em) / (2.0 * h) / vol;
        stress[a] += workspace.d2_virial[a] / vol;
    }
    stress[3] = stress[4] = stress[5] = 0.0;
    return stress;
}

std::array<double, 6> gpw_stress_fd_impl(const std::vector<GpwAtom>& atoms,
                                         const GpwDft& method, double h,
                                         const std::array<bool, 3>& axes,
                                         const linalg::RealMatrix* guess_C) {
    validate_stress_projector(method);
    validate_stress_args(atoms, h, axes, "gpw_stress_fd");

    const double vol =
        method.cell_bohr()[0] * method.cell_bohr()[1] * method.cell_bohr()[2];
    if (!(vol > 0.0))
        throw std::invalid_argument("gpw_stress_fd: non-positive cell volume");

    std::array<double, 6> stress{};
    if (!axes[0] && !axes[1] && !axes[2])
        return stress;

    // Every independent strain sample starts from the same converged reference.
    // In particular UKS needs both spin densities, not alpha orbitals reused as
    // a beta guess. Never chain +h into -h or let axis order affect the seed.
    GpwDft reference_solver = GpwDftAccess::clone(method);
    GpwDftAccess::build(reference_solver, atoms);
    const GpwResult& reference =
        GpwDftAccess::run(reference_solver, atoms, guess_C);
    if (!reference.converged)
        throw std::runtime_error(
            "gpw_stress_fd: reference SCF did not converge");
    for (int a = 0; a < 3; ++a) {
        if (!axes[static_cast<std::size_t>(a)])
            continue;
        const double sp = 1.0 + h;
        const double sm = 1.0 - h;

        std::vector<GpwAtom> plus = scale_axis(atoms, a, sp);
        std::vector<GpwAtom> minus = scale_axis(atoms, a, sm);

        GpwDft mp = GpwDftAccess::clone(method);
        GpwDft mm = GpwDftAccess::clone(method);
        GpwDftAccess::set_cell(mp, strained_cell(method.cell_bohr(), a, sp));
        GpwDftAccess::set_cell(mm, strained_cell(method.cell_bohr(), a, sm));

        const double ep = scf_energy_ha(plus, mp, reference);
        const double em = scf_energy_ha(minus, mm, reference);
        stress[static_cast<std::size_t>(a)] = -(ep - em) / (2.0 * h) / vol;
    }
    stress[3] = stress[4] = stress[5] = 0.0;
    return stress;
}

} // namespace internal

namespace {
/// Unbuilt copy of `method` in the Frame's cell, plus the Frame's atoms.
std::pair<GpwDft, std::vector<internal::GpwAtom>>
method_at_frame(const Frame& frame, const GpwDft& method) {
    GpwDft m = internal::GpwDftAccess::clone(method);
    internal::GpwDftAccess::set_cell(m, internal::cell_from_box(frame.box));
    std::vector<internal::GpwAtom> atoms =
        internal::GpwDftAccess::atoms_from_frame(m, frame);
    return {std::move(m), std::move(atoms)};
}
} // namespace

std::array<double, 6> gpw_stress_fd(const Frame& frame, const GpwDft& method,
                                    double h, const std::array<bool, 3>& axes) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        auto result = gpw_stress_fd(native, method, h, axes);
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        const units::Conversion scale(
            e.energy() / (e.length() * e.length() * e.length()),
            source.pressure());
        for (auto& v : result)
            v = scale(v);
        return result;
    }
    auto [m, atoms] = method_at_frame(frame, method);
    std::array<double, 6> sigma =
        internal::gpw_stress_fd_impl(atoms, m, h, axes);
    for (double& v : sigma)
        v *= units::kHartreePerBohr3InEvPerAngstrom3;
    return sigma;
}

std::array<double, 6> GpwDft::stress(Frame& frame) {
    internal::validate_stress_projector(*this);
    if (units::needs_conversion(frame, "electronic")) {
        const auto source = units::PhysicalUnits::from_style(
            units::frame_profile(frame), units::reduced_reference(frame));
        const auto e = units::PhysicalUnits::from_style("electronic");
        auto result = units::evaluate_in(
            frame, "electronic", [&](Frame& native) { return stress(native); });
        const units::Conversion scale(
            e.energy() / (e.length() * e.length() * e.length()),
            source.pressure());
        for (auto& v : result)
            v = scale(v);
        return result;
    }
    internal::validate_stress_probe(stress_strain_h, stress_axes,
                                    "GpwDft::stress");
    const GpwResult& scf = run(std::as_const(frame));
    if (!scf.converged)
        throw std::runtime_error(
            "GpwDft::stress: SCF did not converge — raise max_iter or loosen "
            "tol; a stress at an unconverged density is not a derivative of "
            "anything");
    std::array<double, 6> sigma = internal::gpw_stress_at_state_impl(
        internal::GpwDftAccess::geometry(*this), *this, scf, workspace_,
        stress_strain_h, stress_axes);
    // kStress is the extensive virial W = σΩ [eV] (core/frame_schema.h).
    const double vol = frame.box.volume();
    auto& st = frame.meta.get(kStress);
    for (std::size_t k = 0; k < 6; ++k) {
        sigma[k] *= units::kHartreePerBohr3InEvPerAngstrom3;
        st[k] = sigma[k] * vol;
    }
    frame.meta.get(kEnergy) = scf.e_total * units::kHartreeInEv;
    if (ATV::units::has_frame_units(frame)) {
        const auto source = ATV::units::PhysicalUnits::from_style(
            ATV::units::frame_profile(frame),
            ATV::units::reduced_reference(frame));
        const auto native = ATV::units::PhysicalUnits::from_style("electronic");
        const ATV::units::Conversion pressure(native.pressure(),
                                              source.pressure());
        for (auto& value : sigma)
            value = pressure(value);
    }
    return sigma;
}

} // namespace gpw
} // namespace cpu
} // namespace ATV
