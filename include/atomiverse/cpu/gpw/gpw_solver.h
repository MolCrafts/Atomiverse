/// @file cpu/gpw/gpw_solver.h
/// @brief Concrete GPW (Gaussian and Plane Waves) DFT method — Driver node.
///
/// `GpwDft` is a `cpu::Driver<gpw::Phase>` (KS self-consistency loop node),
/// structurally parallel to `cpu::scf::MeanFieldMethod` / `cpu::pw::PW`. The Kohn-Sham
/// problem is solved in the contracted Gaussian AO basis (small dense generalized
/// eigenproblem H C = S C ε), while the Hartree + XC + long-range local
/// pseudopotential are evaluated on a uniform real-space grid (collocate / FFT
/// Poisson / integrate). It reuses only shared *physics/algebra* from public
/// headers — `cpu::linalg` (generalized eigensolve, density build) and
/// `cpu::xc` (`evaluate_xc`) — never another domain's `internal`.
///
/// Scope: closed-shell (RKS, `n_occ`) at Γ **or** on a Monkhorst-Pack k mesh
/// (`k_mesh` / explicit `k_points`; complex Bloch matrices per k, k-summed
/// density), optional **metallic occupation smearing** (Fermi–Dirac /
/// Methfessel–Paxton; multi-k RKS DIIS **and** OT, including OT+DFT+U+smear;
/// Mermin free energy), and unrestricted (UKS, `n_alpha`/`n_beta` with PADE
/// LSD or PBE/PBEsol GGA) at Γ **or** on the same k mesh (collinear dual
/// H_k, spin-resolved density/XC; multi-k UKS + FD/MP smear productized
/// (DIIS **and** OT); multi-k UKS OT+DFT+U product for integer occ **and**
/// for metallic smear — joint free-energy OT+U+smear). Periodic neutral
/// electrostatics via the GTH Gaussian core charge. Analytic forces cover
/// Γ RKS/UKS and multi-k RKS/UKS (`gpw_forces_analytic`); analytic cell
/// stress covers Γ RKS/UKS, multi-k RKS/UKS, and Dudarev DFT+U on Γ and
/// multi-k (`GpwDft::stress` via fixed-\(P_k^\sigma\) + BZ-averaged \(E_U\)).
#pragma once

#include <array>
#include <complex>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "atomiverse/core/planewave/dispersion.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/g0w0.h"           // G0W0Result
#include "atomiverse/cpu/gpw/gaussian_basis.h" // GaussianBasis
#include "atomiverse/cpu/gpw/gth_potential.h" // GthPotential, GthNonlocalChannel
#include "atomiverse/cpu/gpw/internal/dftd3.h"    // kD3Cp2kPairCutoffBohr
#include "atomiverse/cpu/gpw/internal/gpw_atom.h" // internal::GpwAtom
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/mp2.h" // Mp2Result
#include "atomiverse/cpu/gpw/rpa.h" // RpaResult
#include "atomiverse/cpu/gpw/stages/density_stage.h"
#include "atomiverse/cpu/gpw/stages/diagonalize_stage.h"
#include "atomiverse/cpu/gpw/stages/gpw_converged.h"
#include "atomiverse/cpu/gpw/stages/ks_build_stage.h"
#include "atomiverse/cpu/gpw/stages/mix_stage.h"
#include "atomiverse/cpu/linalg/matrix.h" // RealMatrix
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/electronic/smearing.h"
#include "atomiverse/molpy.hpp"

namespace ATV {
namespace cpu {
namespace gpw {

namespace internal {
struct GpwGeometry;
} // namespace internal

/// @brief Gross symmetrized PS or CP2K atom-local elementwise PS.
enum class PlusUProjector { GrossMulliken, NetMulliken };

/// @brief Final unscaled net occupations in contracted AO order.
struct PlusUOccupation {
    int atom;                 ///< Zero-based Frame row.
    int l;                    ///< Shell angular momentum.
    linalg::RealMatrix alpha; ///< Alpha occupations [electrons].
    linalg::RealMatrix beta;  ///< Beta occupations [electrons].
};

/// @brief Dudarev DFT+U (CP2K PLUS_U) on one element / angular-momentum shell.
///
/// Parameters are constructor args / members — no `PlusUConfig` bag.
struct PlusU {
    molrs::Element element =
        molrs::Element::H; ///< Correlated element (e.g. Ni).
    int l = 2; ///< Angular momentum of the correlated shell (d → 2).
    double u_minus_j_ev = 0.0; ///< Effective U−J [eV]; converted to Ha inside.

    PlusUProjector projector =
        PlusUProjector::GrossMulliken; ///< One convention per solve.

    PlusU() = default;
    /// @brief Select a correlated shell.
    /// @param element Correlated species.
    /// @param l Angular momentum.
    /// @param u_minus_j_ev Effective interaction [eV].
    /// @param projector Net requires Γ UKS without OT or smearing.
    PlusU(molrs::Element element, int l, double u_minus_j_ev,
          PlusUProjector projector = PlusUProjector::GrossMulliken)
        : element(element), l(l), u_minus_j_ev(u_minus_j_ev),
          projector(projector) {}
};

/// @brief Per-element GPW inputs: contracted Gaussian basis + GTH potential.
///
/// The method maps every atom's Z (`kAtom_atomic_number`) onto the matching entry of
/// `GpwDft::kinds`; a Z with no entry throws at `build()` / `run()`.
struct Kind {
    molrs::Element element; ///< Element this entry applies to.
    GaussianBasis
        basis;        ///< Contracted Gaussian basis (e.g. DZVP-MOLOPT-SR-GTH).
    GthPotential pot; ///< GTH pseudopotential (e.g. GTH-PADE-q1).

    /// @brief Bind one element to its basis and pseudopotential.
    /// @param element Element (Z) the entry applies to.
    /// @param basis Contracted Gaussian basis for that element.
    /// @param pot GTH pseudopotential for that element.
    Kind(molrs::Element element, GaussianBasis basis, GthPotential pot)
        : element(element), basis(std::move(basis)), pot(std::move(pot)) {}
};

/// @brief Reject an `XCType` GPW does not evaluate.
///
/// Supported: PADE, PBE, PBEsol, RevPBE, RPBE, BLYP, OptB88VdW. LSDA,
/// hybrids, range-separated hybrids, double hybrids and Custom throw.
/// A wider catalog than this method implements is allowed; this does not
/// add the missing kernels.
inline void require_gpw_xc(xc::XCType xc) {
    switch (xc) {
    case xc::XCType::PADE:
    case xc::XCType::PBE:
    case xc::XCType::PBEsol:
    case xc::XCType::RevPBE:
    case xc::XCType::RPBE:
    case xc::XCType::BLYP:
    case xc::XCType::OptB88VdW:
        return;
    default:
        throw std::invalid_argument(
            "GpwDft: XCType is not a GPW functional (PADE, PBE, PBEsol, "
            "RevPBE, RPBE, BLYP, OptB88VdW)");
    }
}

/// @brief GPW SCF result with an energy decomposition.
struct GpwResult {
    /// @brief Count doubly occupied Bloch orbitals from fixed RKS coefficients.
    /// @return Column counts in mesh order, empty for Γ-only, UKS or smearing.
    /// @throws std::logic_error if the orbital dimensions disagree.
    std::vector<std::size_t> fixed_rks_columns() const;

    double e_total =
        0.0; ///< total energy [Hartree] (free energy \(F\) when smearing).
    double e_kinetic = 0.0;  ///< Tr(P T)  (RKS: closed P; UKS: Tr((Pα+Pβ)T)).
    double e_loc_sr = 0.0;   ///< Tr(P V_loc^sr).
    double e_nonlocal = 0.0; ///< Tr(P V_nl).
    double e_es = 0.0; ///< total electrostatic (Hartree + e-ion-lr + ion-ion).
    double e_xc = 0.0; ///< XC energy.
    double e_disp =
        0.0; ///< DFT-D2/D3/D4/TS/MBD/XDM/vdW-DF/DF2/rVV10 dispersion [Hartree] (0 when off).
    /// @brief Fermi level \(\mu\) [Hartree] when metallic smearing is on (0 if fixed occ).
    double e_fermi = 0.0;
    /// @brief Entropy contribution \(-\sigma S\) [Hartree] folded into free energy (0 if fixed).
    double e_entropy = 0.0;
    /// @brief \(\sum_{k,b} w_k f_{kb}\) electron count after occupation fill.
    double n_elec_occ = 0.0;
    /// @brief Hirshfeld volume ratios \(V/V_{\mathrm{free}}\) when
    ///        `GpwDft::hirshfeld` was set (empty for free-atom TS/MBD).
    std::vector<double> volume_ratios;
    double e_dftu =
        0.0; ///< Dudarev DFT+U energy [Hartree] (0 when plus_u empty).
    /// @brief Net blocks for active shells in atom then input order.
    std::vector<PlusUOccupation> plus_u_occupations;
    /// @name k-point sampling payload (populated by multi-k RKS or multi-k UKS;
    /// empty for pure Γ runs). One entry per sampled k.
    /// @{
    std::vector<std::array<double, 3>> k_frac; ///< fractional k coordinates.
    std::vector<double> k_weights;             ///< quadrature weights (Σ = 1).
    /// @brief Band energies per k [Hartree], ascending; one vector per k
    ///        (length = linearly independent basis directions at that k).
    ///        Multi-k UKS: α channel; β bands live in `eps_k_beta`.
    std::vector<std::vector<double>> eps_k;
    /// @brief Multi-k UKS β band energies per k [Hartree] (empty for RKS / Γ).
    std::vector<std::vector<double>> eps_k_beta;
    /// @brief Complex Bloch MO coefficients per k (nb × m_k, columns =
    ///        orbitals, ascending energy). Empty for Γ runs. Multi-k RKS
    ///        and multi-k UKS α. Required for multi-k `GpwDft::mp2`
    ///        (closed-shell and unrestricted).
    std::vector<linalg::CplxMatrix> C_k;
    /// @brief Multi-k UKS β full Bloch MO coefficients per k (nb × m_k;
    ///        empty for RKS / Γ). Paired with `eps_k_beta`; virtual columns
    ///        feed multi-k UMP2.
    std::vector<linalg::CplxMatrix> C_k_beta;
    /// @brief Total sampled k-points after mesh / TR fold / explicit list.
    int n_kpts = 0;
    /// @brief k-points owned by this MPI rank under round-robin
    ///        (`ik = rank; ik < n_kpts; ik += nprocs`). Equals `n_kpts` when
    ///        MPI is inactive or `nprocs == 1`.
    int n_kpts_local = 0;
    /// @brief Occupied MO coefficients per k (k-path only): each entry is a
    ///        row-major complex matrix of shape `nb × n_occ` (RKS) or
    ///        `nb × n_alpha` (UKS α). Empty for pure Γ. Used by
    ///        `GpwDft::forces` / `GpwDft::stress` to rebuild \(P_k\) / \(W_k\)
    ///        on the **fixed-integer** path. Under metallic smearing the free-
    ///        energy force/stress path uses full `C_k` + `f_k` instead.
    std::vector<std::vector<std::complex<double>>> C_occ_k;
    /// @brief Multi-k UKS β occupied MOs per k: row-major `nb × n_beta`
    ///        (empty for RKS / Γ). Paired with `eps_k_beta`.
    std::vector<std::vector<std::complex<double>>> C_occ_k_beta;
    /// @brief Per-k band occupations after a metallic-smear SCF (empty when
    ///        `smearing == none`). RKS: \(f_b\in[0,2]\) band form, length =
    ///        `eps_k[ik].size()`. Multi-k UKS α: \(f_b\in[0,1]\) spinor form;
    ///        β lives in `f_k_beta`. Free-energy forces/stress rebuild
    ///        \(P_k=\sum_b f_b\,c_b c_b^\dagger\),
    ///        \(W_k=\sum_b f_b\varepsilon_b\,c_b c_b^\dagger\).
    std::vector<std::vector<double>> f_k;
    /// @brief Multi-k UKS β band occupations per k (empty for RKS / fixed occ).
    std::vector<std::vector<double>> f_k_beta;
    /// @brief Multi-k complex densities \(P_k\) (nb × nb Hermitian) after a
    ///        converged k-path SCF — the XL-BOMD advance payload. RKS: total
    ///        closed-shell \(P_k\) (occ = 2 fixed, or fractional when smear).
    ///        UKS: α-spin \(P_k^\alpha\) (occ = 1 or fractional). Empty for
    ///        pure Γ runs.
    std::vector<linalg::CplxMatrix> P_k;
    /// @brief Multi-k UKS β-spin densities \(P_k^\beta\) (nb × nb Hermitian;
    ///        empty for RKS / Γ). Paired with `P_k` for dual-spin XL-BOMD.
    std::vector<linalg::CplxMatrix> P_k_beta;
    /// @}
    double s2 = 0.0; ///< ⟨S²⟩ (Löwdin; RKS → 0; UKS after convergence).
    /// @brief Mulliken spin populations m_A = Nα−Nβ [e] per atom (empty if RKS).
    std::vector<double> mulliken_spin;
    bool converged = false;
    int iters = 0;

    /// @name Converged wavefunction (populated on convergence; empty otherwise).
    /// RKS: `P == build_density_matrix(C, n_occ, ·, 2)` from the closed H.
    /// UKS: `C`/`P`/`eps` are α; `C_beta`/`P_beta`/`eps_beta` are β.
    /// @{
    linalg::RealMatrix C; ///< MO coefficients α (or RKS), columns = orbitals.
    linalg::RealMatrix P; ///< Density matrix α (or RKS closed-shell P).
    std::vector<double> eps;      ///< Orbital energies α (or RKS) [Hartree].
    linalg::RealMatrix C_beta;    ///< UKS β MO coefficients (empty for RKS).
    linalg::RealMatrix P_beta;    ///< UKS β density (empty for RKS).
    std::vector<double> eps_beta; ///< UKS β orbital energies (empty for RKS).
    /// @}
    /// @name Fixed-density KS evaluation payload (Car–Parrinello / linearized-XL path)
    /// Populated when `GpwDft::run` is called with `max_iter == 0` and a
    /// density guess — one collocate→Poisson→XC→integrate, no SCF. Empty
    /// after a normal multi-iteration SCF, except Γ overlap `S` below.
    /// RKS: `H_ks` only. UKS: `H_ks` is
    /// \(H_\alpha\), `H_ks_beta` is \(H_\beta\). Multi-k RKS fixed-density
    /// fills `H_ks_k` / `S_k` (size == `n_kpts`) instead of the Γ fields;
    /// multi-k UKS additionally fills `H_ks_k_beta`.
    /// @{
    linalg::RealMatrix
        H_ks; ///< KS matrix H[P] / \(H_\alpha\) [Hartree] (nb × nb).
    linalg::RealMatrix
        H_ks_beta; ///< UKS \(H_\beta\) [Hartree] (empty for RKS).
    /// @brief Same-geometry Γ overlap (nb × nb), exported with C/P after
    /// normal or partial RKS/UKS SCF and for fixed-density evaluation.
    linalg::RealMatrix S;
    /// @brief Multi-k fixed-density KS matrices \(H_k\) [Hartree] (empty for Γ
    ///        / multi-iteration SCF). One Hermitian nb×nb per sampled k.
    ///        RKS: total. Multi-k UKS fixed-density: the α channel
    ///        \(H_k^\alpha\), paired with `H_ks_k_beta`.
    std::vector<linalg::CplxMatrix> H_ks_k;
    /// @brief Multi-k UKS β fixed-density KS matrices \(H_k^\beta\) [Hartree]
    ///        (empty for RKS / Γ / multi-iteration SCF). Size == `n_kpts`,
    ///        paired with `H_ks_k` — the dual-spin Bloch XL-BOMD/CPMD payload.
    std::vector<linalg::CplxMatrix> H_ks_k_beta;
    /// @brief Multi-k overlaps \(S_k\) at the evaluation geometry (empty for Γ
    ///        / multi-iteration SCF). Size == `n_kpts` with `H_ks_k`.
    std::vector<linalg::CplxMatrix> S_k;
    /// @}
};

/// @brief Concrete GPW DFT method — `cpu::Driver<gpw::Phase>` loop node.
///
/// Frame in / Frame out, same shape as `cpu::scf::RHF`:
///
/// @code{.cpp}
/// const auto element = molrs::Element::H;
/// std::vector<cpu::gpw::Kind> kinds;
/// kinds.emplace_back(element,
///                    cpu::gpw::GaussianBasis(element, "DZVP-MOLOPT-SR-GTH"),
///                    cpu::gpw::GthPotential(element, "GTH-PADE-q1"));
/// cpu::gpw::GpwDft dft(kinds, /*cutoff_ry=*/280.0, cpu::xc::XCType::PADE);
/// dft.build(frame);                  // fail-fast validation
/// dft.run(frame);                    // eV on frame.meta[kEnergy]
/// dft.forces(frame);                 // eV/Å on kAtom_f*, eV on kEnergy
/// @endcode
///
/// Geometry (positions [Å], Z in `kAtom_atomic_number`, orthorhombic `box`) comes from
/// the Frame; per-element basis + GTH from `kinds`; algorithm parameters are
/// public members (no `*Config`). `build()` runs one-time fail-fast validation
/// (no-fallback); `run()` is re-entrant and rebuilds geometry-dependent
/// structures per call (grids, lattice images, S/T/Vpp — same policy as
/// `PW`). All **DIIS** / linear-mix self-consistency paths (Γ RKS, Γ UKS,
/// multi-k RKS, multi-k UKS) are owned as Driver stages (`ks_build → mix →
/// diagonalize → density → check`) with path-local stage Ops. OT uses the
/// same loop: KS/gradient measurement followed by the orbital update, with
/// bounded line-search kernels inside that update. Move-only.
///
/// **CUDA product freeze:** a full CUDA GPW method must present this same
/// public shape (members + `build`/`run`/`last_result` + forces/stress family);
/// stage footholds under `cuda/gpw/internal/` compose under it and are never
/// the user API.
class GpwDft : public cpu::Driver<ATV::gpw::Phase> {
  public:
    bool requires_full_frame() const override { return true; }
    /// Un-hide `cpu::Driver::build()` (Plan compile) alongside `build(frame)`.
    using cpu::Driver<ATV::gpw::Phase>::build;

    // ── Identity (constructor arguments, fixed after construction) ────
    /// @brief Per-element basis + GTH potential, matched on Z (`kAtom_atomic_number`).
    const std::vector<Kind> kinds;
    /// @brief Explicit cutoffs below the finest grid [Ry], in descending order.
    const std::vector<double> subgrid_cutoffs_ry;
    const double cutoff_ry; ///< density grid cutoff [Ry].
    /// @brief LDA (PADE) or GGA (PBE / PBEsol / RevPBE / RPBE / BLYP /
    ///        OptB88VdW) exchange–correlation.
    const xc::XCType xc;

    // ── Knobs ──────────────────────────────────────────────────────────
    int ngrids = 1; ///< CP2K multigrid levels.
    /// @brief CP2K REL_CUTOFF [Ry]. Nonpositive values select the coarsest grid.
    double rel_cutoff = 40.0;
    /// @brief Ratio of successive cutoffs (dimensionless, > 1 for multiple levels).
    double progression_factor = 3.0;
    /// @brief Use CP2K commensurate FFTSG grids with a cutoff ratio of four.
    bool commensurate = false;
    /// @brief RKS doubly-occupied orbitals. 0 (default) derives
    ///        \(N_{\mathrm{val}}/2\) from the kinds' GTH valence charges at
    ///        `build()` (odd valence count throws — set `n_alpha`/`n_beta`).
    int n_occ = 0;
    /// UKS occupations (valence electrons per spin). When
    /// `n_alpha + n_beta > 0`, the unrestricted path is used and `n_occ` is
    /// ignored. High-spin O₂ (GTH-q6, 12 valence e⁻, multiplicity 3) → (7, 5).
    int n_alpha = 0;
    int n_beta = 0;
    int max_iter = 100; ///< max SCF iterations.
    double tol = 1e-8;  ///< SCF energy convergence [Hartree].
    /// @brief Maximum orthonormal KS-density commutator for DIIS [Hartree].
    /// Tighten alongside tol when differentiating forces (phonons/Hessians).
    double residual_tol = 1e-5;
    double eps_default = 1e-8; ///< Gaussian-tail cutoff.
    double mix = 0.5;          ///< linear density-mixing (diis_depth == 0).
    int diis_depth = 6;        ///< Pulay DIIS history depth.
    double lindep_threshold = 1e-8; ///< S-eigenvalue keep threshold.
    double level_shift = 0.0;       ///< virtual level shift [Hartree].
    bool nonperiodic = false;       ///< isolated (MT) Poisson solver.
    /// @brief Wrap home-pair tails like CP2K with MT electrostatics. No image pairs are added.
    bool mt_wrap_products = false;
    /// @brief Collocate the local short-range GTH term on the density grid.
    /// Set false to integrate it analytically. With k-points this also
    /// screens primitive pairs at sqrt(eps_default) and uses shared Gaussian
    /// product windows for density, potential and frozen bands.
    bool local_pp_on_grid = true;
    /// @brief Periodic D2, exclusive with other dispersion terms. The effective
    /// cutoff [Bohr] is twice CP2K R_CUTOFF. Override C6 in Ry Bohr⁶ (twice
    /// CP2K ATOMPARM) and R0 in Bohr to match Quickstep.
    std::optional<ATV::pw::D2> d2;
    bool d3 =
        false; ///< Grimme DFT-D3 zero damping (PBE). Exclusive vs d3bj/d4/ts/mbd/xdm.
    /// @brief Grimme DFT-D3 Becke–Johnson damping (PBE params, CP2K CN form).
    /// Mutually exclusive with `d3` / `d4` / `ts` / `mbd` / `xdm`.
    bool d3bj = false; ///< Grimme DFT-D3(BJ) dispersion.
    /// @brief Three-body ATM / C9 on top of `d3` or `d3bj` (CP2K
    ///        `CALCULATE_C9_TERM`). Ignored when neither D3 flag is set.
    bool d3_atm = false; ///< DFT-D3 Axilrod–Teller–Muto (C9).
    /// @brief DFT-D3 pair / ABC hard cutoff [Bohr], **doubled** convention:
    ///        CP2K `&PAIR_POTENTIAL R_CUTOFF x` (Å) sums to 2·x (it prints the
    ///        half). Default = CP2K default `R_CUTOFF 20.0` → 75.59 Bohr
    ///        (`kD3Cp2kPairCutoffBohr`). Energy, forces and stress all fold
    ///        the same value. Applies to `d3` / `d3bj` only.
    double d3_rcut_bohr = kD3Cp2kPairCutoffBohr;
    /// @brief Grimme DFT-D4 BJ damping (PBE params; periodic EEQ).
    /// Mutually exclusive with `d3` / `d3bj` / `ts` / `mbd` / `xdm`.
    /// Two-body only unless `d4_atm` is also set.
    bool d4 = false; ///< Grimme DFT-D4 dispersion.
    /// @brief Include Axilrod–Teller–Muto three-body (s9 = 1) with D4.
    ///        Requires `d4`. Default false (two-body product; `gpw-d4-water`).
    bool d4_atm = false;
    /// @brief Tkatchenko–Scheffler pairwise dispersion (PBE s_R=0.94, free-atom
    ///        volumes by default). Mutually exclusive with `d3` / `d3bj` / `d4` /
    ///        `mbd` / `xdm`.
    bool ts = false; ///< Tkatchenko–Scheffler (TS) dispersion.
    /// @brief Free-atom exchange-hole dipole moment (XDM) pairwise dispersion
    ///        (Becke–Johnson; QE NC-PBE a1/a2). Mutually exclusive with
    ///        `d3` / `d3bj` / `d4` / `ts` / `mbd` / `vdw_df` / `vdw_df2` /
    ///        `rvv10`. Geometry-only free-atom foothold (no Hirshfeld).
    bool xdm = false; ///< Free-atom XDM dispersion.
    /// @brief Many-body dispersion MBD@rsSCS (PBE β=0.83, free-atom volumes).
    ///        Default `mbd_k_mesh={0,0,0}` → isolated free-atom MBD@rsSCS.
    ///        Non-zero `mbd_k_mesh` → periodic Ewald + k-mesh (requires
    ///        `!nonperiodic`). Mutually exclusive with `d3` / `d3bj` / `d4` /
    ///        `ts` / `xdm` / `vdw_df` / `vdw_df2` / `rvv10`.
    bool mbd = false; ///< MBD@rsSCS dispersion.
    /// @brief MBD Brillouin-zone mesh (libMBD shift-½). All-zero keeps isolated
    ///        free-atom MBD; any positive component requires all three ≥ 1 and
    ///        a periodic cell. Typical ice / condensed-phase pin: `{2,2,2}`.
    int mbd_k_mesh[3] = {0, 0, 0};
    /// @brief Nonlocal vdW-DF correlation (DRSLL / DF1). Self-consistent
    ///        \(V_{\mathrm{nl}}\) each SCF step; analytic forces via veff;
    ///        \(E_{\mathrm{disp}}\) on the final SC density. CP2K
    ///        `VDW_POTENTIAL NON_LOCAL TYPE DRSLL`. Mutually exclusive with
    ///        `d3` / `d3bj` / `d4` / `ts` / `mbd` / `vdw_df2` / `rvv10`.
    ///        Periodic closed-shell RKS (Γ and Monkhorst-Pack k-point;
    ///        single-grid or REL_CUTOFF multigrid) and collinear UKS at Γ
    ///        and multi-k (UKS applies \(V_{\mathrm{nl}}[\rho]\) of the total
    ///        density \(\rho=\rho_\alpha+\rho_\beta\) to both spin
    ///        potentials on the fine grid before per-level restriction —
    ///        single-grid or REL_CUTOFF multigrid, product pins
    ///        `reg_gpw-vdw-uks` / `reg_gpw-vdw-uks-multigrid`; multi-k via
    ///        `build_uks_k_energy` / `fold_dispersion_k_uks`, product pin
    ///        `reg_gpw-vdw-uks-kpoints`).
    bool vdw_df = false; ///< vdW-DF (DRSLL) nonlocal correlation.
    /// @brief Nonlocal vdW-DF2 (LMKLL / DF2). Same SC product path as `vdw_df`;
    ///        Z_ab = −1.887. CP2K `NON_LOCAL TYPE LMKLL`. Same RKS (Γ/k) +
    ///        UKS (Γ and multi-k; single-grid or multigrid) scope as `vdw_df`.
    bool vdw_df2 = false; ///< vdW-DF2 (LMKLL) nonlocal correlation.
    /// @brief Nonlocal rVV10 (Sabatini et al.). SC product path; CP2K
    ///        `NON_LOCAL TYPE RVV10` (b=6.3, C=0.0093). Same RKS (Γ/k) +
    ///        UKS (Γ and multi-k; single-grid or multigrid) scope as `vdw_df`.
    bool rvv10 = false; ///< rVV10 nonlocal correlation.
    /// @brief Scale TS/MBD free-atom parameters by Hirshfeld \(V/V_{\mathrm{free}}\)
    ///        from the final SCF total valence density (post-SCF,
    ///        density-dependent). Requires `ts` or `mbd`. RKS and UKS (Γ and
    ///        multi-k); UKS uses \(\rho=\rho_\alpha+\rho_\beta\). Free-atom
    ///        path remains the default when false.
    bool hirshfeld = false; ///< Hirshfeld volume ratios for TS/MBD.
    /// @brief OT minimizer instead of diagonalization (Γ RKS / Γ UKS,
    ///        including Γ-UKS + Dudarev DFT+U via `plus_u`, multi-k
    ///        closed-shell RKS, multi-k RKS + metallic FD/MP smearing,
    ///        multi-k collinear UKS (integer **and** FD/MP smear),
    ///        multi-k RKS + Dudarev DFT+U (integer and with metallic
    ///        smear), and multi-k UKS + Dudarev DFT+U (integer **and**
    ///        with metallic smear — free-energy PR+ path).
    bool use_ot = false;
    /// @brief Monkhorst–Pack k mesh (CP2K `&KPOINTS SCHEME MONKHORST-PACK`
    ///        convention: κ_d = (2r − N_d − 1)/(2N_d), so even N is a
    ///        Γ-avoiding shifted mesh). `{1,1,1}` keeps the Γ-point path.
    ///        The k-point path supports periodic RKS (`n_occ`) or collinear UKS (`n_alpha`/`n_beta`);
    ///        multi-k Dudarev DFT+U (`plus_u`) is supported for SCF energy
    ///        (DIIS and OT, RKS and UKS; with or without metallic smear).
    ///        Multi-k RKS/UKS OT (`use_ot`) is product including all
    ///        OT+DFT+U and OT+DFT+U+smear combos; Γ-UKS OT+DFT+U is
    ///        product on the Γ path. Nonperiodic k-point calculations throw at `build()`.
    int k_mesh[3] = {1, 1, 1};
    /// @brief Fold ±k pairs by time reversal (exact for collinear RKS/UKS
    ///        without SOC; weights doubled on the retained partner).
    bool k_time_reversal = true;
    /// @brief Center generated Monkhorst–Pack meshes on Γ (CP2K GAMMA_CENTERED).
    /// Use this option with k_mesh only.
    bool k_gamma_centered = false;
    /// @brief Explicit fractional k list (CP2K `SCHEME GENERAL`); non-empty
    ///        overrides `k_mesh`. Same length as `k_point_weights`
    ///        (finite weights with a nonzero total are normalized to unit sum).
    std::vector<std::array<double, 3>> k_points;
    std::vector<double>
        k_point_weights; ///< Relative weights for `k_points` [dimensionless].
    /// @brief Dudarev PLUS_U entries (empty = off). U−J in eV on each entry.
    std::vector<PlusU> plus_u;
    /// @brief MP2 virtual-space cap for `mp2()` (0 = all kept virtuals).
    int mp2_n_virt = 0;
    /// @brief Product RI-GPW path for `mp2()` (plane-wave resolution of the
    ///        pair-density identity; Del Ben 2012 / CP2K MP2_GPW). `false`
    ///        keeps the Poisson real-space foothold tensor (DIRECT_CANONICAL
    ///        class). Isolated (`nonperiodic`) cells always use Poisson.
    bool mp2_ri = true;
    /// @brief Grimme opposite-spin scale for `mp2()` (1.0 = plain MP2;
    ///        SCS-MP2 1.2 — same member name as the molecular methods).
    double mp2_os_scale = 1.0;
    /// @brief Grimme same-spin scale for `mp2()` (1.0 = plain MP2; SCS 1/3).
    double mp2_ss_scale = 1.0;
    /// @brief Optional per-atom AFM/FM spin seed for the initial UKS density
    ///        (units-free sign/magnitude; size 0 or n_atoms). Applied only to
    ///        the cold-start densities, not as an external potential.
    std::vector<double> atom_spin_guess;
    /// @brief Metallic occupation smearing (default: fixed integer fillings).
    ///        Product path: multi-k RKS (DIIS **and** OT, with or without
    ///        `plus_u`) and multi-k collinear UKS (DIIS **and** OT), including
    ///        multi-k UKS OT + DFT+U + smear (`reg_ot-uks-dftu-smearing`).
    ATV::electronic::Smearing smearing = ATV::electronic::Smearing::none;
    /// @brief Smearing width [Ry] (QE `degauss` / CP2K \(k_B T_e\)). Required
    ///        `> 0` when `smearing != none`. Converted to Ha inside the SCF.
    double degauss = 0.02;
    /// @brief Methfessel–Paxton order \(N\) (used when `smearing == methfessel_paxton`).
    int mp_order = 1;
    /// @brief Extra empty bands beyond `n_occ` (RKS) or \(\max(n_\alpha,n_\beta)\)
    ///        (UKS) — CP2K `ADDED_MOS` / PW `extra_bands`. GPW diagonalizes the
    ///        full AO spectrum; this is API parity.
    int extra_bands = 0;
    /// @brief Dimensionless strain step of the fixed-\(P\) energy central FD
    ///        inside `stress()` (default 2e-3).
    double stress_strain_h = 2e-3;
    /// @brief Per-axis stress mask (x,y,z): a masked axis skips its strain
    ///        samples and reports σ exactly 0 — pair with the matching
    ///        `AnisotropicCellRelax` `relax_*` mask in variable-cell runs.
    std::array<bool, 3> stress_axes = {true, true, true};

    /// @brief GPW method with CP2K MGRID defaults (280 Ry and four levels).
    /// @param kinds One basis and GTH potential per element.
    /// @param xc Exchange–correlation functional.
    /// @param dispersion Optional periodic D2 correction (disabled by default).
    GpwDft(std::vector<Kind> kinds, xc::XCType xc,
           std::optional<ATV::pw::D2> dispersion = {});

    /// @brief GPW Kohn–Sham method.
    /// @param kinds One basis + GTH entry per element in the Frames to solve.
    /// @param cutoff_ry Density grid cutoff [Ry].
    /// @param xc Exchange–correlation functional.
    /// @param subgrid_cutoffs_ry Optional descending list of coarser cutoffs [Ry].
    /// @param dispersion Optional periodic D2 correction (disabled by default).
    GpwDft(std::vector<Kind> kinds, double cutoff_ry, xc::XCType xc,
           std::vector<double> subgrid_cutoffs_ry = {},
           std::optional<ATV::pw::D2> dispersion = {});
    ~GpwDft() override;
    GpwDft(const GpwDft&) = delete;
    GpwDft& operator=(const GpwDft&) = delete;
    GpwDft(GpwDft&&);
    GpwDft& operator=(GpwDft&&) = delete;

    /// @brief One-time fail-fast validation against a reference Frame.
    ///
    /// Reads the cell from `reference.box` (orthorhombic; Å → Bohr), maps
    /// every Z onto `kinds`, and derives `n_occ` from the valence count when
    /// RKS and `n_occ == 0`.
    /// @param reference Frame the method will be run on (positions [Å], Z in
    ///        `kAtom_atomic_number`, orthorhombic `box` [Å]).
    /// @throws std::invalid_argument when the Frame is empty, a Z has no
    ///         `Kind`, the box is sheared, the RKS valence count is odd with
    ///         `n_occ == 0`, or a parameter combination is unsupported.
    void build(const Frame& reference);

    /// @return true when this method is configured for UKS (`n_alpha+n_beta>0`).
    bool is_uks() const { return n_alpha + n_beta > 0; }

    /// @brief Run the GPW SCF (RKS or UKS) at the Frame's geometry.
    /// Multi-k execution under initialized MPI is collective on MPI_COMM_WORLD:
    /// all world ranks must call with matching method/geometry and call ordering.
    /// Independent per-rank replicas and split-communicator execution are not
    /// supported yet; no execution communicator is inferred from a Frame.
    ///
    /// Re-entrant: geometry and cell are re-read from `frame` on every call,
    /// so a Frame whose atoms or box moved since `build()` is solved as is.
    /// Writes the total energy [eV] (Mermin free energy under smearing) to
    /// `frame.meta[kEnergy]`.
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned result of this run [Hartree] (valid until the next
    ///         `run()` / `forces()`).
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::invalid_argument when a Z has no `Kind` or the box is
    ///         sheared.
    GpwResult& run(Frame& frame);

    /// @brief Const-geometry SCF: as `run(Frame&)` but writes nothing to the
    ///        Frame (results on the returned `GpwResult` / `last_result()`).
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned result of this run [Hartree].
    /// @throws as `run(Frame&)`.
    GpwResult& run(const Frame& frame);

    /// @brief SCF + analytic ionic forces at the Frame's geometry.
    ///
    /// One SCF (as `run`), then Hellmann–Feynman + Pulay forces at the
    /// converged density (Γ/multi-k, RKS/UKS, smearing, DFT+U, dispersion as
    /// configured). Writes `kAtom_fx/fy/fz` [eV/Å] (overwritten, not
    /// accumulated) and `frame.meta[kEnergy]` [eV].
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return The owned SCF result of this call [Hartree].
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::runtime_error when the SCF did not converge (forces at an
    ///         unconverged density are not a gradient of anything).
    GpwResult& forces(Frame& frame);

    /// @brief SCF + analytic cell stress at the Frame's geometry.
    ///
    /// One SCF, then Hellmann–Feynman central FD of the non-self-consistent
    /// energy at fixed \(P\) under orthorhombic diagonal strain (step
    /// `stress_strain_h`, axes `stress_axes`) at fixed fractional
    /// coordinates. Covers Γ RKS/UKS, multi-k RKS/UKS, metallic free-energy
    /// smearing, Dudarev DFT+U, and geometry-only dispersion rebuilt under
    /// strain. Off-diagonal shear is 0 (orthorhombic only). Sign:
    /// \(\sigma=-(1/\Omega)\partial E/\partial\varepsilon\). Writes the
    /// extensive virial \(W=\sigma\Omega\) [eV] to `frame.meta[kStress]`
    /// (overwritten) and the energy [eV] to `kEnergy`. Multi-SCF oracle:
    /// `gpw_stress_fd`.
    /// @param frame Positions [Å], Z in `kAtom_atomic_number`, orthorhombic box [Å].
    /// @return Voigt σ \((xx,yy,zz,xy,xz,yz)\) [eV/Å³].
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::runtime_error when the SCF did not converge.
    std::array<double, 6> stress(Frame& frame);

    /// @brief Display name in plan dumps and binding diagnostics.
    /// @return `"gpw"`.
    std::string name() const { return "gpw"; }
    /// @brief Energy source for an outer loop's validation.
    /// @return true.
    bool provides_energy() const override { return true; }
    /// @brief Force source for an outer loop's validation.
    /// @return true.
    bool provides_force() const override { return true; }
    int default_budget() const override { return max_iter; }

    /// @brief Nested mount (Born–Oppenheimer): remember the parent Runtime
    ///        and validate the configuration against its Frame.
    /// @param rt Parent Runtime.
    void build_on(cpu::Runtime& rt) override;
    /// @brief One nested Born–Oppenheimer solve at the frame's geometry and
    ///        cell, warm-started from the previous converged density. DIIS
    ///        stages run on the parent Runtime; energy [eV], analytic forces
    ///        [eV/Å] (when the phase requests forces) and the virial σΩ [eV]
    ///        (when the plan consumes stress) are accumulated onto the frame.
    ///        Electronic propagators (CPMD, XL-BOMD, second-generation CP)
    ///        stay on `GPWEvaluator`.
    /// @param ctx Parent Context (requests read from `ctx.exec`).
    /// @param frame Parent Frame.
    /// @param budget Hard SCF cap (including OT polish), at most `max_iter`.
    ///        Zero is rejected unless `max_iter==0` selects the existing
    ///        warm fixed-density mode.
    /// @return SCF iterations.
    int run_nested_erased(cpu::Context& ctx, cpu::Frame& frame,
                          int budget) override;
    /// @brief Detach from the parent Runtime.
    /// @param rt Parent Runtime.
    void destroy_on(cpu::Runtime& rt) override;

    /// @brief Result of the most recent run, default-constructed before it.
    const GpwResult& last_result() const { return result_; }

    /// @brief Orthorhombic cell [Bohr] of the most recent `build()` / `run()`.
    const std::array<double, 3>& cell_bohr() const { return cell_; }

    /// @brief GPW MP2 correlation on the converged orbitals of the last
    ///        `run()` — RKS Γ/multi-k or UKS Γ/multi-k (UMP2).
    ///
    /// **Γ RKS** (`n_kpts == 0`, closed-shell): product RI-GPW (`mp2_ri`,
    /// default true, periodic) or Poisson foothold (`mp2_ri = false` /
    /// isolated).
    ///
    /// **Γ UKS** (`n_alpha`/`n_beta`, no k-mesh): unrestricted MP2
    /// (same-spin αα/ββ + opposite-spin αβ; molecular / PySCF UMP2
    /// convention) on the dual α/β MO sets.
    ///
    /// **Multi-k RKS** (`n_kpts >= 1` with `C_k` populated): momentum-
    /// conserving RI-GPW sum over sampled k (Del Ben / CP2K `MP2_GPW` +
    /// `&KPOINTS`). Equal-weight meshes
    /// (\(E=\frac1{N_k}\sum_{k_i k_j k_a}\)); pair densities are complex,
    /// Coulomb via linear real Poisson on Re/Im. Requires `mp2_ri` product
    /// (Poisson multi-k foothold not offered). Prefer
    /// `k_time_reversal = false` so weights stay equal.
    ///
    /// **Multi-k UKS** (`n_alpha`/`n_beta` with `C_k` + `C_k_beta`): same
    /// momentum-conserving RI-GPW path with unrestricted doubles (SS αα/ββ
    /// + OS αβ). Requires `mp2_ri` and a periodic cell.
    ///
    /// Virtual space capped by `mp2_n_virt` (per spin for UMP2); `e_corr`
    /// applies `mp2_os_scale` / `mp2_ss_scale`.
    /// Runs at the geometry the last `run()` converged on.
    /// @return The owned MP2 result (valid until the next `mp2()`).
    /// @throws std::logic_error before `build()` or a converged `run()`.
    /// @throws std::invalid_argument for `use_ot` (no canonical virtuals),
    ///         when multi-k `C_k` / `C_k_beta` is missing, when multi-k
    ///         and `!mp2_ri`, when no virtuals remain, or for a vanishing
    ///         min HOMO–LUMO gap (< 1e-6 Ha).
    const Mp2Result& mp2();

    /// @brief GPW direct RPA (dRPA) correlation on the converged orbitals of
    ///        the last `run()` — Γ/multi-k RKS, or **Γ/multi-k UKS (URPA)**.
    ///
    /// **Γ RKS** (`n_kpts == 0`): Coulomb-only singlet Casida
    /// (\(\alpha_{\mathrm{hf}}=0\)) from the same \((ia|jb)\) path as
    /// `mp2()` (product RI-GPW when `mp2_ri` and periodic; else Poisson
    /// foothold), then Furche
    /// \(E_c=\tfrac12(\sum\Omega_s-\mathrm{Tr}\,A)\).
    ///
    /// **Multi-k RKS** (`n_kpts >= 1` with `C_k` populated): **finite-\(q\)
    /// inter-\(k\)** RI-GPW dRPA — for each transfer \(q\) on the closed MP
    /// mesh, Casida from transitions \(i_k\to a_{k+q}\) with Coulomb at
    /// \(q\), Furche-averaged
    /// \(E_c=\sum_q w_q\tfrac12(\sum_s\Omega_{q,s}-\mathrm{Tr}\,A_q)\).
    /// Requires `mp2_ri` product and a periodic cell. Prefer
    /// `k_time_reversal = false` so weights stay equal.
    ///
    /// **Γ UKS (URPA):** spin-conserving dRPA over α→α ⊕ β→β (Coulomb
    /// kernel, spins explicit — no closed-shell factor 2). Same-spin
    /// tensors via `mo_eri_ovov{,_ri}`; cross-spin via
    /// `mo_eri_ovov_ab{,_ri}`; Furche \(E_c\) from
    /// `internal::direct_rpa_uhf`. When \(C^\alpha\approx C^\beta\) and
    /// \(n_\alpha=n_\beta\), \(E_c\) dual-gates closed-shell dRPA.
    ///
    /// **Multi-k UKS (URPA):** finite-\(q\) inter-\(k\) spin-conserving
    /// dRPA on \(C_k\) / \(C_k^\beta\) (`internal::direct_rpa_uhf_energy_kpoints`).
    /// Requires `mp2_ri` and a periodic cell. Dual-gates multi-k RKS dRPA
    /// when \(C^\alpha\approx C^\beta\). `RpaResult::n_occ` / `n_virt` are
    /// spin-orbital totals (\(n_\alpha+n_\beta\), …); `omega_ha` length is
    /// the composite OV space \(n_{\mathrm{ov}}^\alpha+n_{\mathrm{ov}}^\beta\).
    ///
    /// Virtual space capped by `mp2_n_virt`. Total energy is dRPA@KS
    /// (\(E_{\mathrm{SCF}}+E_c\); no EXX replacement).
    /// Requires a converged canonical reference with fixed occupations.
    /// @return The owned RPA result (valid until the next `direct_rpa()`).
    /// @throws std::logic_error before `build()` or a converged `run()`,
    ///         or when UKS β orbitals are missing.
    /// @throws std::invalid_argument for smearing or `use_ot`, when multi-k `C_k` /
    ///         `C_k_beta` is missing, when multi-k and `!mp2_ri`, when no
    ///         virtuals remain, or for a vanishing HOMO–LUMO gap (< 1e-6 Ha).
    /// @throws std::runtime_error when the dRPA reduction is ill-conditioned.
    const RpaResult& direct_rpa();

    /// @brief Spectral G0W0 quasiparticle energies on the converged KS
    ///        orbitals of the last `run()` — Γ/multi-k RKS, or **Γ/multi-k
    ///        UKS (UGW)**.
    ///
    /// **RKS:** dRPA screening reuses the same dielectric path as multi-k
    /// `direct_rpa` / `mp2` (product RI-GPW when `mp2_ri` and periodic;
    /// multi-k requires `mp2_ri = true`). Correlation self-energy is the
    /// spectral sum over finite-\(q\) RPA poles. Exact-exchange diagonals
    /// use truncated (MT) Coulomb. Local \(v_{\mathrm{xc}}\) matches the SCF.
    ///
    /// **UKS (Γ and multi-k):** spin-conserving dRPA over α→α ⊕ β→β
    /// (Coulomb kernel, spins explicit), same-spin spectral
    /// \(\Sigma_c^\sigma\), per-spin MT \(\Sigma_x\), spin-resolved
    /// \(v_{\mathrm{xc}}^\sigma\). Multi-k uses finite-\(q\) inter-\(k\)
    /// \(W\) on `C_k` / `C_k_beta` (requires `mp2_ri = true`). Primary
    /// report is the **α-channel** spectrum / min-direct gap (dual-gates
    /// RKS G0W0 when \(n_\alpha=n_\beta\) and orbitals match).
    ///
    /// Virtual space for screening capped by `mp2_n_virt` (0 = all kept
    /// virtuals); QP levels cover every MO of the reported spectrum.
    /// Runs at the geometry the last `run()` converged on.
    /// @return The owned G0W0 result (valid until the next `g0w0()`).
    /// @throws std::logic_error before `build()` or a converged `run()`,
    ///         or when UKS β orbitals are missing.
    /// @throws std::invalid_argument for `use_ot`, when multi-k `C_k` /
    ///         `C_k_beta` is missing, when multi-k and `!mp2_ri`, when no
    ///         virtuals remain, or for a vanishing HOMO–LUMO gap
    ///         (< 1e-6 Ha).
    /// @throws std::runtime_error when the dRPA reduction is ill-conditioned.
    const G0W0Result& g0w0();

  private:
    friend struct internal::GpwDftAccess;

    /// @brief Atom-level validation behind `build(frame)` (cell already set).
    void build_atoms_(const std::vector<internal::GpwAtom>& reference);

    /// @brief Atom-level SCF behind `run(frame)`.
    ///
    /// @param source_frame Original coordinates in Å for D2, null for atom-only probes.
    /// @param atoms Atom set at the current geometry [Bohr].
    /// @param guess_C Optional warm-start MO coefficients from an earlier run.
    /// @param guess_P Optional initial-density override (n_ao × n_ao) —
    ///        XL-BOMD auxiliary density or SGCP ASPC prediction. RKS: total
    ///        closed-shell \(P\). UKS: \(P_\alpha\) (requires non-null
    ///        `guess_P_beta`). DIIS replaces the C0-derived \(P\); OT purifies
    ///        it to natural orbitals seeding the manifold. Γ path only.
    /// @param guess_P_beta Optional UKS \(P_\beta\) (null for RKS; both spin
    ///        guesses are required together).
    /// @param guess_P_k Optional multi-k initial densities (size == `n_kpts`;
    ///        RKS total / UKS α). Real `guess_P` with a k mesh throws.
    /// @param guess_P_k_beta Optional multi-k UKS β densities.
    /// @return The owned result of this run.
    /// @throws std::logic_error when called before `build()`.
    /// @throws std::invalid_argument for partial / wrong-spin / wrong-path
    ///         guesses or shape / count mismatch.
    GpwResult&
    run_atoms_(const Frame* source_frame, std::vector<internal::GpwAtom> atoms,
               const linalg::RealMatrix* guess_C = nullptr,
               const linalg::RealMatrix* guess_P = nullptr,
               const linalg::RealMatrix* guess_P_beta = nullptr,
               const std::vector<linalg::CplxMatrix>* guess_P_k = nullptr,
               const std::vector<linalg::CplxMatrix>* guess_P_k_beta = nullptr);

    /// @brief Γ overlap \(S\) at `atoms` — basis assembly only; bit-identical
    ///        to the `GpwResult::S` of a fixed-density run at that geometry.
    /// @throws std::invalid_argument on the k-point path.
    linalg::RealMatrix
    overlap_atoms_(const std::vector<internal::GpwAtom>& atoms) const;

    /// @brief Multi-k Bloch overlaps \(S_k\) at `atoms` (k-point twin of
    ///        `overlap_atoms_`).
    /// @throws std::invalid_argument on the Γ path.
    std::vector<linalg::CplxMatrix>
    overlap_k_atoms_(const std::vector<internal::GpwAtom>& atoms) const;

    /// @brief Full SCF body (was free `run_gpw_scf_impl`); owns path dispatch.
    GpwResult run_impl_(const internal::GpwGeometry& geometry,
                        internal::GpwWorkspace& workspace,
                        const linalg::RealMatrix* guess_C,
                        const linalg::RealMatrix* guess_P,
                        const linalg::RealMatrix* guess_P_beta,
                        const std::vector<linalg::CplxMatrix>* guess_P_k,
                        const std::vector<linalg::CplxMatrix>* guess_P_k_beta);

    /// @brief Wire path-local stage Ops + compile Plan (rebinds after move).
    /// @param ks   `gpw::Phase::ks_build` body (residual gate sets skip_).
    /// @param mix  `gpw::Phase::mix` body (skipped when skip_).
    /// @param diag `gpw::Phase::diagonalize` body (skipped when skip_).
    /// @param dens `gpw::Phase::density` body (skipped when skip_).
    void ensure_path_stages_(KsBuildStage::Op ks, MixStage::Op mix,
                             DiagonalizeStage::Op diag, DensityStage::Op dens,
                             bool respect_nostop = true);

    /// @brief Path-local Op factory: receives DIIS gate refs, returns stage Ops.
    using PathOpFactory = std::function<std::tuple<
        KsBuildStage::Op, MixStage::Op, DiagonalizeStage::Op, DensityStage::Op>(
        bool& skip, double& e_total, double& err_norm, double& prev_energy)>;

    /// @brief Wire factory Ops onto gate fields and run the Driver loop.
    /// @param factory Builds path Ops bound to the shared DIIS gate.
    /// @param max_iter SCF iteration budget (dimensionless).
    /// @param res Result buffer (writes iters / e_total / converged).
    /// @return true if the residual gate fired (Driver converged).
    bool drive_path_diis_(PathOpFactory factory, int max_iter, GpwResult& res);

    /// @brief One OT measurement and orbital-update operation per Driver step.
    /// Measurement returns the original convergence gate and physical residual.
    /// Update returns true only for an exhausted bounded polish, never success.
    using OtMeasure = std::function<std::pair<bool, double>(int)>;
    using OtUpdate = std::function<bool(int)>;
    bool drive_path_ot_(OtMeasure measure, OtUpdate update, int max_iter,
                        GpwResult& res);

    /// @brief Drop wired stages / Plan / criteria so the next ensure rebinds.
    void reset_built_driver_();

    /// @brief setup_pass → step_once × max_iter → poll_criteria → teardown.
    /// @param max_iter SCF iteration budget (dimensionless).
    /// @param res Result buffer (writes iters / e_total / converged).
    /// @return true if the residual gate fired (Driver converged).
    bool drive_stage_loop_(int max_iter, GpwResult& res);

    /// @brief Stages fixed by ensure; nothing user-suppliable.
    void validate_components() const override {}

    /// @brief Γ RKS DIIS: seed RealMatrix loop state, wire Ops, drive stages.
    /// @return true if the residual gate fired (Driver converged).
    bool drive_gamma_rks_diis_(
        linalg::RealMatrix P, const linalg::RealMatrix& S,
        const linalg::RealMatrix& X, linalg::RealMatrix C_prev, int n_occ,
        int nb, bool use_diis, double mix, double level_shift, int max_iter,
        double tol, double diis_err_tol, int diis_depth,
        std::function<void(const linalg::RealMatrix& P, linalg::RealMatrix& H,
                           double& e_total)>
            build_H,
        GpwResult& res);

    /// @brief Γ UKS DIIS: wire dual-spin Ops, drive stages.
    /// @return true if the residual gate fired (Driver converged).
    bool drive_gamma_uks_diis_(
        linalg::RealMatrix& Pa, linalg::RealMatrix& Pb,
        linalg::RealMatrix& Ca_prev, linalg::RealMatrix& Cb_prev,
        const linalg::RealMatrix& S, const linalg::RealMatrix& X, int n_alpha,
        int n_beta, int nb, bool use_diis, double mix, double level_shift,
        int max_iter, double tol, double diis_err_tol, int diis_depth,
        bool do_dftu,
        std::function<
            std::tuple<linalg::RealMatrix, linalg::RealMatrix, double>(
                const linalg::RealMatrix& Pa, const linalg::RealMatrix& Pb)>
            build_uks_H,
        GpwResult& res);

    std::array<double, 3>
        cell_{}; ///< Orthorhombic cell [Bohr] (from Frame box).
    std::unique_ptr<const internal::GpwGeometry> geometry_;
    internal::GpwWorkspace workspace_;
    GpwResult result_;       ///< Owned result buffer (last run).
    Mp2Result mp2_result_;   ///< Owned MP2 result buffer (last mp2()).
    RpaResult rpa_result_;   ///< Owned RPA result buffer (last direct_rpa()).
    G0W0Result g0w0_result_; ///< Owned G0W0 result buffer (last g0w0()).
    bool built_ = false;     ///< Whether build() validated the configuration.
    bool solving_ = false;   ///< Reject reentry from user lifecycle callbacks.
    /// Parent Runtime while nested (`build_on`); null for standalone entries.
    cpu::Runtime* host_runtime_ = nullptr;
    /// True during a nested solve: `drive_stage_loop_` steps on the host.
    bool nested_active_ = false;
    int nested_budget_ =
        -1; ///< Call-scoped cap; public max_iter never changes.

    // ── Shared DIIS gate flag + Γ RKS loop matrices (path Ops capture) ──
    linalg::RealMatrix loop_P_;
    linalg::RealMatrix loop_S_;
    linalg::RealMatrix loop_X_;
    linalg::RealMatrix loop_H_;
    linalg::RealMatrix loop_H_ext_;
    linalg::RealMatrix loop_err_;
    linalg::RealMatrix loop_C_;
    double loop_e_total_ = 0;
    double loop_err_norm_ = 0;
    double loop_prev_energy_ = std::numeric_limits<double>::quiet_NaN();
    bool loop_skip_update_ = false;
    int loop_iteration_ = 0;
    bool loop_ot_path_ = false; ///< OT updates can carry a newer trial energy.
    bool driver_built_ = false;
    const void* wired_self_ = nullptr;

    std::unique_ptr<KsBuildStage> ks_build_stage_;
    std::unique_ptr<MixStage> mix_stage_;
    std::unique_ptr<DiagonalizeStage> diag_stage_;
    std::unique_ptr<DensityStage> density_stage_;
    std::unique_ptr<GpwConverged> converged_stage_;
};

/// @brief Finite-difference forces F_a = -dE/dR_a via central differences
///        (oracle / twin of `GpwDft::forces`).
///
/// Runs a fresh copy of `method` at ±h displacements of each atom along each
/// axis (6·N SCF solves). Correct but expensive — the product path is
/// `GpwDft::forces`. `frame` is not modified.
/// @param frame Geometry (positions [Å], Z in `kAtom_atomic_number`, orthorhombic box).
/// @param method Configured method (parameters + kinds; need not be built).
/// @param h Displacement step [Å] (default 10⁻³ Bohr).
/// @return Forces [eV/Å], one xyz triple per atom.
std::vector<std::array<double, 3>>
gpw_forces_fd(const Frame& frame, const GpwDft& method,
              double h = 1e-3 * units::kBohrInAngstrom);

/// @brief Multi-SCF strain-FD cell stress σ [eV/Å³] (oracle / twin of
///        `GpwDft::stress`).
///
/// Fully re-converges the SCF at each strained cell (±h per diagonal axis).
/// Same sign convention and orthorhombic scope as `GpwDft::stress`. Use only
/// for dual-gate tests and finite-difference twins — not the product hot path.
///
/// @param frame Geometry (positions [Å], Z, orthorhombic box [Å]); unchanged.
/// @param method Configured method (parameters + kinds; need not be built).
/// @param h Dimensionless strain step (default 2e-3).
/// @param axes Per-axis mask (x,y,z); masked axes report exactly 0.
/// @return Voigt stress [eV/Å³].
std::array<double, 6>
gpw_stress_fd(const Frame& frame, const GpwDft& method, double h = 2e-3,
              const std::array<bool, 3>& axes = {true, true, true});

} // namespace gpw
} // namespace cpu
} // namespace ATV
