/// @file regressions/gpw/gpw-ts-stress/reg_gpw-ts-stress.cpp
/// @brief END-TO-END: Γ GPW analytic cell stress folds free-atom TS dispersion.
///
/// The capability: TS is geometry-only, so the fixed-\(P\) stress Lagrangian
/// must **rebuild** \(E_{\mathrm{disp}}^{TS}\) at every strained cell —
/// otherwise the analytic stress differentiates a different functional than
/// the one the SCF converged. The fold shipped with the D3/D4/MBD stress wave;
/// this case carries its dedicated pins. Gates:
///   A. Unstrained `E_disp` matches the offline **libMBD** pure-RS pin (the
///      genuine-oracle anchor of the `gpw-ts-ice` pin).
///   B. `E_disp` at each strained cell (±h per axis, fixed fractional
///      coordinates — the exact geometry the stress Lagrangian rebuilds)
///      matches fresh offline libMBD pins point by point.
///   C. Analytic fixed-\(P\) stress vs the multi-SCF strain-FD oracle
///      (`gpw_stress_fd`, TS folded through a full re-SCF at each strain).
///   D. \(\sigma(\mathrm{ts}) - \sigma(\mathrm{plain})\) equals the libMBD
///      strain-FD dispersion term \(-\Delta E_{\mathrm{disp}}/(2h\Omega)\).
///   E. Orthorhombic off-diagonals exactly zero; `kStress` unit conversion.
///
/// Public API only at the product path (GPWEvaluator + Evaluate). Offline
/// libMBD pins in REFERENCE.md; no live oracle at ctest time.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/ts_dispersion.h"
#include "atomiverse/molpy.hpp"
#include "harness/registry.h"

namespace atv_reg_gpw_gpw_ts_stress {

using namespace ATV;

namespace {

constexpr double kAng2Bohr = 1.0 / 0.52917720859;

// ── Offline libMBD pins (Fortran get_ts_energy, pure-RS branch, rcut 50 Å,
// libmbd 88069c6; tools/cp2k_oracle/inputs/gpw-ts-stress/, REFERENCE.md) ────
// Periodic water dimer, 12 Å cube, free-atom α₀/C₆/R_vdW, Fermi s_R=0.94,
// d=20. Unstrained value anchors the same number as the gpw-ts-ice pin.
constexpr double kEDispRef = -6.0996307733860822e-04; // Ha
// Strained cells: axis scale 1±h at fixed fractional coordinates, h = 2e-3.
constexpr double kStrainH = 2.0e-3;
constexpr double kEDispStrain[3][2] = {
    // {+h, −h} per axis
    {-6.1278297256613687e-04, -6.0709134569744607e-04}, // x
    {-6.0992605267944588e-04, -6.1000059619617259e-04}, // y
    {-6.0996696060335368e-04, -6.0995897233070745e-04}, // z
};
constexpr double kEDispTol = 1.0e-8; // Ha (measured 1e-15 class)

// C: analytic fixed-P vs multi-SCF strain-FD — same tier as the sibling
// dispersion stress regressions (reg_gpw-mbd-stress / reg_gpw-d4-stress).
constexpr double kAnFdTol = 2.0e-5;     // Ha/Bohr³
constexpr double kOffDiagTol = 1.0e-12; // Ha/Bohr³ (must be exactly 0)
constexpr double kDiagFloor = 1.0e-10;  // Ha/Bohr³ — stress must be nonzero
// D: σ(ts)−σ(plain) vs the libMBD FD dispersion term. E_disp is additive and
// geometry-only (never enters the KS potential), so the electronic Lagrangian
// cancels; residual is pin parity (≤ 2·1e-15/(2hΩ) ≈ 4e-17) + SCF noise
// between the two runs. Same tier as gpw-mbd-kpoint-stress gate D.
constexpr double kWireTol = 2.0e-9;  // Ha/Bohr³
constexpr double kWallBudget = 60.0; // s (product path)

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    } else {
        std::printf("  ok: %s\n", what);
    }
}

} // namespace

int run() {
    using clock = std::chrono::steady_clock;

    constexpr double L = 12.0; // Å, PERIODIC XYZ
    const int z[6] = {8, 1, 1, 8, 1, 1};
    const double xs[6] = {0.000000, 0.758602, 0.758602,
                          3.000000, 3.758602, 3.758602};
    const double ys[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double zs[6] = {0.000000, 0.504284, -0.504284,
                          0.000000, 0.504284, -0.504284};

    // ── B: E_disp under strain vs fresh libMBD pins (geometry-only) ───────
    std::vector<int> Z(z, z + 6);
    constexpr double kRcutTs = 50.0 * kAng2Bohr; // ATV/gpw_stress convention
    double sigma_ts_pin[3] = {0.0, 0.0, 0.0};
    const double vol_bohr3 = std::pow(L * kAng2Bohr, 3);
    {
        double max_derr = 0.0;
        for (int a = 0; a < 3; ++a) {
            double e_pm[2] = {0.0, 0.0};
            for (int s = 0; s < 2; ++s) {
                const double scale = 1.0 + (s == 0 ? kStrainH : -kStrainH);
                std::vector<std::array<double, 3>> pos(6);
                double cell[3] = {L * kAng2Bohr, L * kAng2Bohr, L * kAng2Bohr};
                cell[a] *= scale;
                for (int i = 0; i < 6; ++i) {
                    pos[static_cast<std::size_t>(i)] = {xs[i] * kAng2Bohr,
                                                        ys[i] * kAng2Bohr,
                                                        zs[i] * kAng2Bohr};
                    pos[static_cast<std::size_t>(i)]
                       [static_cast<std::size_t>(a)] *= scale;
                }
                const auto r = cpu::gpw::ts_pbe(Z, pos, cell,
                                                /*periodic=*/true, kRcutTs);
                e_pm[s] = r.energy;
                const double derr = std::abs(r.energy - kEDispStrain[a][s]);
                max_derr = std::max(max_derr, derr);
            }
            sigma_ts_pin[a] = -(kEDispStrain[a][0] - kEDispStrain[a][1])
                              / (2.0 * kStrainH) / vol_bohr3;
            std::printf("  axis %d strained E_disp = {%.14e, %.14e} Ha  "
                        "sigma_TS_pin=%.6e Ha/Bohr3\n",
                        a, e_pm[0], e_pm[1], sigma_ts_pin[a]);
        }
        std::printf("B max|E_disp(strain) - libMBD| = %.3e Ha\n", max_derr);
        check(max_derr <= kEDispTol, "B strained E_disp vs libMBD pins");
    }

    // ── A + product: Γ GPW evaluator with TS, analytic stress ─────────────
    cpu::Frame frame(6);
    for (int i = 0; i < 6; ++i) {
        frame.span(kAtom_atomic_number)[i] = z[i];
        frame.span(kAtom_x)[i] = xs[i];
        frame.span(kAtom_y)[i] = ys[i];
        frame.span(kAtom_z)[i] = zs[i];
    }
    frame.box = cpu::Box::cubic(L);

    const cpu::gpw::Kind O{
        molrs::Element::O,
        cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-SR-GTH"),
        cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
    const cpu::gpw::Kind H{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-SR-GTH"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};

    cpu::gpw::GpwDft dft{{O, H}, 120.0, cpu::xc::XCType::PBE};
    dft.max_iter = 120;
    dft.tol = 1e-6;
    dft.mix = 0.4;
    dft.nonperiodic = false;
    dft.ts = true;
    cpu::gpw::GPWEvaluator eval(std::move(dft));
    eval.compute_forces = false;
    eval.compute_stress = true;
    eval.stress_use_fd = false;
    eval.method().stress_strain_h = kStrainH;

    const auto t0 = clock::now();
    cpu::Evaluate driver;
    driver.on(evaluate::Phase::evaluate).add_ref(eval);
    driver.enable_profiling(ATV::ProfileLevel::off);
    driver.build();
    driver.run(frame);
    const auto t1 = clock::now();
    const double wall_product_s =
        std::chrono::duration<double>(t1 - t0).count();

    check(eval.last_result().converged, "A Γ SCF converged");
    const double e_disp = eval.last_result().e_disp;
    std::printf("A E_disp = %.14e Ha (libMBD pin %.14e, |d|=%.2e)\n", e_disp,
                kEDispRef, std::abs(e_disp - kEDispRef));
    check(std::isfinite(e_disp) && std::abs(e_disp - kEDispRef) <= kEDispTol,
          "A E_disp equals the libMBD pure-RS pin");

    const auto& san = eval.last_stress_ha_bohr3();
    for (int k = 3; k < 6; ++k)
        check(std::abs(san[static_cast<std::size_t>(k)]) <= kOffDiagTol,
              "E orthorhombic off-diagonal exactly 0");

    // ── C: multi-SCF strain-FD oracle on the same method ──────────────────
    auto make_cfg = [&](bool ts) {
        cpu::gpw::GpwDft m{{O, H}, 120.0, cpu::xc::XCType::PBE};
        m.n_occ = 8;
        m.max_iter = 120;
        m.tol = 1e-6;
        m.mix = 0.4;
        m.nonperiodic = false;
        m.local_pp_on_grid = true;
        m.ts = ts;
        return m;
    };

    const auto t2 = clock::now();
    // Public paths return eV/Å³; gates and prints stay in Ha/Bohr³.
    constexpr double kToHaBohr3 = 1.0 / units::kHartreePerBohr3InEvPerAngstrom3;
    auto sfd = cpu::gpw::gpw_stress_fd(frame, make_cfg(true), kStrainH);
    for (auto& v : sfd)
        v *= kToHaBohr3;
    const auto t3 = clock::now();
    const double wall_fd_s = std::chrono::duration<double>(t3 - t2).count();

    double max_diag_err = 0.0;
    double max_diag = 0.0;
    const char* names[3] = {"xx", "yy", "zz"};
    for (int a = 0; a < 3; ++a) {
        const double an = san[static_cast<std::size_t>(a)];
        const double fd = sfd[static_cast<std::size_t>(a)];
        check(std::isfinite(an) && std::isfinite(fd),
              "C finite stress components");
        max_diag_err = std::max(max_diag_err, std::abs(an - fd));
        max_diag = std::max(max_diag, std::abs(an));
        std::printf("  sigma_%s  analytic=% .8e  fd=% .8e  |d|=%.3e Ha/Bohr3\n",
                    names[a], an, fd, std::abs(an - fd));
    }
    check(max_diag > kDiagFloor, "C stress diagonal nonzero");
    std::printf("C max|sigma_an - sigma_fd| = %.3e Ha/Bohr3\n", max_diag_err);
    check(max_diag_err <= kAnFdTol, "C analytic vs multi-SCF FD diagonal");

    // ── D: TS wiring — sigma(ts) − sigma(plain) vs the libMBD FD term ─────
    // stress() writes kStress/kEnergy: run it on a copy so the kStress
    // gate below still reads the evaluator's published value.
    std::array<double, 6> s_plain{};
    {
        cpu::Frame fp = frame;
        cpu::gpw::GpwDft plain = make_cfg(false);
        plain.stress_strain_h = kStrainH;
        plain.build(fp);
        s_plain = plain.stress(fp);
        for (auto& v : s_plain)
            v *= kToHaBohr3;
    }
    double max_wire = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double shift = san[static_cast<std::size_t>(a)]
                             - s_plain[static_cast<std::size_t>(a)];
        const double d = std::abs(shift - sigma_ts_pin[a]);
        max_wire = std::max(max_wire, d);
        std::printf("  sigma_%s  shift=% .6e  libmbd_pin=% .6e  |d|=%.3e\n",
                    names[a], shift, sigma_ts_pin[a], d);
    }
    check(max_wire <= kWireTol,
          "D sigma(ts)-sigma(plain) equals the libMBD strain-FD term");

    // ── E: Frame kStress unit conversion (eV/Å³) ──────────────────────────
    // kStress is the extensive Voigt virial [eV]: the method's Ha/Bohr^3
    // return stays intensive, so the published value is sigma * V.
    const double kStressVolA3 = frame.box.volume();
    const auto& st = frame.meta.get(kStress);
    const double ha_bohr3_to_ev_a3 =
        units::kHartreeInEv
        / (units::kBohrInAngstrom * units::kBohrInAngstrom
           * units::kBohrInAngstrom);
    bool conv_ok = true;
    for (int k = 0; k < 3; ++k) {
        const double expect =
            san[static_cast<std::size_t>(k)] * ha_bohr3_to_ev_a3 * kStressVolA3;
        if (std::abs(st[static_cast<std::size_t>(k)] - expect)
            > 1e-9 * kStressVolA3)
            conv_ok = false;
    }
    check(conv_ok, "E kStress unit conversion");

    check(wall_product_s <= kWallBudget, "product wall <= 60 s");

    std::printf("gpw-ts-stress  |dE_disp|=%.2e Ha  "
                "max|an-fd|=%.3e  max|wire|=%.3e Ha/Bohr3  iters=%d  "
                "wall_product=%.2f s  wall_fd_twin=%.2f s\n",
                std::abs(e_disp - kEDispRef), max_diag_err, max_wire,
                eval.last_result().iters, wall_product_s, wall_fd_s);

    if (g_fail) {
        std::fprintf(stderr, "FAILED: %d gate(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: gpw-ts-stress\n");
    return 0;
}

} // namespace atv_reg_gpw_gpw_ts_stress

ATV_REGRESSION("gpw/tkatchenko-scheffler", "gpw-ts-stress",
               atv_reg_gpw_gpw_ts_stress::run);
