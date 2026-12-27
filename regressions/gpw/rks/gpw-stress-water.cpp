/// @file regressions/gpw/gpw-stress-water/reg_gpw-stress-water.cpp
/// @brief END-TO-END: GPW orthorhombic cell stress vs offline CP2K STRESS_TENSOR.
///
/// See REFERENCE.md. Public API only. Requires ATV_BUILD_GPW (+ HF + PW).
/// Frame stress eV/Å³; pin and prints in Ha/Bohr³.

#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "harness/registry.h"

namespace atv_reg_gpw_gpw_stress_water {

using namespace ATV;

namespace {

// Offline CP2K 2026.1 NUMERICAL STRESS_TENSOR (bar → Ha/Bohr³).
// Same-method twin as ATV strain-FD. Conversion uses CP2K's table factor
// 1 Ha/Bohr³ = 2.94210107994716×10⁸ bar. See REFERENCE.md.
// (ANALYTICAL stress on nonperiodic MT differs grossly — not the pin.)
constexpr double kSigma_cp2k_ha[6] = {
    2.195224914616e-05,  // xx
    1.321554147453e-08,  // yy
    1.270036962196e-05,  // zz
    -9.948611466750e-15, // xy (~0)
    2.487152866693e-15,  // xz (~0)
    -4.974305733392e-14, // yz (~0)
};
constexpr double kE_cp2k_ha = -17.212337150586624;

// Diagonal tol: ATV strain-FD vs CP2K numerical; residual ~ grid/SCF/h.
// Product twin residual expected ≪ 1e-6; gate 5e-6 Ha/Bohr³.
constexpr double kStressTol = 5.0e-6; // Ha/Bohr³
// Soft off-diag: ATV v1 zeros; CP2K off-diag already ~1e-14 Ha/Bohr³.
constexpr double kOffDiagTol = 1.0e-8; // Ha/Bohr³
constexpr double kEnergyTol = 1.0e-3;  // Ha

} // namespace

int run() {
    cpu::Frame frame(3);
    const int z[3] = {8, 1, 1};
    const double x[3] = {5.0000, 5.7586, 4.2414};
    const double y[3] = {5.0000, 5.0000, 5.0000};
    const double zc[3] = {5.0000, 5.5043, 5.5043};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = z[i];
        frame.span(kAtom_x)[i] = x[i];
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = zc[i];
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] =
            frame.span(kAtom_fz)[i] = 0;
    }
    frame.box = cpu::Box::cubic(10.0);

    const cpu::gpw::Kind O{
        molrs::Element::O,
        cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
        cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
    const cpu::gpw::Kind H{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-GTH"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};

    cpu::gpw::GpwDft dft{{O, H}, 400.0, cpu::xc::XCType::PBE};
    dft.max_iter = 200;
    dft.tol = 1e-7;
    dft.mix = 0.3;
    dft.nonperiodic = true;
    cpu::gpw::GPWEvaluator eval(std::move(dft), /*compute_forces=*/false);
    eval.compute_stress = true;
    eval.method().stress_strain_h = 2e-3;

    cpu::Evaluate driver;
    driver.set_units("electronic");
    driver.on(evaluate::Phase::evaluate).add_ref(eval);
    driver.enable_profiling(ATV::ProfileLevel::off);
    driver.build();
    driver.run(frame);

    if (!eval.last_result().converged) {
        std::printf("FAIL: GPW SCF did not converge (iters=%d)\n",
                    eval.last_result().iters);
        return 1;
    }
    const double e_ha = eval.last_energy_hartree();
    if (!std::isfinite(e_ha)) {
        std::printf("FAIL: non-finite energy\n");
        return 1;
    }
    const double de = std::abs(e_ha - kE_cp2k_ha);
    if (de > kEnergyTol) {
        std::printf("FAIL: |E-E_cp2k|=%.6e Ha  got=%.12f  want=%.12f  tol=%g\n",
                    de, e_ha, kE_cp2k_ha, kEnergyTol);
        return 1;
    }

    const auto& s = eval.last_stress_ha_bohr3();
    double max_diag_err = 0.0;
    const char* names[6] = {"xx", "yy", "zz", "xy", "xz", "yz"};
    for (int k = 0; k < 6; ++k) {
        const double got = s[static_cast<std::size_t>(k)];
        const double want = kSigma_cp2k_ha[k];
        const double err = std::abs(got - want);
        std::printf("  σ_%s  atv=% .8e  cp2k=% .8e  |d|=%.3e Ha/Bohr3\n",
                    names[k], got, want, err);
        if (k < 3)
            max_diag_err = std::max(max_diag_err, err);
        else if (std::abs(got) > kOffDiagTol) {
            std::printf("FAIL: off-diag σ_%s ATV=%.3e (v1 expects 0)\n",
                        names[k], got);
            return 1;
        } else if (std::abs(want) > kOffDiagTol) {
            std::printf(
                "FAIL: off-diag CP2K σ_%s=%.3e exceeds soft zero bound\n",
                names[k], want);
            return 1;
        }
    }

    // Frame kStress is eV/Å³ — check conversion finite and consistent.
    // kStress is the extensive Voigt virial [eV]: the method's Ha/Bohr^3
    // return stays intensive, so the published value is sigma * V.
    const double kStressVolA3 = frame.box.volume();
    const auto& st = frame.meta.get(kStress);
    const double ha_bohr3_to_ev_a3 =
        units::kHartreeInEv
        / (units::kBohrInAngstrom * units::kBohrInAngstrom
           * units::kBohrInAngstrom);
    for (int k = 0; k < 3; ++k) {
        const double expect =
            s[static_cast<std::size_t>(k)] * ha_bohr3_to_ev_a3 * kStressVolA3;
        if (std::abs(st[static_cast<std::size_t>(k)] - expect)
            > 1e-9 * kStressVolA3) {
            std::printf("FAIL: kStress unit conversion mismatch component %d\n",
                        k);
            return 1;
        }
    }

    std::printf("E_atv=%.12f Ha  E_cp2k=%.12f Ha  |dE|=%.3e\n", e_ha,
                kE_cp2k_ha, de);
    std::printf("max|σ_diag_atv-σ_cp2k|=%.3e Ha/Bohr3\n", max_diag_err);

    if (max_diag_err > kStressTol) {
        std::printf("FAIL: stress diag max err %.6e > tol %g Ha/Bohr3\n",
                    max_diag_err, kStressTol);
        return 1;
    }

    std::printf(
        "PASS: gpw-stress-water  max|dσ_diag|=%.3e  |dE|=%.3e  iters=%d\n",
        max_diag_err, de, eval.last_result().iters);
    return 0;
}

} // namespace atv_reg_gpw_gpw_stress_water

ATV_REGRESSION("gpw/rks", "gpw-stress-water",
               atv_reg_gpw_gpw_stress_water::run);
