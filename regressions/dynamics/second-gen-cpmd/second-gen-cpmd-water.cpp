/// @file regressions/dynamics/second-gen-cpmd-water/reg_second-gen-cpmd-water.cpp
/// @brief END-TO-END: second-generation Car–Parrinello MD (ASPC + partial
///        SCF corrector) NVE on H₂O with GPW — energy-drift envelope pin.
///
/// See REFERENCE.md. Public API only. Requires ATV_BUILD_GPW + MD.
/// Exit non-zero on failure.

#include <cmath>
#include <cstdio>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/electronic/second_gen_cp.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_evaluator.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "harness/registry.h"

namespace atv_reg_dynamics_second_gen_cpmd_water {

using namespace ATV;

int run() {
    // Isolated water, CP2K getting-started geometry (Å) — BOMD/XL/CP twin
    // family, now with Kühne second-generation CP (ASPC + partial SCF).
    cpu::Frame frame(3);
    const int z[3] = {8, 1, 1};
    const double x0[3] = {5.0000, 5.7586, 4.2414};
    const double y0[3] = {5.0000, 5.0000, 5.0000};
    const double z0[3] = {5.0000, 5.5043, 5.5043};
    const double mass[3] = {15.999, 1.008, 1.008};
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_atomic_number)[i] = z[i];
        frame.span(kAtom_mass)[i] = mass[i];
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = x0[i];
        frame.span(kAtom_y)[i] = y0[i];
        frame.span(kAtom_z)[i] = z0[i];
        frame.span(kAtom_vx)[i] = 0.0;
        frame.span(kAtom_vy)[i] = 0.0;
        frame.span(kAtom_vz)[i] = 0.0;
    }
    // COM-preserving H stretch mode [Å/fs] — small KE, no COM translation.
    frame.span(kAtom_vx)[1] = 0.0015;
    frame.span(kAtom_vx)[2] = -0.0015;
    frame.box = cpu::Box::cubic(10.0);

    const cpu::gpw::Kind O{
        molrs::Element::O,
        cpu::gpw::GaussianBasis(molrs::Element::O, "DZVP-MOLOPT-GTH"),
        cpu::gpw::GthPotential(molrs::Element::O, "GTH-PBE-q6")};
    const cpu::gpw::Kind H{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-GTH"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};

    constexpr double dt = 0.5; // fs — BOMD-class step (vs classical CP ~0.1)
    constexpr int corrector_budget = 5;
    cpu::gpw::GpwDft gpw_base_dft{{O, H}, 200.0, cpu::xc::XCType::PBE};
    gpw_base_dft.max_iter = 60;
    gpw_base_dft.tol = 1e-5;
    gpw_base_dft.mix = 0.3;
    gpw_base_dft.nonperiodic = true;
    cpu::gpw::GPWEvaluator gpw_base(std::move(gpw_base_dft),
                                    /*compute_forces=*/true);
    // Kolafa ASPC order K=1 (K+2=3 seed densities) + the corrector budget —
    // both constructor arguments on the SGCP wrapper, not public flags.
    cpu::electronic::SecondGenCp eval{std::move(gpw_base), /*aspc_k=*/1,
                                      corrector_budget};

    // Seed ASPC history (K+2 densities) then production with corrector
    // budget. Short traj for ≤60 s gate (K=1 → 2 seed steps).
    constexpr int n_seed = 3; // warm ASPC history (order K=1 needs K+2)
    constexpr int n_prod = 2;
    constexpr int n_chunks = 1;
    // Soft relative drift (partial SCF heat) vs BO 0.05 / CP 0.10.
    constexpr double drift_tol = 0.10;
    constexpr double oh_max = 1.8; // Å

    cpu::md::MD sim;
    sim.set_integrator(cpu::md::VelocityVerlet{dt});
    sim.set_evaluator_ref(eval);
    sim.enable_profiling(ATV::ProfileLevel::off);
    sim.build();

    // Seed: full-SCF steps fill ASPC history (predict returns false until
    // K+2 densities are recorded).
    if (sim.run(frame, n_seed) != n_seed) {
        std::printf("FAIL: seed steps incomplete\n");
        return 1;
    }
    {
        const double pe_w = frame.meta.get(kEnergy);
        const double ke_w = frame.meta.get(kKinetic);
        if (!std::isfinite(pe_w) || !std::isfinite(ke_w) || !(ke_w >= 0.0)) {
            std::printf("FAIL: non-finite energy after seed PE=%g KE=%g\n",
                        pe_w, ke_w);
            return 1;
        }
        if (!(ke_w > 1e-12)) {
            std::printf("FAIL: expected non-trivial KE after seed, got %g eV\n",
                        ke_w);
            return 1;
        }
        if (!(pe_w < -100.0)) {
            std::printf("FAIL: PE not bound after seed PE=%g eV\n", pe_w);
            return 1;
        }
    }

    // Baseline E after history is warm (first production step uses ASPC).
    if (sim.run(frame, 1) != 1) {
        std::printf("FAIL: first SGCP production step did not run\n");
        return 1;
    }
    const int iters_first = eval.last_result().iters;
    if (!(iters_first <= corrector_budget)) {
        std::printf(
            "FAIL: first SGCP step iters=%d exceeds corrector budget %d "
            "(not partial SCF)\n",
            iters_first, corrector_budget);
        return 1;
    }
    const double pe0 = frame.meta.get(kEnergy);
    const double ke0 = frame.meta.get(kKinetic);
    if (!std::isfinite(pe0) || !std::isfinite(ke0) || !(ke0 >= 0.0)) {
        std::printf("FAIL: non-finite energy after first SGCP PE=%g KE=%g\n",
                    pe0, ke0);
        return 1;
    }
    const double e0 = pe0 + ke0;
    const double e_scale = std::max(1.0, std::fabs(e0));

    double worst_drift = 0.0;
    int last_iters = iters_first;
    int max_prod_iters = iters_first;
    const int steps_per = n_prod / n_chunks;
    for (int c = 0; c < n_chunks; ++c) {
        if (sim.run(frame, steps_per) != steps_per) {
            std::printf("FAIL: production chunk %d incomplete\n", c);
            return 1;
        }
        const double pe = frame.meta.get(kEnergy);
        const double ke = frame.meta.get(kKinetic);
        if (!std::isfinite(pe) || !std::isfinite(ke) || !(ke >= 0.0)) {
            std::printf("FAIL: non-finite energy at chunk %d PE=%g KE=%g\n", c,
                        pe, ke);
            return 1;
        }
        last_iters = eval.last_result().iters;
        if (last_iters > max_prod_iters)
            max_prod_iters = last_iters;
        if (last_iters > corrector_budget) {
            std::printf(
                "FAIL: production iters=%d > corrector budget %d — SGCP must "
                "not run full BOMD SCF\n",
                last_iters, corrector_budget);
            return 1;
        }
        const double e_cons = pe + ke;
        const double drift = std::fabs(e_cons - e0) / e_scale;
        if (drift > worst_drift)
            worst_drift = drift;

        for (int i = 0; i < 3; ++i) {
            if (!std::isfinite(static_cast<double>(frame.span(kAtom_x)[i]))
                || !std::isfinite(static_cast<double>(frame.span(kAtom_y)[i]))
                || !std::isfinite(
                    static_cast<double>(frame.span(kAtom_z)[i]))) {
                std::printf("FAIL: non-finite coordinate at chunk %d atom %d\n",
                            c, i);
                return 1;
            }
        }
    }

    auto oh = [&](int h) {
        const double dx = static_cast<double>(frame.span(kAtom_x)[h]
                                              - frame.span(kAtom_x)[0]);
        const double dy = static_cast<double>(frame.span(kAtom_y)[h]
                                              - frame.span(kAtom_y)[0]);
        const double dz = static_cast<double>(frame.span(kAtom_z)[h]
                                              - frame.span(kAtom_z)[0]);
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    const double oh1 = oh(1);
    const double oh2 = oh(2);
    if (!(oh1 < oh_max) || !(oh2 < oh_max)) {
        std::printf("FAIL: O–H bond exploded oh1=%.3f oh2=%.3f Å (max %g)\n",
                    oh1, oh2, oh_max);
        return 1;
    }

    const double pe_f = frame.meta.get(kEnergy);
    const double ke_f = frame.meta.get(kKinetic);
    std::printf(
        "SGCP H2O NVE (ASPC K=1, corrector=%d): seed=%d prod=%d  E0=%.6g eV  "
        "Ef=%.6g eV  worst |dE|/scale=%.3e  tol=%.2f  oh=%.3f/%.3f Å\n",
        corrector_budget, n_seed, n_prod, e0, pe_f + ke_f, worst_drift,
        drift_tol, oh1, oh2);
    std::printf(
        "  PE0=%.6g  KE0=%.6g  PEf=%.6g  KEf=%.6g eV  max prod SCF iters=%d "
        "(budget %d)\n",
        pe0, ke0, pe_f, ke_f, max_prod_iters, corrector_budget);

    if (!(worst_drift <= drift_tol)) {
        std::printf("FAIL: SGCP energy drift %.3e exceeds tol %.2f\n",
                    worst_drift, drift_tol);
        return 1;
    }

    std::printf("PASS: second-gen-cpmd-water (SGCP NVE ASPC+partial SCF)\n");
    return 0;
}

} // namespace atv_reg_dynamics_second_gen_cpmd_water

ATV_REGRESSION("dynamics/second-gen-cpmd", "second-gen-cpmd-water",
               atv_reg_dynamics_second_gen_cpmd_water::run);
