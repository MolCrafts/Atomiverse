#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/planewave/pw.cuh"
#endif
#include "operators.h"
#include "pins.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef ATV_HAS_MD
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#endif
#ifdef ATV_HAS_MINIMIZER
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#endif

using namespace ATV;
using cpu::pw::PW;

namespace {
void controls(auto& method) {
    method.tol = 1e-9;
    method.max_iter = 200;
    method.mix_beta = .2;
    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    method.degauss = .02; // Ry; match the independently executed QE input.
    method.extra_bands = 2;
}
void energy(const auto& method, const cpu::Frame& frame) {
    if (!method.last_result().converged)
        throw std::runtime_error("SCF did not converge");
    nc_example::near(method.last_result().energy_ha, nc_example::energy_ha,
                     nc_example::energy_tol_ha, "QE Mermin F [Ha]");
    nc_example::near(frame.meta.get(kEnergy),
                     method.last_result().energy
                         * cpu::pw::rounded_units::rydberg_to_ev,
                     1e-11, "Frame energy publication [eV]");
}
void force(const auto& method, const cpu::Frame& frame) {
    energy(method, frame);
    const auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
               fz = frame.span(kAtom_fz);
    for (int i = 0; i < 2; ++i)
        for (int d = 0; d < 3; ++d) {
            const double component = d == 0 ? fx[i] : d == 1 ? fy[i] : fz[i];
            nc_example::near(component / units::kHartreePerBohrInEvPerAngstrom,
                             nc_example::forces_ha_bohr[i][d],
                             nc_example::force_tol_ha_bohr,
                             "QE Cartesian force [Ha/Bohr]");
        }
    std::printf("PASS E=%.12f Ha, %d iterations, all6 nonzero external force "
                "components\n",
                method.last_result().energy_ha,
                method.last_result().iterations);
}
auto check_derivatives(auto& method, cpu::Frame& frame) {
    method.calc_forces(frame);
    force(method, frame);
    const auto stress = method.stress(frame);
    energy(method, frame);
    const auto& virial = frame.meta.get(kStress);
    for (std::size_t i = 0; i < stress.size(); ++i) {
        nc_example::near(stress[i],
                         nc_example::stress_ha_bohr3[i]
                             * units::kHartreePerBohr3InEvPerAngstrom3,
                         nc_example::stress_tol_ev_angstrom3,
                         "QE stress [eV/Å³]");
        nc_example::near(virial[i], stress[i] * frame.box.volume(), 1e-11,
                         "Frame virial [eV]");
        std::printf("stress[%zu]=%.12g eV/Å³, virial=%.12g eV\n", i, stress[i],
                    virial[i]);
    }
    return stress;
}
// Internal consistency supplement at a moved geometry; absolute science
// qualification remains the independent QE pin at the reference geometry.
void same_as_fresh(const PW& method, const cpu::Frame& frame) {
    auto copy = frame;
    PW fresh(method.potentials, method.ecut_ry, method.k_mesh, method.xc);
    controls(fresh);
    fresh.calc_forces(copy);
    if (!method.last_result().converged || !fresh.last_result().converged)
        throw std::runtime_error("workflow/fresh SCF convergence");
    nc_example::near(method.last_result().energy_ha,
                     fresh.last_result().energy_ha, nc_example::energy_tol_ha,
                     "workflow/fresh energy supplement [Ha]");
    const auto fx = frame.span(kAtom_fx), fy = frame.span(kAtom_fy),
               fz = frame.span(kAtom_fz);
    const auto qx = copy.span(kAtom_fx), qy = copy.span(kAtom_fy),
               qz = copy.span(kAtom_fz);
    for (int i = 0; i < 2; ++i)
        for (int d = 0; d < 3; ++d) {
            const double got = d == 0 ? fx[i] : d == 1 ? fy[i] : fz[i];
            const double want = d == 0 ? qx[i] : d == 1 ? qy[i] : qz[i];
            nc_example::near(got / units::kHartreePerBohrInEvPerAngstrom,
                             want / units::kHartreePerBohrInEvPerAngstrom,
                             nc_example::force_tol_ha_bohr,
                             "workflow/fresh force supplement [Ha/Bohr]");
        }
}
void mark_forces(cpu::Frame& frame) {
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_fx)[i] = 11 + i;
        frame.span(kAtom_fy)[i] = 21 + i;
        frame.span(kAtom_fz)[i] = 31 + i;
    }
}
void preserved_forces(const cpu::Frame& frame) {
    for (int i = 0; i < 2; ++i) {
        nc_example::near(frame.span(kAtom_fx)[i], 11 + i, 0, "unrequested Fx");
        nc_example::near(frame.span(kAtom_fy)[i], 21 + i, 0, "unrequested Fy");
        nc_example::near(frame.span(kAtom_fz)[i], 31 + i, 0, "unrequested Fz");
    }
}
void check_rejection(auto& method, cpu::Frame& frame) {
    const auto& accepted = method.last_result();
    const double accepted_energy = accepted.energy_ha;
    const int iterations = accepted.iterations;
    constexpr MetaF64x6 marker{1, 2, 3, 4, 5, 6};
    frame.meta.get(kStress) = marker;
    mark_forces(frame);
    frame.meta.get(kEnergy) = 123;
    bool rejected = false;
    try {
        method.calc_energy(frame);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("invalid input was silently accepted");
    preserved_forces(frame);
    nc_example::near(frame.meta.get(kEnergy), 123, 0,
                     "rejection output preservation");
    nc_example::near(method.last_result().energy_ha, accepted_energy, 0,
                     "rejection accepted-state preservation");
    if (frame.meta.get(kStress) != marker)
        throw std::runtime_error("rejection changed the Frame virial");
    if (!method.last_result().converged
        || method.last_result().iterations != iterations)
        throw std::runtime_error("rejection changed SCF status");
}

void check_rejection_and_retry(auto& method, cpu::Frame& frame) {
    frame.span(kAtom_atomic_number)[1] = 8; // provider describes Si only.
    check_rejection(method, frame);
    frame.span(kAtom_atomic_number)[1] = 14;
    check_derivatives(method, frame);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "si2";
        const auto start = std::chrono::steady_clock::now();
        auto provider = std::make_shared<const nc_example::PublishedSi>();
        nc_example::check_operators(*provider);
        if (mode == "operators")
            return 0;
        if (mode != "si2" && mode != "lifecycle" && mode != "md"
            && mode != "minimize" && mode != "cuda")
            throw std::invalid_argument(
                "usage: nc-extension "
                "[operators|si2|lifecycle|md|minimize|cuda]");
        cpu::Frame reference(2);
        reference.box = cpu::Box::cubic(6);
        const double xyz[2][3] = {{2, 2, 2}, {3.8, 3.2, 3}};
        for (int i = 0; i < 2; ++i) {
            reference.span(kAtom_atomic_number)[i] = 14;
            reference.span(kAtom_mass)[i] = 28.0855;
            reference.span(kAtom_x)[i] = xyz[i][0];
            reference.span(kAtom_y)[i] = xyz[i][1];
            reference.span(kAtom_z)[i] = xyz[i][2];
        }
        const std::weak_ptr<const nc_example::PublishedSi> identity = provider;
        PW method({provider}, 12, 1, cpu::xc::XCType::PBE);
        controls(method);
        if (method.potentials.front() != provider)
            throw std::runtime_error(
                "PW replaced the external physics instance");
        auto frame = reference;
        if (mode == "cuda") {
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
            cuda::pw::PW device({provider}, 12, 1, cpu::xc::XCType::PBE);
            provider.reset();
            controls(device);
            // Density convergence must resolve relative errors in derivatives.
            method.tol = device.tol = 1e-12;
            auto gpu = reference;
            const auto cpu_stress = check_derivatives(method, frame);
            const auto gpu_stress = check_derivatives(device, gpu);
            auto compare = [](double actual, double expected,
                              const char* name) {
                std::printf("%s CPU=%.17g CUDA=%.17g\n", name, expected,
                            actual);
                nc_example::near(actual, expected, 1e-9 * std::abs(expected),
                                 name);
            };
            compare(device.last_result().energy_ha,
                    method.last_result().energy_ha, "Mermin F [Ha]");
            compare(gpu.meta.get(kEnergy), frame.meta.get(kEnergy),
                    "energy [eV]");
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                for (int i = 0; i < 2; ++i)
                    compare(gpu.span(key)[i], frame.span(key)[i],
                            "force [eV/Å]");
            for (int i = 0; i < 6; ++i) {
                compare(gpu_stress[i], cpu_stress[i], "stress [eV/Å³]");
                compare(gpu.meta.get(kStress)[i], frame.meta.get(kStress)[i],
                        "virial [eV]");
            }
            check_rejection_and_retry(device, gpu);

            cuda::pw::PW pz({identity.lock()}, 12, 1, cpu::xc::XCType::PZ81);
            controls(pz);
            pz.calc_energy(gpu);
            const double accepted_energy = pz.last_result().energy_ha;
            pz.smearing = electronic::Smearing::none;
            check_rejection(pz, gpu);
            pz.smearing = electronic::Smearing::fermi_dirac;
            pz.calc_energy(gpu);
            if (!pz.last_result().converged)
                throw std::runtime_error("PZ81 retry did not converge");
            nc_example::near(pz.last_result().energy_ha, accepted_energy,
                             pz.tol, "PZ81 retry energy [Ha]");
#else
            throw std::invalid_argument("cuda requires a CUDA installation");
#endif
        } else if (mode == "si2") {
            mark_forces(frame);
            method.calc_energy(frame);
            energy(method, frame);
            preserved_forces(frame);
            frame.meta.get(kEnergy) = 123;
            method.calc_energy(static_cast<const cpu::Frame&>(frame));
            nc_example::near(frame.meta.get(kEnergy), 123, 0,
                             "const-Frame energy preservation");
            preserved_forces(frame);
            nc_example::near(method.last_result().energy_ha,
                             nc_example::energy_ha, nc_example::energy_tol_ha,
                             "QE const-Frame energy [Ha]");
            check_derivatives(method, frame);
            // The same method (and provider pointer), nested in the existing
            // one-pass workflow. Repeated evaluation must not double forces.
            {
                cpu::Evaluate evaluator;
                evaluator.set_units("metal");
                evaluator.on(evaluate::Phase::evaluate).add_ref(method);
                evaluator.build();
                evaluator.run(frame);
                force(method, frame);
                evaluator.run(frame);
                force(method, frame);
            }
        } else if (mode == "md") {
#ifdef ATV_HAS_MD
            method.calc_forces(frame);
            force(method, frame);         // Absolute QE pin before any motion.
            constexpr double dt = .00002; // ps; two real Verlet steps.
            for (int i = 0; i < 2; ++i) {
                frame.span(kAtom_vx)[i] = 0;
                frame.span(kAtom_vy)[i] = 0;
                frame.span(kAtom_vz)[i] = 0;
            }
            std::array<std::array<double, 3>, 2> initial_force{};
            for (int i = 0; i < 2; ++i)
                initial_force[i] = {frame.span(kAtom_fx)[i],
                                    frame.span(kAtom_fy)[i],
                                    frame.span(kAtom_fz)[i]};
            // Poison the existing force columns: the host must evaluate its
            // initial force, rather than drifting with an old caller result.
            mark_forces(frame);
            {
                cpu::md::MD dynamics;
                dynamics.set_units("metal");
                dynamics.set_integrator(cpu::md::VelocityVerlet{dt});
                dynamics.on(md::Phase::force).add_ref(method);
                dynamics.build();
                if (dynamics.run(frame, 1) != 1)
                    throw std::runtime_error("MD first-step budget");
                const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
                           z = frame.span(kAtom_z);
                for (int i = 0; i < 2; ++i)
                    for (int d = 0; d < 3; ++d) {
                        const double got = d == 0 ? x[i] : d == 1 ? y[i] : z[i];
                        const double want =
                            xyz[i][d]
                            + .5 * dt * dt
                                  * units::from_style("metal")
                                        .velocity_impulse.scale()
                                  * initial_force[i][d]
                                  / frame.span(kAtom_mass)[i];
                        nc_example::near(got, want, 2e-12,
                                         "MD initial-force Verlet drift [Ang]");
                    }
                if (dynamics.run(frame, 1) != 1)
                    throw std::runtime_error("MD continuation budget");
                // Mutate the continuing host's physical inputs, then take a
                // real step. The existing runtime must refresh the method.
                frame.span(kAtom_y)[1] += .001;
                frame.box = cpu::Box::cubic(6.05);
                if (dynamics.run(frame, 1) != 1)
                    throw std::runtime_error("MD changed-input budget");
            }
            same_as_fresh(method, frame);
            std::printf("PASS MD initial-force, continuation and changed-input "
                        "force state\n");
#else
            throw std::invalid_argument("md mode requires the MD module");
#endif
        } else if (mode == "minimize") {
#ifdef ATV_HAS_MINIMIZER
            frame = reference;
            method.calc_forces(frame);
            force(method, frame);
            const double before = frame.meta.get(kEnergy);
            {
                // Deliberately overlong first trial compresses the Si bond.
                // Armijo must backtrack; the accepted state is checked fresh.
                cpu::minimizer::LBFGS search{5, 1.0, 4};
                search.line_search(cpu::minimizer::LineSearchMode::Armijo, 1e-4,
                                   .9, .35);
                cpu::minimizer::Minimize optimizer;
                optimizer.set_units("metal");
                optimizer.set_optimizer_ref(search);
                optimizer.on(minimizer::Phase::force).add_ref(method);
                optimizer.build(); // Existing ForceConverged criterion.
                if (optimizer.run(frame, 1) != 1)
                    throw std::runtime_error("Minimize one-step budget");
                double displacement = 0;
                for (int i = 0; i < 2; ++i)
                    for (int d = 0; d < 3; ++d) {
                        const double x = d == 0   ? frame.span(kAtom_x)[i]
                                         : d == 1 ? frame.span(kAtom_y)[i]
                                                  : frame.span(kAtom_z)[i];
                        displacement =
                            std::max(displacement, std::abs(x - xyz[i][d]));
                    }
                if (!(displacement > 1e-8 && displacement < .35 * (1 - 1e-8))
                    || !(frame.meta.get(kEnergy) < before))
                    throw std::runtime_error("Minimize must move downhill "
                                             "after rejecting first trial");
            }
            same_as_fresh(method, frame);
            std::printf("PASS Minimize rejected-trial/accepted-state force "
                        "supplement\n");
#else
            throw std::invalid_argument("minimize mode requires MINIMIZER");
#endif
        } else {
            method.calc_energy(frame);
            energy(method, frame);
            const auto accepted = method.last_result();
            PW peer({provider}, 12, 1, cpu::xc::XCType::PBE);
            provider.reset();
            controls(peer);
            if (peer.potentials.front() != method.potentials.front())
                throw std::runtime_error(
                    "independent methods did not share provider");
            auto changed = reference;
            changed.span(kAtom_x)[1] += .01;
            changed.box = cpu::Box::cubic(6.2);
            peer.calc_energy(changed);
            if (!peer.last_result().converged
                || !std::isfinite(peer.last_result().energy_ha))
                throw std::runtime_error("changed geometry/cell SCF");
            nc_example::near(method.last_result().energy_ha, accepted.energy_ha,
                             0, "independent accepted electronic state");
            check_rejection_and_retry(method, frame);
            // Refresh the same peer object back to the original cell/geometry.
            peer.calc_energy(reference);
            energy(peer, reference);
            method.calc_forces(frame);
            force(method, frame);
        }
        if (method.potentials.front() != identity.lock())
            throw std::runtime_error(
                "workflow replaced physical provider identity");
        const double wall = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count();
        std::printf("PASS nc-extension %s whole=%.6f seconds (bound60)\n",
                    mode.c_str(), wall);
        if (wall > 60)
            throw std::runtime_error("whole acceptance section exceeds60s");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
