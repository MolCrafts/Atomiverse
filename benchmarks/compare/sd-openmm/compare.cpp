// Matched fixed-budget updates of the two fixed-atom regression systems.
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include <openmm/Vec3.h>
#else
#include <OpenMM.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace ATV;

int main() {
    constexpr int count = 7143 * 7, steps = 100;
    constexpr double alpha = 0.5, cap = 0.005;
    const OpenMM::Vec3 cell[] = {
        {1, 2, 3},        {4.0625, 3.46875, 1.546875}, {5, 4, 1}, {1, 2, 3},
        {2.5, 2.5, 2.25}, {3.5, 3.25, 1.75},           {5, 4, 1}};
    const std::vector<double> springs{0.125, 0.375, 0.25};
    cpu::Frame input(count);
    input.box = cpu::Box::cubic(128);
    input.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
#ifndef __CUDACC__
    OpenMM::System system;
    auto* bonds = new OpenMM::HarmonicBondForce;
    system.addForce(bonds);
    std::vector<OpenMM::Vec3> mobile(count);
#endif
    std::vector<OpenMM::Vec3> xyz(count);
    constexpr ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
    constexpr ColKey<AccReal> force[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    for (int i = 0; i < count; ++i) {
        const int j = i % 7, copy = i / 7;
        const bool fixed = j == 0 || j == 2 || j == 3 || j == 6;
#ifndef __CUDACC__
        system.addParticle(12);
#endif
        input.span(kAtom_tag)[i] = i + 1;
        input.span(kAtom_type)[i] = 0;
        input.span(kAtom_mass)[i] = 12;
        input.span(minimizer::kAtomFixed)[i] = fixed;
        xyz[i] = cell[j]
                 + OpenMM::Vec3(6 * (copy % 20), 6 * ((copy / 20) % 20),
                                6 * (copy / 400) + (j >= 3));
        for (int d = 0; d < 3; ++d) {
#ifndef __CUDACC__
            mobile[i][d] = !fixed;
#endif
            input.span(pos[d])[i] = xyz[i][d];
        }
    }
    input.clear_tag_index();
    input.rebuild_tag_index(0, count);
    for (int i = 0; i < count; ++i) {
        const int j = i % 7;
        if (j == 2 || j == 6)
            continue;
        const int type = j < 2 ? j : 2;
        input.add_bond(i + 1, i + 2, type);
#ifndef __CUDACC__
        bonds->addBond(i, i + 1, 0, 2 * springs[type]);
#endif
    }
    input.build_special_list();
    cpu::minimizer::Minimize opt;
    opt.set_optimizer(cpu::minimizer::SteepestDescent(alpha, cap));
    opt.set_evaluator(cpu::BondHarmonic(springs, {0, 0, 0}));
    opt.add_criterion(cpu::ForceConverged{0, 0, 0, 0, 0});
    opt.build();

#ifdef __CUDACC__
    ATV::cuda::minimizer::Minimize gpu;
    gpu.set_optimizer(ATV::cuda::minimizer::SteepestDescent(alpha, cap));
    gpu.set_evaluator(ATV::cuda::BondHarmonic(springs, {0, 0, 0}));
    gpu.add_criterion(ATV::cuda::ForceConverged{0, 0, 0, 0, 0});
    gpu.build();
#else
    OpenMM::Platform::loadPluginsFromDirectory(
        OpenMM::Platform::getDefaultPluginsDirectory());
    OpenMM::CustomIntegrator sd(1);
    sd.addGlobalVariable("alpha", alpha);
    sd.addGlobalVariable("cap", cap);
    sd.addPerDofVariable("mobile", 0);
    sd.addComputePerDof(
        "x", "x+d*(cap/max(cap,sqrt(dot(d,d)))); d=mobile*alpha*f/m");
    OpenMM::Context context(system, sd,
                            OpenMM::Platform::getPlatformByName("CPU"),
                            {{"Threads", "1"}});
    sd.setPerDofVariableByName("mobile", mobile);
#endif
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;
    for (int trial = 0; trial < 5; ++trial) {
        cpu::Frame frame = input;
        const auto start = Clock::now();
        const auto iterations = opt.run(frame, steps);
        const Seconds cpu_time = Clock::now() - start;
#ifdef __CUDACC__
        cpu::Frame device_result = input;
        const auto begin = Clock::now();
        const auto gpu_steps = gpu.run(device_result, steps);
        const Seconds gpu_time = Clock::now() - begin;
        if (iterations != steps || gpu_steps != steps || opt.converged()
            || gpu.converged())
            throw std::runtime_error("iteration budget mismatch");
        const auto& actual = device_result;
        const auto energy = frame.meta.get(kEnergy);
        const auto position = [&](int i, int d) {
            return frame.span(pos[d])[i];
        };
        const auto component = [&](int i, int d) {
            return frame.span(force[d])[i];
        };
#else
        context.setPositions(xyz);
        context.setStepCount(0);
        const auto begin = Clock::now();
        sd.step(steps);
        const auto result =
            context.getState(OpenMM::State::Energy | OpenMM::State::Positions
                             | OpenMM::State::Forces);
        const Seconds oracle_time = Clock::now() - begin;
        if (iterations != steps || result.getStepCount() != steps
            || opt.converged())
            throw std::runtime_error("iteration budget mismatch");
        const auto& actual = frame;
        const auto energy = result.getPotentialEnergy();
        const auto position = [&](int i, int d) {
            return result.getPositions()[i][d];
        };
        const auto component = [&](int i, int d) {
            return result.getForces()[i][d];
        };
#endif
        const auto close = [](double a, double b) {
            return std::isfinite(a) && std::isfinite(b)
                   && std::abs(a - b) <= 1e-9 * std::abs(b);
        };
        if (!close(actual.meta.get(kEnergy), energy))
            throw std::runtime_error("energy mismatch");
        for (int i = 0; i < count; ++i)
            for (int d = 0; d < 3; ++d) {
                const double tol =
                    input.span(minimizer::kAtomFixed)[i] ? 0 : 1e-9;
                if (!(std::abs(actual.span(pos[d])[i] - position(i, d)) <= tol)
                    || !close(actual.span(force[d])[i], component(i, d)))
                    throw std::runtime_error("coordinate or force mismatch");
            }
#ifdef __CUDACC__
        for (int d = 0; d < 6; ++d)
            if (!close(actual.meta.get(kStress)[d], frame.meta.get(kStress)[d]))
                throw std::runtime_error("virial mismatch");
        std::printf(
            R"({"atoms":%d,"threads":1,"early_stop":false,"cpu_steps":%lld,"cuda_steps":%lld,"t_s":%.9g,"t_cuda_s":%.9g})"
            "\n",
            count, (long long)iterations, (long long)gpu_steps,
            cpu_time.count(), gpu_time.count());
#else
        std::printf(
            R"({"openmm":"%s","atoms":%d,"threads":1,"early_stop":false,"cpu_steps":%lld,"oracle_steps":%lld,"t_s":%.9g,"t_oracle_s":%.9g})"
            "\n",
            OpenMM::Platform::getOpenMMVersion().c_str(), count,
            (long long)iterations, (long long)result.getStepCount(),
            cpu_time.count(), oracle_time.count());
#endif
        std::fflush(stdout);
    }
}
