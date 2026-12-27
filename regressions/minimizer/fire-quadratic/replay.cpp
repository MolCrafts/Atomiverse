// Standalone public Minimize replay. Offsets come from pin.py (REFERENCE.md).
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#ifdef FIRE_CUDA
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/fire.h"
namespace backend = ATV::cpu;
#endif

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ATV;

namespace {
#ifdef FIRE_CUDA
struct Measurements {
    ConvergenceMetrics latest{};
    BigInt polls = 0;
};

__global__ void sample_metrics(const ConvergenceMetrics* metrics, BigInt step,
                               const int* enabled, Verdict* vote,
                               Measurements* output) {
    if (!*enabled)
        return;
    *vote = step == output->polls ? Verdict::Continue : Verdict::Stop;
    ++output->polls;
    output->latest = *metrics;
}
#endif

using Offsets = std::vector<double>;

void check(const char* field, double actual, double expected) {
    if (!std::isfinite(actual)
        || std::abs(actual - expected) > 1e-9 * std::abs(expected)) {
        std::cerr << std::setprecision(17) << field << " expected " << expected
                  << " got " << actual << '\n';
        throw std::runtime_error("quadratic checkpoint mismatch");
    }
}

double right_force(const Offsets& q, int bond) {
    return -(bond ? 16 : 4) * q[bond];
}

double energy(const Offsets& q) {
    return 4 * q[0] * q[0] + (q.size() == 2 ? 16 * q[1] * q[1] : 0);
}

void replay(double cap, const std::vector<Offsets>& path, BigInt budget,
            bool early = false, bool host_only = false, int cg_stop = 0) {
    const int steps = cg_stop ? cg_stop : early ? 2 : static_cast<int>(budget);
    const auto& final = path.at(steps);
    const int n = 2 * final.size();
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(64);
    for (int i = 0; i < n; ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_x)[i] = 16 + (i % 2 ? 3 : -3);
        frame.span(kAtom_y)[i] = 16 + 16 * (i / 2);
        frame.span(kAtom_z)[i] = 16;
        frame.span(kAtom_vx)[i] = 0.125;
        frame.span(kAtom_vy)[i] = -0.25;
        frame.span(kAtom_vz)[i] = 0.5;
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int j = 0; j < n / 2; ++j)
        frame.add_bond(2 * j, 2 * j + 1, j);

    backend::minimizer::FIRE fire;
    fire.dt0 = 0.25;
    fire.dt_max = 0.375;
    fire.n_min = 1;
    fire.f_inc = 1.5;
    fire.f_dec = 0.5;
    fire.alpha0 = 0.5;
    fire.f_alpha = 0.5;
    fire.max_step = cap;
    struct Sample : backend::Criterion {
        ConvergenceMetrics latest{};
        BigInt polls = 0;
#ifdef FIRE_CUDA
        mutable BigInt submissions = 0;
        Measurements* device = nullptr;
        bool synchronous = false;
        void build(const backend::BuildContext&) override {
            submissions = 0;
            if (!synchronous) {
                ATV_CUDA_CHECK(
                    backend::device_malloc(&device, sizeof(Measurements)));
                ATV_CUDA_CHECK(cudaMemset(device, 0, sizeof(Measurements)));
            }
        }
        DevicePolicy device_policy() const override {
            if (synchronous)
                return {};
            return [this](const ConvergenceMetrics* metrics, BigInt step,
                          const int* enabled, Verdict* vote, void* stream) {
                if (step != submissions)
                    throw std::runtime_error("nonconsecutive submission");
                ++submissions;
                sample_metrics<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
                    metrics, step, enabled, vote, device);
            };
        }
        void destroy(const backend::DestroyContext&) override {
            if (device) {
                Measurements result;
                ATV_CUDA_CHECK(cudaMemcpy(&result, device, sizeof(result),
                                          cudaMemcpyDeviceToHost));
                ATV_CUDA_CHECK(cudaFree(device));
                device = nullptr;
                latest = result.latest;
                polls = result.polls;
            }
        }
#endif
        void launch(const backend::LaunchContext&) override {}
        std::string name() const override { return "sample"; }
        Verdict verdict(const backend::LoopState& state) override {
#ifdef FIRE_CUDA
            if (!synchronous)
                throw std::runtime_error("device sampler dispatched on host");
#endif
            if (state.iteration != polls)
                throw std::runtime_error("nonconsecutive criterion index");
            ++polls;
            latest = state.metrics;
            return Verdict::Continue;
        }
    } sample;
#ifdef FIRE_CUDA
    sample.synchronous = host_only;
#else
    (void)host_only;
#endif
    backend::minimizer::Minimize opt;
    opt.add_criterion_ref(sample);
    opt.set_units("metal");
    backend::minimizer::CG cg{1. / 128};
#ifndef FIRE_CUDA
    cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
#endif
    if (cg_stop)
        opt.set_optimizer_ref(cg);
    else
        opt.set_optimizer_ref(fire);
    opt.set_evaluator(backend::BondHarmonic{{1, 4}, {4, 4}});
    const double threshold = cg_stop ? 2 * (path[steps - 1][0] + final[0]) : 0;
    if (cg_stop) {
        opt.add_criterion(backend::ForceConverged{threshold, 10, 10, 10, 10});
    } else
        opt.add_criterion(early ? backend::ForceConverged{2, 1, 1, 1, 2}
                                : backend::ForceConverged{});
    opt.build();
    const auto initial = frame;
    for (int repeat = 0; repeat < (cg_stop ? 2 : 1); ++repeat) {
        frame = initial;
        sample.polls = 0;
        const auto done = opt.run(frame, budget);
        std::cout << std::setprecision(17) << "cap=" << cap
                  << " budget=" << budget << " moves=" << done
                  << " E=" << frame.meta.get(kEnergy)
                  << " reason=" << opt.stop_reason() << std::endl;
#ifdef FIRE_CUDA
        if (early && !cg_stop && !host_only) {
            const auto count = sample.submissions;
            std::cout << "submissions=" << count << " polls=" << sample.polls
                      << std::endl;
            if (budget == 4 ? count != 4 : (count != 32 && count != 64))
                throw std::runtime_error("unexpected FIRE submission count");
        }
#endif
        if (sample.polls != steps)
            throw std::runtime_error("unexpected criterion poll count");
        if (done != steps || opt.converged() != early
            || opt.stop_reason() != (early ? "force_converged" : ""))
            throw std::runtime_error("unexpected termination or trace length");
        check("energy", frame.meta.get(kEnergy), energy(final));
        for (int i = 0; i < n; ++i) {
            int j = i / 2, sign = i % 2 ? 1 : -1;
            std::cout << "tag=" << i << " x=" << frame.span(kAtom_x)[i]
                      << " fx=" << frame.span(kAtom_fx)[i] << '\n';
            for (int d = 0; d < 3; ++d)
                check("image", frame.span(kAtom_image)(i, d),
                      initial.span(kAtom_image)(i, d));
            check("x", frame.span(kAtom_x)[i], 16 + sign * (2 + final[j]));
            check("y", frame.span(kAtom_y)[i], 16 + 16 * j);
            check("z", frame.span(kAtom_z)[i], 16);
            check("fx", frame.span(kAtom_fx)[i], sign * right_force(final, j));
            check("fy", frame.span(kAtom_fy)[i], 0);
            check("fz", frame.span(kAtom_fz)[i], 0);
            if (frame.span(kAtom_vx)[i] != 0.125
                || frame.span(kAtom_vy)[i] != -0.25
                || frame.span(kAtom_vz)[i] != 0.5)
                throw std::runtime_error("physical velocity changed");
        }
        double xx = 0;
        for (int j = 0; j < n / 2; ++j)
            xx += (4 + 2 * final[j]) * right_force(final, j);
        for (int c = 0; c < 6; ++c)
            check("virial", frame.meta.get(kStress)[c], c == 0 ? xx : 0);
        auto check_metrics = [&](int t, const auto& rec) {
            double f2 = 0, d2 = 0, fmax = 0, dmax = 0;
            for (int j = 0; j < n / 2; ++j) {
                double f = std::abs(right_force(path[t], j));
                double d = std::abs(path[t][j] - path[t - 1][j]);
                f2 += 2 * f * f;
                d2 += 2 * d * d;
                fmax = std::max(fmax, f);
                dmax = std::max(dmax, d);
            }
            check("trace energy", rec.energy, energy(path[t]));
            check("max force", rec.max_force, fmax);
            check("rms force", rec.rms_force, std::sqrt(f2 / (3 * n)));
            check("max displacement", rec.max_displacement, dmax);
            check("rms displacement", rec.rms_displacement,
                  std::sqrt(d2 / (3 * n)));
            check("energy change", rec.energy_change,
                  t == 1 ? 1e30
                         : std::abs(energy(path[t]) - energy(path[t - 1])));
        };
        if (steps) {
            if (!sample.latest.has_displacement)
                throw std::runtime_error("missing displacement");
            check_metrics(steps, sample.latest);
        }
        const auto* trace = &cg.trace();
#ifndef FIRE_CUDA
        if (!cg_stop)
            trace = &fire.trace();
#else
        if (!cg_stop)
            continue;
#endif
        if (trace->size() != static_cast<size_t>(steps))
            throw std::runtime_error("unexpected trace length");
        for (int t = 1; t <= steps; ++t) {
            const auto& rec = trace->at(t - 1);
            check("step", rec.step, t);
            check_metrics(t, rec);
        }
#ifdef FIRE_CUDA
        // The CUDA FIRE case above has no trace. Compare every CG prefix
        // directly with fixed-step CPU CG as well as the analytic solution.
        auto reference = initial;
        cpu::minimizer::CG fixed{1. / 128};
        fixed.line_search(cpu::minimizer::LineSearchMode::Fixed);
        cpu::minimizer::Minimize host;
        host.set_units("metal");
        host.set_optimizer_ref(fixed);
        host.set_evaluator(cpu::BondHarmonic{{1, 4}, {4, 4}});
        host.add_criterion(cpu::ForceConverged{threshold, 10, 10, 10, 10});
        host.build();
        if (host.run(reference, budget) != done
            || host.stop_reason() != opt.stop_reason()
            || host.converged() != opt.converged()
            || fixed.trace().size() != trace->size())
            throw std::runtime_error("CPU and CUDA CG termination differ");
        check("energy", frame.meta.get(kEnergy), reference.meta.get(kEnergy));
        for (auto key :
             {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz})
            for (int i = 0; i < n; ++i)
                check("state", frame.span(key)[i], reference.span(key)[i]);
        for (int c = 0; c < 6; ++c)
            check("virial", frame.meta.get(kStress)[c],
                  reference.meta.get(kStress)[c]);
        for (size_t t = 0; t < trace->size(); ++t) {
            const auto& gpu = trace->at(t);
            const auto& cpu_row = fixed.trace().at(t);
            check("step", gpu.step, cpu_row.step);
            check("energy", gpu.energy, cpu_row.energy);
            check("max force", gpu.max_force, cpu_row.max_force);
            check("rms force", gpu.rms_force, cpu_row.rms_force);
            check("max displacement", gpu.max_displacement,
                  cpu_row.max_displacement);
            check("rms displacement", gpu.rms_displacement,
                  cpu_row.rms_displacement);
            check("energy change", gpu.energy_change, cpu_row.energy_change);
        }
#endif
    }
}
} // namespace

int main() {
    const std::vector<Offsets> free_path = {
        {1}, {0.75}, {5. / 16}, {-133. / 256}, {-7315. / 16384}};
    const std::vector<Offsets> mixed = {
        {1, 1}, {0.75, 0.0625}, {-0.05144018039019871, -0.6629800601300662}};
    for (int t = 0; t <= 4; ++t)
        replay(0, free_path, t);
    for (int t = 0; t <= 1; ++t)
        replay(0.125, {{1}, {0.875}}, t);
    for (int t = 0; t <= 2; ++t)
        replay(0.9375, mixed, t);
    replay(0, free_path, 4, true);
    constexpr BigInt wide = BigInt{1} << 40;
    replay(0, free_path, wide, true);
    for (int stop : {31, 32, 33, 35, 63, 64, 65}) {
        std::vector<Offsets> path;
        for (int t = 0; t <= stop; ++t)
            path.push_back({std::pow(31. / 32, t)});
        for (BigInt budget : {BigInt(stop), BigInt{100}, wide})
            replay(0, path, budget, true, false, stop);
    }
#ifdef FIRE_CUDA
    replay(0, free_path, 4, true, true);
#endif
}
