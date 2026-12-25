/// @file benchmarks/perf/md/lj_cuda.cu
/// @brief md.lj-cluster: single-GPU LJ NVE steps on the OpenMM-style
///        cluster/tile engine, the Atomiverse side of
///        benchmarks/compare/lj-lammps/run_compare_cuda.py.
///
/// Reduced-unit LJ (ε = σ = m = 1, cutoff 2.5, skin 0.3, dt 0.005) on a
/// simple cubic lattice at ρ = 0.8 with small deterministic velocities;
/// --size is the lattice side (side³ atoms, default 22 → 10,648). The
/// lattice melts during the warm-up. One warm-up run and one sample are
/// --steps steps (default 100). Checks: the initial potential energy
/// against cpu::Evaluate at the same settings, and NVE energy conservation
/// over the samples.
#include <cmath>

#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "twin_tolerance.cuh"

namespace {
using namespace ATV;
using namespace atv_perf;

constexpr double kCutoff = 2.5, kSkin = 0.3, kDensity = 0.8, kDt = 0.005;

cpu::Frame make_lj(int n_side) {
    const int n = n_side * n_side * n_side;
    const double box = std::cbrt(double(n) / kDensity);
    const double spacing = box / double(n_side);
    cpu::Frame frame(n);
    int idx = 0;
    for (int ix = 0; ix < n_side; ++ix)
        for (int iy = 0; iy < n_side; ++iy)
            for (int iz = 0; iz < n_side; ++iz) {
                frame.span(kAtom_x)[idx] = (ix + 0.5) * spacing;
                frame.span(kAtom_y)[idx] = (iy + 0.5) * spacing;
                frame.span(kAtom_z)[idx] = (iz + 0.5) * spacing;
                frame.span(kAtom_mass)[idx] = 1.0;
                frame.span(kAtom_type)[idx] = 18;
                frame.span(kAtom_tag)[idx] = idx + 1;
                frame.span(kAtom_vx)[idx] = 0.01 * ((ix + iy + iz) % 3 - 1);
                frame.span(kAtom_vy)[idx] = 0.01 * ((ix + 2 * iy) % 3 - 1);
                frame.span(kAtom_vz)[idx] = 0.01 * ((2 * ix + iz) % 3 - 1);
                ++idx;
            }
    frame.box = cpu::Box::cubic(box);
    return frame;
}

ATV_PERF_CASE(s, {"md.lj-cluster",
                  Backend::cuda,
                  Scope::steady_loop,
                  "single-GPU LJ NVE steps, cluster/tile engine "
                  "(compare/lj-lammps CUDA arm)",
                  {"lj-nve"},
                  0.03,
                  2e-5}) {
    const int side = s.size(22);
    const BigInt steps = s.steps(100);
    const double box = std::cbrt(double(side) * side * side / kDensity);
    if (side < 2 || box < 2.0 * (kCutoff + kSkin))
        throw UsageError("--size " + std::to_string(side)
                         + ": the box is below twice cutoff + skin");
    auto frame = make_lj(side);

    cpu::Frame twin_frame = frame;
    {
        cpu::Evaluate eval;
        eval.set_neighbor(cpu::md::NeighborList<>{kCutoff, kSkin, 1, 0, true});
        eval.set_evaluator(cpu::PairLJCut{1.0, 1.0, kCutoff});
        eval.build();
        eval.run(twin_frame);
    }

    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
    sim.set_evaluator(cuda::PairLJCut{1.0, 1.0, kCutoff});
    sim.set_integrator(cuda::md::VelocityVerlet{kDt});
    sim.build();
    s.instrument(sim);
    sim.run(frame, 0);
    s.check_cpu_twin("initial_potential_energy", frame.meta.get(kEnergy),
                     twin_frame.meta.get(kEnergy), 0.0, twin::energy_rtol(),
                     "eps", twin::kWhy);
    s.warmup([&] { sim.run(frame, steps); });
    const double e0 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
    s.measure(static_cast<double>(steps), "step",
              [&] { sim.run(frame, steps); });
    s.attach(sim);
    const double e1 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("final_energy", frame.meta.get(kEnergy), "eps");
    s.check_invariant(
        "nve_energy_change_per_atom", (e1 - e0) / frame.nlocal(), 1e-3, "eps",
        "velocity Verlet at dt = 0.005 on the shifted LJ liquid keeps "
        "E_pot + E_kin within an O(dt^2) bounded error (float accumulation in "
        "mixed mode included), orders below 1e-3 eps/atom; a force that is "
        "not the energy's gradient drifts past it");
}

} // namespace
