/// @file benchmarks/perf/md/multi_gpu.cu
/// @brief md.multi-gpu-force-cuda: two-GPU per-step forward halo plus the
///        combined LJ + bonded force evaluation (MultiGpu) on a bonded 4³
///        grid in a 12 σ cube (LJ ε = 0.1, σ = 2, cutoff 5; harmonic bonds
///        and angles, multi/harmonic dihedrals along x chains; 1-2/1-3/1-4
///        LJ excluded). Runs on --param gpus=N GPUs (default 2; 1
///        exercises the same path without peer traffic); fewer visible GPUs
///        is a usage error. A sample is --steps (default 100) iterations of
///        forward_comm + compute_forces. Check: the gathered forces against
///        cpu::Evaluate with the same force field.
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "twin_tolerance.cuh"

namespace
{
using namespace ATV;
using namespace atv_perf;

constexpr int kSide = 4;
constexpr double kL = 12.0, kCutoff = 5.0, kEps = 0.1, kSigma = 2.0, kSkin = 2.0;

cpu::Frame make_bonded_grid()
{
    const int n = kSide * kSide * kSide;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(kL));
    const double sp = kL / kSide;
    int idx = 0;
    for (int ix = 0; ix < kSide; ++ix)
    {
        for (int iy = 0; iy < kSide; ++iy)
        {
            for (int iz = 0; iz < kSide; ++iz)
            {
                f.span(kAtom_x)[idx] = (ix + 0.5) * sp;
                f.span(kAtom_y)[idx] = (iy + 0.5) * sp;
                f.span(kAtom_z)[idx] = (iz + 0.5) * sp;
                f.span(kAtom_vx)[idx] = 0.01 * idx;
                f.span(kAtom_mass)[idx] = 1.0;
                f.span(kAtom_type)[idx] = 0;
                f.span(kAtom_tag)[idx] = idx;
                ++idx;
            }
        }
    }
    // add_bond/add_angle resolve tags through the tag→local map.
    f.rebuild_tag_index(0, f.nlocal());
    auto tag_of = [](int ix, int iy, int iz) { return (ix * kSide + iy) * kSide + iz; };
    for (int iy = 0; iy < kSide; ++iy)
    {
        for (int iz = 0; iz < kSide; ++iz)
        {
            for (int ix = 0; ix < kSide - 1; ++ix)
                f.add_bond(tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
            for (int ix = 1; ix < kSide - 1; ++ix)
                f.add_angle(tag_of(ix - 1, iy, iz), tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
            for (int ix = 1; ix < kSide - 2; ++ix)
            {
                f.add_dihedral(tag_of(ix - 1, iy, iz), tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz),
                               tag_of(ix + 2, iy, iz), 0);
            }
        }
    }
    f.build_special_list();
    return f;
}

ATV_PERF_CASE(s, {"md.multi-gpu-force-cuda",
                  Backend::cuda,
                  Scope::steady_loop,
                  "two-GPU forward halo + combined LJ/bonded forces",
                  {"lj-bonded"},
                  0.03,
                  1e-5})
{
    const BigInt iterations = s.steps(100);
    const int gpus = static_cast<int>(s.param_number("gpus", 2));
    int visible = 0;
    ATV_CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (gpus < 1 || visible < gpus)
    {
        throw UsageError("md.multi-gpu-force-cuda: --param gpus=" + std::to_string(gpus) +
                         " needs that many visible GPUs, found " + std::to_string(visible));
    }
    const std::vector<double> K{100.0};
    const std::vector<double> r0{2.0};
    const std::vector<double> aK{50.0};
    const std::vector<double> aT{109.5 * std::numbers::pi / 180.0};
    const std::vector<std::array<double, 5>> dC{{1.0, 0.5, -0.3, 0.2, 0.1}};
    auto g = make_bonded_grid();

    cuda::md::MultiGpu mg(gpus);
    mg.partition(g);
    mg.setup_force_engine(kCutoff, kEps, kSigma, kSkin);
    mg.setup_bonded(K, r0, aK, aT, dC);
    mg.enable_special_bonds();
    mg.reneighbor();
    auto step = [&] {
        mg.forward_comm();        // per-step position halo (forward, packed)
        mg.compute_forces(false); // LJ + bonded + reverse halo (packed)
    };
    s.warmup([&] {
        for (BigInt i = 0; i < iterations; ++i)
            step();
    });
    s.measure(static_cast<double>(iterations), "iteration", [&] {
        for (BigInt i = 0; i < iterations; ++i)
            step();
    });
    s.metric("gpus", mg.count(), "count");

    cpu::Frame gpu = g;
    mg.gather_forces(gpu);
    cpu::Frame ref = g;
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::NeighborList<>{kCutoff, kSkin, 1, 0, true});
    auto scaled = cpu::PairLJCut{kEps, kSigma, kCutoff};
    scaled.set_special_bonds(0.0, 0.0, 0.0);
    eval.set_evaluator(std::move(scaled));
    eval.set_evaluator(cpu::BondHarmonic{K, r0});
    eval.set_evaluator(cpu::AngleHarmonic{aK, aT});
    std::vector<std::vector<double>> dcpu;
    dcpu.reserve(dC.size());
    for (const auto& c : dC)
        dcpu.emplace_back(c.begin(), c.end());
    eval.set_evaluator(cpu::DihedralMultiHarmonic{dcpu});
    eval.build();
    eval.run(ref);
    // Both frames keep the global tag order of the input (gather_forces
    // writes by tag; the CPU twin is evaluated on an unsorted copy).
    std::vector<double> by_tag_gpu(3 * static_cast<std::size_t>(g.nlocal()));
    std::vector<double> by_tag_ref(3 * static_cast<std::size_t>(g.nlocal()));
    double fmax = 0;
    for (int i = 0; i < g.nlocal(); ++i)
    {
        const auto tg = static_cast<std::size_t>(gpu.span(kAtom_tag)[i]);
        const auto tr = static_cast<std::size_t>(ref.span(kAtom_tag)[i]);
        const double fg[3] = {gpu.span(kAtom_fx)[i], gpu.span(kAtom_fy)[i], gpu.span(kAtom_fz)[i]};
        const double fr[3] = {ref.span(kAtom_fx)[i], ref.span(kAtom_fy)[i], ref.span(kAtom_fz)[i]};
        for (int d = 0; d < 3; ++d)
        {
            by_tag_gpu[3 * tg + d] = fg[d];
            by_tag_ref[3 * tr + d] = fr[d];
            fmax = std::max(fmax, std::abs(fr[d]));
        }
    }
    std::size_t worst = 0;
    for (std::size_t k = 0; k < by_tag_gpu.size(); ++k)
    {
        if (!(std::abs(by_tag_gpu[k] - by_tag_ref[k]) <= std::abs(by_tag_gpu[worst] - by_tag_ref[worst])))
            worst = k;
    }
    s.check_cpu_twin("max_force", by_tag_gpu[worst], by_tag_ref[worst], twin::force_rtol() * std::max(fmax, 1.0), 0.0,
                     "eps/sigma", twin::kWhy);
}

} // namespace
