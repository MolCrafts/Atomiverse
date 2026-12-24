/// @file benchmarks/perf/md/bench_multi_gpu_md.cu
/// @brief Two-GPU `MultiGpu::run_nve_pe` on a bonded LJ lattice whose atoms
///        drift across the subdomain boundary (migration every reneighbor).
///        The step loop is the `multi_gpu/run` NVTX range: under
///        `nsys profile --trace=cuda,nvtx` it must hold no host
///        synchronization (cudaStreamSynchronize / cudaDeviceSynchronize /
///        cudaEventSynchronize) and no blocking cudaMemcpy (iron law 10).
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ATV;
namespace {
// side^3 LJ lattice (spacing 1.2 sigma) with a harmonic bond between
// x-neighbors of each row, and a uniform drift along x plus a deterministic
// thermal jitter, so every reneighbor migrates atoms across the x split.
cpu::Frame make_drifting_chains(int side) {
    const double spacing = 1.2, L = side * spacing;
    const int n = side * side * side;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(L));
    auto tag_of = [side](int ix, int iy, int iz) {
        return (ix * side + iy) * side + iz;
    };
    for (int ix = 0; ix < side; ++ix)
        for (int iy = 0; iy < side; ++iy)
            for (int iz = 0; iz < side; ++iz) {
                const int i = tag_of(ix, iy, iz);
                f.span(kAtom_x)[i] = (ix + 0.5) * spacing;
                f.span(kAtom_y)[i] = (iy + 0.5) * spacing;
                f.span(kAtom_z)[i] = (iz + 0.5) * spacing;
                f.span(kAtom_vx)[i] = 2.0 + 0.3 * std::sin(0.7 * i);
                f.span(kAtom_vy)[i] = 0.3 * std::sin(1.3 * i + 0.2);
                f.span(kAtom_vz)[i] = 0.3 * std::sin(1.9 * i + 0.4);
                f.span(kAtom_mass)[i] = 1.0;
                f.span(kAtom_type)[i] = 0;
                f.span(kAtom_tag)[i] = i;
            }
    f.rebuild_tag_index(0, f.nlocal());
    for (int iy = 0; iy < side; ++iy)
        for (int iz = 0; iz < side; ++iz)
            for (int ix = 0; ix < side - 1; ++ix)
                f.add_bond(tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
    f.build_special_list();
    return f;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 4)
        throw std::invalid_argument(
            "usage: bench_multi_gpu_md [side=32] [steps=200] [reneigh=10]");
    const int side = argc > 1 ? std::stoi(argv[1]) : 32;
    const int steps = argc > 2 ? std::stoi(argv[2]) : 200;
    const int reneigh = argc > 3 ? std::stoi(argv[3]) : 10;
    if (side < 8 || steps < 1 || reneigh < 1)
        throw std::invalid_argument(
            "side >= 8, steps >= 1 and reneigh >= 1 required");
    int visible = 0;
    ATV_CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (visible < 2)
        throw std::runtime_error(
            "bench_multi_gpu_md requires at least 2 visible GPUs");

    ATV::cuda::md::MultiGpu mg(2);
    const cpu::Frame g = make_drifting_chains(side);
    // Ghost bands of 2.8 sigma on both faces of a slab: reserve as many rows
    // again as each subdomain owns.
    mg.partition(g, 1.0, 0.1);
    mg.setup_force_engine(2.5, 1.0, 1.0, 0.3);
    mg.setup_bonded({100.0}, {1.2});
    mg.enable_special_bonds();
    const auto t0 = std::chrono::steady_clock::now();
    mg.run_nve_pe(steps, 0.005, reneigh);
    const auto t1 = std::chrono::steady_clock::now();
    const double us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / steps;
    if (!std::isfinite(us) || us <= 0)
        throw std::runtime_error("non-finite or non-positive step time");
    int owned = 0;
    for (int s = 0; s < mg.count(); ++s)
        owned += mg.n_local(s);
    if (owned != g.nlocal())
        throw std::runtime_error("atoms not conserved: " + std::to_string(owned)
                                 + " owned of " + std::to_string(g.nlocal()));
    std::printf("run_nve_pe us_per_step=%.9g atoms=%d gpus=%d steps=%d "
                "reneigh=%d owned=%d/%d\n",
                us, g.nlocal(), mg.count(), steps, reneigh, mg.n_local(0),
                mg.n_local(1));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "bench_multi_gpu_md: %s\n", e.what());
    return 1;
}
