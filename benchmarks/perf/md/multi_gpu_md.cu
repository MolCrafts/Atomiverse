/// @file benchmarks/perf/md/multi_gpu_md.cu
/// @brief md.multi-gpu-nve-cuda: `MultiGpu::run_nve_pe` on a bonded LJ
///        lattice whose atoms drift across the subdomain boundary, so every
///        reneighbor migrates atoms. A sample is --steps (default 200) NVE
///        steps of a --size³ lattice (default 32); --param reneigh=K
///        (default 10), --param gpus=N (default 2). Each sample's step loop is the `multi_gpu/run` NVTX
///        range, the window of the nsys check (no host
///        synchronization, no blocking copy). Check: atoms are conserved
///        across the migrations. Fewer than N visible GPUs is a usage error.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/communication/multi_gpu.cuh"
#include "atomiverse/cuda/device/error.cuh"

namespace
{
using namespace ATV;
using namespace atv_perf;

// side^3 LJ lattice (spacing 1.2 sigma) with a harmonic bond between
// x-neighbors of each row, and a uniform drift along x plus a deterministic
// thermal jitter, so every reneighbor migrates atoms across the x split.
cpu::Frame make_drifting_chains(int side)
{
    const double spacing = 1.2;
    const double L = side * spacing;
    const int n = side * side * side;
    cpu::Frame f(n);
    f.box.set_cell(Mat3::cubic(L));
    auto tag_of = [side](int ix, int iy, int iz) { return (ix * side + iy) * side + iz; };
    for (int ix = 0; ix < side; ++ix)
    {
        for (int iy = 0; iy < side; ++iy)
        {
            for (int iz = 0; iz < side; ++iz)
            {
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
        }
    }
    f.rebuild_tag_index(0, f.nlocal());
    for (int iy = 0; iy < side; ++iy)
    {
        for (int iz = 0; iz < side; ++iz)
        {
            for (int ix = 0; ix < side - 1; ++ix)
                f.add_bond(tag_of(ix, iy, iz), tag_of(ix + 1, iy, iz), 0);
        }
    }
    f.build_special_list();
    return f;
}

ATV_PERF_CASE(s, {"md.multi-gpu-nve-cuda",
                  Backend::cuda,
                  Scope::steady_loop,
                  "multi-GPU NVE with migration every reneighbor (sync-free loop)",
                  {"drifting-chains"},
                  0.03,
                  1e-5})
{
    const int side = s.size(32);
    const BigInt steps = s.steps(200);
    const int reneigh = static_cast<int>(s.param_number("reneigh", 10));
    const int gpus = static_cast<int>(s.param_number("gpus", 2));
    if (side < 8 || steps < 1 || reneigh < 1 || gpus < 1)
    {
        throw UsageError("md.multi-gpu-nve-cuda: --size >= 8, --steps >= 1, "
                         "--param reneigh >= 1 and --param gpus >= 1 required");
    }
    int visible = 0;
    ATV_CUDA_CHECK(cudaGetDeviceCount(&visible));
    if (visible < gpus)
    {
        throw UsageError("md.multi-gpu-nve-cuda: --param gpus=" + std::to_string(gpus) +
                         " needs that many visible GPUs, found " + std::to_string(visible));
    }

    cuda::md::MultiGpu mg(gpus);
    const cpu::Frame g = make_drifting_chains(side);
    // The lattice drifts along x as a whole, so its x-layers (side^2 atoms,
    // spacing 1.2) cross the subdomain faces one whole layer at a time. With d
    // subdomains along an axis one layer is d/side of the rows a subdomain
    // owns. The ghost band of cutoff + skin = 2.8 holds 2 to 3 layers per face.
    // A halo transfer reserves (1 + ghost_headroom) x the rows it first carried
    // (2 layers per face, so >= 0.5). A subdomain's rows past its owned ones
    // hold 2 faces x 3 layers of ghosts plus a layer and a half of migrants on
    // each split axis, and the edges and corners between them; a migration
    // channel carries a layer and a half. The chains condense from step 500 on
    // and one half of the box gathers a third more atoms (32^3 atoms, 1400
    // steps): every reserve holds half as much again.
    constexpr double condensed = 1.5;
    const double extent = side * 1.2;
    double rows = 1.0;
    double layer = 0.0;
    for (const int d : cuda::SpatialGrid(gpus, extent, extent, extent).dims())
    {
        if (d == 1)
            continue;
        const double share = static_cast<double>(d) / side;
        rows *= 1.0 + 7.5 * share;
        layer = std::max(layer, share);
    }
    mg.partition(g, std::max(0.5, condensed * rows - 1.0), condensed * 1.5 * layer);
    mg.setup_force_engine(2.5, 1.0, 1.0, 0.3);
    mg.setup_bonded({100.0}, {1.2});
    mg.enable_special_bonds();
    const auto sample = [&] { mg.run_nve_pe(steps, 0.005, reneigh); };
    s.warmup(sample);
    s.measure(static_cast<double>(steps), "step", sample);
    int owned = 0;
    for (int d = 0; d < mg.count(); ++d)
        owned += mg.n_local(d);
    s.check_invariant("atoms_lost", owned - g.nlocal(), 0.0, "atoms",
                      "migration moves atoms between subdomains, never "
                      "creates or drops them");
    s.metric("gpus", mg.count(), "count");
    for (int d = 0; d < mg.count(); ++d)
        s.metric("owned_gpu" + std::to_string(d), mg.n_local(d), "atoms");
}

} // namespace
