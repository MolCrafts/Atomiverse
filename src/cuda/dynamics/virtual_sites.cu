/// @file cuda/dynamics/virtual_sites.cu
#include "atomiverse/cuda/dynamics/virtual_sites.cuh"

#include "atomiverse/core/dihedral_geom.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"

#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ATV::cuda::md {
namespace {
struct Site {
    int site, p0, p1, p2;
    double a, b, c;
};

// The tile sort never permutes Frame rows. Each thread owns one site,
// while arbitrarily many sites can deposit on the same physical row.
template <bool Reverse>
__global__ void apply_sites(Frame::Atoms atoms, const Site* sites, int count,
                            Box cell, ForceFault* fault, acc_t* stress) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    ::cuda::std::array<acc_t, 6> moment{};
    if (i < count && !state_frozen(fault)) {
        const Site s = sites[i];
        const auto box = cell.current();
        pos_t* x[] = {atoms.x, atoms.y, atoms.z};
        pos_t* corr[] = {atoms.x_corr, atoms.y_corr, atoms.z_corr};
        double r[3], u[3], v[3], n[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            r[d] = load_position(x[d], corr[d], s.p0);
            u[d] = load_position(x[d], corr[d], s.p1) - r[d];
            v[d] = load_position(x[d], corr[d], s.p2) - r[d];
        }
        box.min_image(u[0], u[1], u[2]);
        box.min_image(v[0], v[1], v[2]);
        if constexpr (!Reverse) {
            dihedral_geom::cross(u[0], u[1], u[2], v[0], v[1], v[2], n[0], n[1],
                                 n[2]);
            ImageInt image[3];
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                r[d] += s.a * u[d] + s.b * v[d] + s.c * n[d];
                image[d] = atoms.image[3 * s.p0 + d];
            }
            // CUDA Verlet wraps every drift, including reconstructed rows.
            box.wrap_position(r[0], r[1], r[2], image);
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                store_position(x[d], corr[d], s.site, mixed_t(r[d]));
                atoms.image[3 * s.site + d] = image[d];
            }
        } else {
            fixed_t* force[] = {atoms.fx, atoms.fy, atoms.fz};
            double f[3], t1[3]{}, t2[3]{};
#pragma unroll
            for (int d = 0; d < 3; ++d)
                f[d] = decode_force<double>(force[d][s.site]);
            if (s.c != 0) {
                dihedral_geom::cross(v[0], v[1], v[2], f[0], f[1], f[2], t1[0],
                                     t1[1], t1[2]);
                dihedral_geom::cross(f[0], f[1], f[2], u[0], u[1], u[2], t2[0],
                                     t2[1], t2[2]);
                if (stress) {
                    // Cofactor derivative of the cross product under strain:
                    // c [(n.F) I - F tensor n - n tensor F].
                    dihedral_geom::cross(u[0], u[1], u[2], v[0], v[1], v[2],
                                         n[0], n[1], n[2]);
                    const double dot = n[0] * f[0] + n[1] * f[1] + n[2] * f[2];
#pragma unroll
                    for (int d = 0; d < 3; ++d)
                        moment[d] = s.c * (dot - 2 * n[d] * f[d]);
                    moment[3] = -s.c * (n[0] * f[1] + n[1] * f[0]);
                    moment[4] = -s.c * (n[0] * f[2] + n[2] * f[0]);
                    moment[5] = -s.c * (n[1] * f[2] + n[2] * f[1]);
                }
            }
#pragma unroll
            for (int d = 0; d < 3; ++d) {
                const double g1 = s.a * f[d] + s.c * t1[d],
                             g2 = s.b * f[d] + s.c * t2[d];
                add_force(force[d], s.p0, f[d] - g1 - g2, fault);
                add_force(force[d], s.p1, g1, fault);
                add_force(force[d], s.p2, g2, fault);
                store_force(force[d], s.site, 0.0, fault);
            }
        }
    }
    if (Reverse && stress) {
        using Reduce =
            cub::BlockReduce<::cuda::std::array<acc_t, 6>, kDefaultBlock>;
        __shared__ typename Reduce::TempStorage storage;
        const auto sum =
            Reduce(storage).Reduce(moment, SumComponents<acc_t, 6>{});
        if (threadIdx.x == 0) {
#pragma unroll
            for (int d = 0; d < 6; ++d)
                atomicAdd(stress + d, sum[d]);
        }
    }
}
} // namespace

struct VirtualSites::State {
    const std::int64_t* tags = nullptr;
    Site* rows = nullptr;
    int count = 0;
    ~State() { cudaFree(rows); }
};

void VirtualSites::add_weighted3(TagInt site, TagInt p0, TagInt p1, TagInt p2,
                                 double alpha) {
    add_out_of_plane3(site, p0, p1, p2, alpha * .5, alpha * .5, 0);
}

void VirtualSites::add_out_of_plane3(TagInt site, TagInt p0, TagInt p1,
                                     TagInt p2, double a, double b, double c) {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
        throw std::invalid_argument(
            "VirtualSites: coefficients must be finite");
    sites_.push_back({site, p0, p1, p2, a, b, c});
    resolved_.reset();
}

std::shared_ptr<VirtualSites::State>
VirtualSites::resolve(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    // Identity replacement allocates new columns before freeing the old ones.
    // Both components retain the same upload until destroy.
    if (auto old = resolved_.lock(); old && old->tags == f.atoms.tag)
        return old;
    auto state = std::make_shared<State>();
    state->tags = f.atoms.tag;
    if (sites_.empty())
        return state;
    const int n = f.n_local();
    std::vector<std::int64_t> tags(n);
    std::vector<mixed_t> mass(n);
    ATV_CUDA_CHECK(cudaMemcpy(tags.data(), f.atoms.tag,
                              n * sizeof(std::int64_t),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(mass.data(), f.atoms.mass, n * sizeof(mixed_t),
                              cudaMemcpyDeviceToHost));
    std::unordered_map<std::int64_t, int> rows;
    rows.reserve(n);
    for (int i = 0; i < n; ++i)
        if (!rows.emplace(tags[i], i).second)
            throw std::invalid_argument("VirtualSites: duplicate atom tag");
    auto row = [&](TagInt tag) {
        auto it = rows.find(tag);
        if (it == rows.end())
            throw std::runtime_error("VirtualSites: missing owned tag "
                                     + std::to_string(tag));
        return it->second;
    };
    std::vector<Site> records;
    records.reserve(sites_.size());
    std::unordered_set<int> targets;
    for (const auto& def : sites_) {
        Site s{row(def.site), row(def.p0), row(def.p1), row(def.p2),
               def.a,         def.b,       def.c};
        if (!targets.insert(s.site).second)
            throw std::invalid_argument("VirtualSites: duplicate site tag");
        // Disjoint mass classes also exclude every site-as-parent dependency.
        if (mass[s.site] != 0
            || !(mass[s.p0] > 0 && mass[s.p1] > 0 && mass[s.p2] > 0))
            throw std::invalid_argument("VirtualSites: set site masses to zero "
                                        "and parent masses positive");
        records.push_back(s);
    }
    state->count = size();
    const auto bytes = records.size() * sizeof(Site);
    ATV_CUDA_CHECK(device_malloc(&state->rows, bytes));
    ATV_CUDA_CHECK(
        cudaMemcpy(state->rows, records.data(), bytes, cudaMemcpyHostToDevice));
    resolved_ = state;
    return state;
}

void VirtualSites::Place::build(const BuildContext& ctx) {
    state_ = table_->resolve(ctx);
    // Seed the initial neighbor list even before initialize_forces.
    launch(
        {ctx.runtime, ctx.frame, ATV::slot_of(ATV::md::Phase::pre_force), 0});
}

void VirtualSites::Place::launch(const LaunchContext& ctx) {
    if (!state_->count)
        return;
    apply_sites<false><<<grid_size(state_->count), kDefaultBlock, 0,
                         static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        ctx.frame.atoms, state_->rows, state_->count, ctx.runtime.host_box,
        ctx.frame.force_fault, nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void VirtualSites::Redistribute::launch(const LaunchContext& ctx) {
    if (!ctx.forces_requested || !state_->count)
        return;
    apply_sites<true><<<grid_size(state_->count), kDefaultBlock, 0,
                        static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
        ctx.frame.atoms, state_->rows, state_->count, ctx.runtime.host_box,
        ctx.frame.force_fault,
        ctx.stress_requested ? &ctx.frame.scalars->stress[0] : nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::md
