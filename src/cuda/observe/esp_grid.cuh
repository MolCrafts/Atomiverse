#pragma once
#include "../scf/internal/esp_fit.cuh"
#include "atomiverse/cpu/observe/internal/esp_grid.h"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/observe/esp_charges.cuh"
#include <map>

namespace ATV::cuda::scf::internal {
namespace {
struct Site {
    double x[3], radius;
};
struct Bounds {
    double lo[3], hi[3];
};
struct CombineBounds {
    __host__ __device__ Bounds operator()(Bounds a, Bounds b) const {
        for (int d = 0; d < 3; ++d) {
            a.lo[d] = fmin(a.lo[d], b.lo[d]);
            a.hi[d] = fmax(a.hi[d], b.hi[d]);
        }
        return a;
    }
};
struct Lattice {
    double start[3], spacing, band;
    int size[3];
};
struct Surface {
    int first, count;
    double scale, r;
};
struct Probe {
    double x[3];
};

__global__ void site_bounds(const Site* sites, int n, Bounds* bounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        for (int d = 0; d < 3; ++d)
            bounds[i].lo[d] = bounds[i].hi[d] = sites[i].x[d];
}

// Each lane owns a candidate. Splitting the atom axis also distributes
// exclusions for large molecules. Bits encode inside and near, respectively.
__global__ void candidates(const Site* sites, int atoms, Lattice box,
                           const Surface* shells, const int* offsets,
                           int groups, int scales,
                           const cpu::internal::MkDirection* directions,
                           int count, Probe* points, unsigned* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    Probe p;
    int owner = -1;
    double scale = 1;
    if (shells) {
        int lo = 0, hi = groups;
        while (lo + 1 < hi) {
            int mid = (lo + hi) / 2;
            if (offsets[mid] <= i)
                lo = mid;
            else
                hi = mid;
        }
        owner = lo / scales;
        Surface s = shells[lo];
        auto dir = directions[s.first + (i - offsets[lo])];
        scale = s.scale;
        const auto& c = sites[owner];
        p = {{fma(s.r * dir.rho, dir.cosine, c.x[0]),
              fma(s.r * dir.rho, dir.sine, c.x[1]), fma(s.r, dir.z, c.x[2])}};
    } else {
        int k = i;
        for (int d = 2; d >= 0; --d) {
            p.x[d] = fma(double(k % box.size[d]), box.spacing, box.start[d]);
            k /= box.size[d];
        }
    }
    if (!blockIdx.y)
        points[i] = p;
    unsigned mask = shells ? 2 : 0;
    for (int a = blockIdx.y; a < atoms; a += gridDim.y) {
        if (a == owner)
            continue;
        Site s = sites[a];
        double x = p.x[0] - s.x[0], y = p.x[1] - s.x[1], z = p.x[2] - s.x[2];
        double r = sqrt(fma(z, z, fma(y, y, x * x)));
        if (r < scale * s.radius) {
            mask |= 1;
            break;
        }
        if (r <= s.radius + box.band)
            mask |= 2;
    }
    if (gridDim.y == 1)
        flags[i] = mask;
    else
        atomicOr(flags + i, mask);
}

__global__ void outside(unsigned* flags, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        flags[i] = flags[i] == 2;
}
__global__ void to_bohr(double* points, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        for (int d = 0; d < 3; ++d)
            points[3ull * i + d] *= units::kAngstromInBohr;
}
} // namespace

// Setup owns the compacted coordinates until the fit returns. Only the
// public grid operation materializes a host vector.
struct EspGrid {
    thrust::device_vector<double> coords;
    int size = 0;
    template <class Model>
    EspGrid(const cpu::Frame& frame, const Model& model) {
        const cpu::internal::EspSites input(frame);
        int atoms = frame.nlocal();
        constexpr bool mk = std::is_same_v<Model, MKCharges>;
        if constexpr (!mk)
            cpu::internal::check_chelpg(atoms, model.spacing_ang,
                                        model.band_ang);
        std::vector<Site> host;
        for (int i = 0; i < atoms; ++i) {
            auto c = input.pos_ang[i];
            host.push_back(
                {{c[0], c[1], c[2]}, cpu::internal::bondi_radius(input.z[i])});
        }
        thrust::device_vector<Site> sites(host);
        thrust::device_vector<Surface> shells;
        thrust::device_vector<cpu::internal::MkDirection> directions;
        thrust::device_vector<int> offsets;
        thrust::device_vector<unsigned char> temp;
        size_t bytes = 0;
        Lattice box{};
        int scales = 0, count = 0;
        constexpr int limit = std::numeric_limits<int>::max() - kDefaultBlock;
        if constexpr (mk) {
            std::vector<Surface> groups;
            std::vector<cpu::internal::MkDirection> dirs;
            std::map<int, int> patterns;
            std::vector<int> lengths;
            scales = model.shell_scales.size();
            for (auto site : host)
                for (double scale : model.shell_scales) {
                    double r = site.radius * scale;
                    int n = cpu::internal::mk_count(model.density_per_ang2, r);
                    if (n > limit - count)
                        throw std::invalid_argument(
                            "MK grid exceeds index range");
                    auto [it, added] = patterns.emplace(n, dirs.size());
                    if (added)
                        for (int i = 0; i < n; ++i)
                            dirs.push_back(cpu::internal::mk_direction(i, n));
                    groups.push_back({it->second, n, scale, r});
                    lengths.push_back(n);
                    count += n;
                }
            if (!count)
                return;
            directions = dirs;
            shells = groups;
            offsets = lengths;
            int* off = offsets.data().get();
            ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                nullptr, bytes, off, off, int(groups.size())));
            temp.resize(bytes);
            ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
                temp.data().get(), bytes, off, off, int(groups.size())));
        } else {
            thrust::device_vector<Bounds> bounds(atoms + 1);
            auto ptr = bounds.data().get();
            site_bounds<<<grid_size(atoms), kDefaultBlock>>>(sites.data().get(),
                                                             atoms, ptr);
            ATV_CUDA_CHECK(cudaGetLastError());
            Bounds init{};
            for (int d = 0; d < 3; ++d)
                init.lo[d] = init.hi[d] = host[0].x[d];
            ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(nullptr, bytes, ptr,
                                                     ptr + atoms, atoms,
                                                     CombineBounds{}, init));
            temp.resize(bytes);
            ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(temp.data().get(), bytes,
                                                     ptr, ptr + atoms, atoms,
                                                     CombineBounds{}, init));
            Bounds range = bounds[atoms];
            box.spacing = model.spacing_ang;
            box.band = model.band_ang;
            count = 1;
            for (int d = 0; d < 3; ++d) {
                box.start[d] = range.lo[d] - box.band;
                double end = range.hi[d] + box.band + 1e-9;
                double steps = (end - box.start[d]) / box.spacing;
                if (!std::isfinite(steps) || steps >= limit / count)
                    throw std::invalid_argument(
                        "CHELPG grid exceeds index range");
                int n = int(steps) + 1;
                while (std::fma(double(n - 1), box.spacing, box.start[d]) > end)
                    --n;
                while (n <= limit / count
                       && std::fma(double(n), box.spacing, box.start[d]) <= end)
                    ++n;
                if (n > limit / count)
                    throw std::invalid_argument(
                        "CHELPG grid exceeds index range");
                box.size[d] = n;
                count *= n;
            }
        }
        thrust::device_vector<Probe> points(count);
        thrust::device_vector<unsigned> flags(count, 0);
        thrust::device_vector<int> selected(1);
        coords.resize(3ull * count);
        auto src = points.data().get();
        auto dst = reinterpret_cast<Probe*>(coords.data().get());
        auto keep = flags.data().get();
        auto num = selected.data().get();
        candidates<<<dim3(grid_size(count),
                          std::min(65535, grid_size(atoms, 32))),
                     kDefaultBlock>>>(
            sites.data().get(), atoms, box, shells.data().get(),
            offsets.data().get(), shells.size(), scales,
            directions.data().get(), count, src, keep);
        outside<<<grid_size(count), kDefaultBlock>>>(keep, count);
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, bytes, src, keep,
                                                  dst, num, count));
        temp.resize(bytes);
        ATV_CUDA_CHECK(cub::DeviceSelect::Flagged(temp.data().get(), bytes, src,
                                                  keep, dst, num, count));
        size = selected[0];
    }
    Points retrieve(const cpu::Frame& frame) const {
        Points result(size);
        if (size)
            ATV_CUDA_CHECK(cudaMemcpy(result.data(), coords.data().get(),
                                      size * sizeof(Points::value_type),
                                      cudaMemcpyDeviceToHost));
        units::Conversion length(
            units::PhysicalUnits::from_style("electronic").length(),
            cpu::internal::esp_data_units(frame).length());
        for (auto& p : result)
            for (auto& x : p)
                x = length(x);
        return result;
    }
};
} // namespace ATV::cuda::scf::internal
