#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/planewave/internal/d3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/planewave/internal/periodic_d3.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <thrust/device_vector.h>
#include <vector>

namespace ATV::cuda::pw::internal {
namespace {
namespace math = ATV::pw::internal::d3;
using ATV::pw::D3Damping;
constexpr int threads = 256;
struct Site {
    double3 position;
    int number;
};
struct Pair {
    math::Coefficient coefficient;
    double radius;
    int size;
};
struct Edge {
    double x, y, z, squared;
};
struct View {
    int count, images, capacity;
    Site* sites;
    double3* shifts;
    Pair* pairs;
    Edge* edges;
    double2* coordination;
    double* cn;
    double* lambda;
    double* output;
    int* error;
};

__device__ double3 difference(double3 end, double3 start) {
    return {end.x - start.x, end.y - start.y, end.z - start.z};
}
__device__ double squared(double3 delta) {
    return delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
}
__device__ double3 xyz(Edge edge) { return {edge.x, edge.y, edge.z}; }

__global__ void compact(View data) {
    const int left = blockIdx.y, right = blockIdx.x;
    if (right < left)
        return;
    const int index = left * data.count + right;
    const auto first = data.sites[left], second = data.sites[right];
    const auto offset = difference(second.position, first.position);
    const double covalent = math::element(first.number).covalent
                            + math::element(second.number).covalent;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage scan;
    int size = 0;
    for (int base = left == right ? data.images / 2 + 1 : 0; base < data.images;
         base += threads) {
        const int image = base + threadIdx.x;
        double3 delta{};
        if (image < data.images) {
            const auto shift = data.shifts[image];
            delta = {offset.x + shift.x, offset.y + shift.y,
                     offset.z + shift.z};
        }
        const double norm = squared(delta);
        if (image < data.images && norm == 0)
            atomicExch(data.error, 1);
        const int keep = norm > 0 && norm <= 1600;
        int prefix, total;
        Scan(scan).ExclusiveSum(keep, prefix, total);
        __syncthreads();
        if (size + total > data.capacity) {
            if (!threadIdx.x)
                atomicExch(data.error, 1);
            break;
        }
        if (keep) {
            const auto slot = size_t(index) * data.capacity + size + prefix;
            data.edges[slot] = {delta.x, delta.y, delta.z, norm};
            const double distance = sqrt(norm);
            const double weight =
                1 / (1 + exp(-16 * (covalent / distance - 1)));
            data.coordination[slot] = {weight, -16 * covalent * weight
                                                   * (1 - weight)
                                                   / (norm * distance)};
        }
        size += total;
    }
    if (!threadIdx.x) {
        data.pairs[index].size = size;
        data.pairs[index].radius = math::radius(first.number, second.number);
    }
}

__global__ void coordination(View data) {
    const int atom = blockIdx.x;
    double cn = 0;
    for (int other = 0; other < data.count; ++other) {
        const int index = min(atom, other) * data.count + max(atom, other);
        for (int entry = threadIdx.x; entry < data.pairs[index].size;
             entry += threads) {
            cn += (atom == other ? 2. : 1.)
                  * data.coordination[size_t(index) * data.capacity + entry].x;
        }
    }
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ Reduce::TempStorage scratch;
    const double sum = Reduce(scratch).Sum(cn);
    if (!threadIdx.x)
        data.cn[atom] = sum;
}

__global__ void interpolate(View data) {
    const int index = blockIdx.x * threads + threadIdx.x;
    const int left = index / data.count, right = index % data.count;
    if (left <= right)
        data.pairs[index].coefficient =
            math::interpolate(data.sites[left].number, data.sites[right].number,
                              data.cn[left], data.cn[right]);
}

template <int Sites>
struct Sum {
    double energy, virial[6], force[Sites][3], lambda[Sites];

    __device__ Sum operator+(const Sum& other) const {
        Sum result = *this;
        result.energy += other.energy;
        for (int lane = 0; lane < 6; ++lane)
            result.virial[lane] += other.virial[lane];
        for (int site = 0; site < Sites; ++site) {
            result.lambda[site] += other.lambda[site];
            for (int axis = 0; axis < 3; ++axis)
                result.force[site][axis] += other.force[site][axis];
        }
        return result;
    }

    __device__ void edge(int from, int to, double3 delta, double radial,
                         math::Coefficient coefficient, double adjoint) {
        lambda[from] += adjoint * coefficient.first;
        lambda[to] += adjoint * coefficient.second;
        const double components[] = {delta.x, delta.y, delta.z};
        for (int axis = 0; axis < 3; ++axis) {
            const double value = radial * components[axis];
            force[from][axis] += value;
            force[to][axis] -= value;
            virial[axis] -= value * components[axis];
        }
        virial[3] -= radial * delta.x * delta.y;
        virial[4] -= radial * delta.x * delta.z;
        virial[5] -= radial * delta.y * delta.z;
    }

    __device__ void flush(View data, int left, int right, int last = 0) const {
        using Reduce = cub::BlockReduce<Sum, threads>;
        __shared__ typename Reduce::TempStorage scratch;
        const Sum total = Reduce(scratch).Sum(*this);
        if (!threadIdx.x) {
            atomicAdd(data.output, total.energy);
            for (int lane = 0; lane < 6; ++lane)
                atomicAdd(data.output + 1 + lane, total.virial[lane]);
            const int ids[] = {left, right, last};
            for (int site = 0; site < Sites; ++site) {
                if (total.lambda[site] != 0)
                    atomicAdd(data.lambda + ids[site], total.lambda[site]);
                for (int axis = 0; axis < 3; ++axis)
                    atomicAdd(data.output + 7 + 3 * ids[site] + axis,
                              total.force[site][axis]);
            }
        }
        __syncthreads();
    }
};

template <bool Chain>
__global__ void pairs(View data, D3Damping damping) {
    const int left = blockIdx.z, right = blockIdx.y;
    if (right < left)
        return;
    const int index = left * data.count + right;
    const auto pair = data.pairs[index];
    const auto first = data.sites[left], second = data.sites[right];
    const auto offset = difference(second.position, first.position);
    const double ratio = 3 * math::element(first.number).moment
                         * math::element(second.number).moment;
    Sum<2> sum{};
    const int begin = !Chain && left == right ? data.images / 2 + 1 : 0;
    const int end = Chain ? pair.size : data.images;
    if (begin + blockIdx.x * threads >= end)
        return;
    for (int item = begin + blockIdx.x * threads + threadIdx.x; item < end;
         item += gridDim.x * threads) {
        if constexpr (Chain) {
            const auto slot = size_t(index) * data.capacity + item;
            const double radial = (data.lambda[left] + data.lambda[right])
                                  * data.coordination[slot].y;
            sum.edge(0, 1, xyz(data.edges[slot]), radial, {}, 0);
        } else {
            const auto shift = data.shifts[item];
            const double3 delta{offset.x + shift.x, offset.y + shift.y,
                                offset.z + shift.z};
            const double norm = squared(delta);
            if (norm > 9000 || norm == 0)
                continue;
            const auto term = math::pair(damping, norm, pair.radius, ratio);
            sum.energy += pair.coefficient.value * term.energy;
            sum.edge(0, 1, delta,
                     2 * pair.coefficient.value * term.derivative[0],
                     pair.coefficient, term.energy);
        }
    }
    sum.flush(data, left, right);
}

__global__ void triangles(View data) {
    const int left = blockIdx.z, right = blockIdx.y;
    if (right < left)
        return;
    const int first = left * data.count + right;
    const auto base = data.pairs[first];
    constexpr int width = 16;
    __shared__ Edge rows[width], columns[width];
    for (int last = right; last < data.count; ++last) {
        const int second = left * data.count + last;
        const auto alt = data.pairs[second],
                   closing = data.pairs[right * data.count + last];
        const int stride = (alt.size + width - 1) / width;
        const auto tiles = size_t((base.size + width - 1) / width) * stride;
        if (blockIdx.x >= tiles)
            continue;
        const double factor =
            sqrt(base.coefficient.value * alt.coefficient.value
                 * closing.coefficient.value);
        Sum<3> sum{};
        for (size_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
            const int row = (tile / stride) * width,
                      col = (tile % stride) * width;
            if (right == last && col < row)
                continue;
            if (threadIdx.x < width) {
                if (row + threadIdx.x < base.size)
                    rows[threadIdx.x] = data.edges[size_t(first) * data.capacity
                                                   + row + threadIdx.x];
                if (col + threadIdx.x < alt.size)
                    columns[threadIdx.x] =
                        data.edges[size_t(second) * data.capacity + col
                                   + threadIdx.x];
            }
            __syncthreads();
            const int across = threadIdx.x % width, down = threadIdx.x / width;
            if (row + down < base.size && col + across < alt.size
                && (right != last || row + down < col + across)) {
                const auto side = rows[down], next = columns[across];
                const auto delta = difference(xyz(next), xyz(side));
                const double norm = squared(delta);
                if (norm <= 1600 && norm > 0) {
                    const auto term = math::triangle(side.squared, next.squared, norm,
                                                     base.radius * alt.radius
                                                         * closing.radius);
                    const double energy = factor * term.energy;
                    sum.energy += energy;
                    sum.edge(0, 1, xyz(side), 2 * factor * term.derivative[0],
                             base.coefficient,
                             0.5 * energy / base.coefficient.value);
                    sum.edge(0, 2, xyz(next), 2 * factor * term.derivative[1],
                             alt.coefficient,
                             0.5 * energy / alt.coefficient.value);
                    sum.edge(1, 2, delta, 2 * factor * term.derivative[2],
                             closing.coefficient,
                             0.5 * energy / closing.coefficient.value);
                }
            }
            __syncthreads();
        }
        sum.flush(data, left, right, last);
    }
}

__global__ void merge(View data, cuda::Frame target, bool forces, bool stress,
                      bool energy, double scale) {
    const int atom = blockIdx.x * threads + threadIdx.x;
    if (*data.error)
        return;
    if (!atom && energy) {
        target.scalars->energy +=
            data.output[0] * 2 * cpu::pw::qe_units::rydberg_to_ev;
        if (stress)
            for (int lane = 0; lane < 6; ++lane)
                target.scalars->stress[lane] +=
                    data.output[1 + lane] * units::kHartreeInEv;
    }
    if (forces && atom < data.count) {
        const auto force = data.output + 7 + 3 * atom;
        add_force(target.atoms.fx, atom, force[0] * scale, target.force_fault);
        add_force(target.atoms.fy, atom, force[1] * scale, target.force_fault);
        add_force(target.atoms.fz, atom, force[2] * scale, target.force_fault);
    }
}
} // namespace

struct PeriodicD3::Storage {
    cudaStream_t stream;
    View view{};
    thrust::device_vector<Site> sites;
    thrust::device_vector<double3> shifts;
    thrust::device_vector<Pair> pairs;
    thrust::device_vector<Edge> edges;
    thrust::device_vector<double2> coordination;
    thrust::device_vector<double> cn, lambda, output;
    thrust::device_vector<int> error;
    double* host = nullptr;
    ~Storage() {
        if (host)
            cudaFreeHost(host);
    }
};

PeriodicD3::~PeriodicD3() = default;

PeriodicD3::PeriodicD3(const cpu::Frame& frame, D3Damping damping, bool atm,
                       cudaStream_t stream)
    : storage_(std::make_unique<Storage>()) {
    auto& buffers = *storage_;
    buffers.stream = stream;
    const int count = frame.nlocal();
    const auto& box = frame.box;
    if (count <= 0 || count > 46340 || !(box.volume() > 0))
        throw std::invalid_argument("PW D3 requires a bounded periodic system");
    std::vector<Site> sites(count);
    for (int atom = 0; atom < count; ++atom) {
        const int number = frame.span(kAtom_atomic_number)[atom];
        math::element(number);
        auto frac = box.to_fractional({frame.span(kAtom_x)[atom],
                                       frame.span(kAtom_y)[atom],
                                       frame.span(kAtom_z)[atom]});
        for (int axis = 0; axis < 3; ++axis)
            frac[axis] -= std::floor(frac[axis]);
        const auto pos = box.to_cartesian(frac) * units::kAngstromInBohr;
        sites[atom] = {{pos[0], pos[1], pos[2]}, number};
    }
    int bounds[3], capacity = 1, images = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const double inverse = units::kBohrInAngstrom / box.face_height(axis);
        const double bound = std::ceil(std::sqrt(9000.) * inverse);
        if (!(bound > 0 && (2 * bound + 1) * images < INT_MAX / 2))
            throw std::length_error("PW D3 image bounds exceeded");
        bounds[axis] = int(bound);
        images *= 2 * bounds[axis] + 1;
        capacity *= 2 * int(std::ceil(40 * inverse)) + 1;
    }
    std::vector<double3> shifts;
    shifts.reserve(images);
    for (int first = -bounds[0]; first <= bounds[0]; ++first)
        for (int second = -bounds[1]; second <= bounds[1]; ++second)
            for (int third = -bounds[2]; third <= bounds[2]; ++third) {
                const auto shift =
                    box.to_cartesian(
                        {double(first), double(second), double(third)})
                    * units::kAngstromInBohr;
                shifts.push_back({shift[0], shift[1], shift[2]});
            }
    const int size = count * count;
    buffers.sites = sites;
    buffers.shifts = shifts;
    buffers.pairs.resize(size);
    buffers.edges.resize(size_t(size) * capacity);
    buffers.coordination.resize(buffers.edges.size());
    buffers.cn.resize(count);
    buffers.lambda.resize(count);
    buffers.output.resize(7 + 3 * count);
    buffers.error.resize(1);
    ATV_CUDA_CHECK(cudaMallocHost(
        &buffers.host, buffers.output.size() * sizeof(double) + sizeof(int)));
    const auto data = buffers.view = {count,
                                      images,
                                      capacity,
                                      buffers.sites.data().get(),
                                      buffers.shifts.data().get(),
                                      buffers.pairs.data().get(),
                                      buffers.edges.data().get(),
                                      buffers.coordination.data().get(),
                                      buffers.cn.data().get(),
                                      buffers.lambda.data().get(),
                                      buffers.output.data().get(),
                                      buffers.error.data().get()};
    compact<<<dim3(count, count), threads, 0, stream>>>(data);
    coordination<<<count, threads, 0, stream>>>(data);
    interpolate<<<(size + threads - 1) / threads, threads, 0, stream>>>(data);
    pairs<false><<<dim3((images + threads - 1) / threads, count, count),
                   threads, 0, stream>>>(data, damping);
    if (atm)
        triangles<<<dim3(512, count, count), threads, 0, stream>>>(data);
    pairs<true><<<dim3((capacity + threads - 1) / threads, count, count),
                  threads, 0, stream>>>(data, damping);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PeriodicD3::publish(cuda::Frame& target, bool forces, bool stress,
                         bool energy) {
    const auto data = storage_->view;
    const double scale = units::convert(1., units::Force::HartreePerBohr,
                                        units::Force::eVPerAngstrom);
    merge<<<(data.count + threads - 1) / threads, threads, 0,
            storage_->stream>>>(data, target, forces, stress, energy, scale);
    ATV_CUDA_CHECK(cudaGetLastError());
}

std::span<const double> PeriodicD3::retrieve(bool forces, bool stress) {
    const auto data = storage_->view;
    std::span<double> result(storage_->host, forces   ? storage_->output.size()
                                             : stress ? 7
                                                      : 1);
    auto* error =
        reinterpret_cast<int*>(storage_->host + storage_->output.size());
    ATV_CUDA_CHECK(cudaMemcpyAsync(result.data(), data.output,
                                   result.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, storage_->stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(error, data.error, sizeof(int),
                                   cudaMemcpyDeviceToHost, storage_->stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(storage_->stream));
    if (*error)
        throw std::invalid_argument(
            "PW D3: coincident atoms or image overflow");
    return result;
}
} // namespace ATV::cuda::pw::internal
