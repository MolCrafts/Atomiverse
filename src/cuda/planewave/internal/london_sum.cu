#include "atomiverse/cuda/planewave/internal/london_sum.cuh"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/planewave/qe_units.h"
#include "atomiverse/cuda/device/error.cuh"
#include <cub/block/block_reduce.cuh>
#include <limits>

namespace ATV::cuda::pw::internal {
namespace {
constexpr int threads = 128;
constexpr double bohr = cpu::pw::qe_units::angstrom_to_bohr;
struct Images {
    double inverse[9], cutoff2, zero2;
    int extent[3];
    long long count;
};

struct AddTerms {
    __device__ LondonTerm operator()(LondonTerm left, const LondonTerm& right) const {
        left.energy_ha += right.energy_ha;
        for (int lane = 0; lane < 6; ++lane)
            left.virial_ha[lane] += right.virial_ha[lane];
        for (int axis = 0; axis < 3; ++axis)
            left.force_au[axis] += right.force_au[axis];
        return left;
    }
};

__device__ void position(const Frame& frame, int atom, double* value) {
    const auto& atoms = frame.atoms;
    value[0] = load_position(atoms.x, atoms.x_corr, atom) * bohr;
    value[1] = load_position(atoms.y, atoms.y_corr, atom) * bohr;
    value[2] = load_position(atoms.z, atoms.z_corr, atom) * bohr;
}

using Reduce = cub::BlockReduce<LondonTerm, threads>;
template <typename Index>
__global__ void sum_images(Frame frame, Images images, int count,
                           const electronic::LondonD2::Pair* pairs,
                           const std::size_t* species, std::size_t stride,
                           LondonTerm* output) {
    const int first = blockIdx.x;
    double origin[3], cell[9];
    position(frame, first, origin);
    for (int entry = 0; entry < 9; ++entry)
        cell[entry] = frame.box[entry] * bohr;
    LondonTerm term{};
    for (int second = 0; second < count; ++second) {
        const auto pair = pairs[species[first] * stride + species[second]];
        if (pair.strength == 0)
            continue;
        double delta[3], shift[3];
        position(frame, second, delta);
        for (int axis = 0; axis < 3; ++axis)
            delta[axis] -= origin[axis];
        for (int axis = 0; axis < 3; ++axis) {
            const auto row = images.inverse + 3 * axis;
            shift[axis] = round(row[0] * delta[0] + row[1] * delta[1] + row[2] * delta[2]);
        }
        for (Index index = threadIdx.x; index < Index(images.count); index += threads) {
            const Index width = images.extent[0], height = images.extent[1];
            const Index plane = index / width;
            const double image[] = {int(index % width) - images.extent[0] / 2 - shift[0],
                                    int(plane % height) - images.extent[1] / 2 - shift[1],
                                    int(plane / height) - images.extent[2] / 2 - shift[2]};
            double displacement[3], distance2 = 0;
            for (int axis = 0; axis < 3; ++axis) {
                const auto row = cell + 3 * axis;
                displacement[axis] = delta[axis] + row[0] * image[0]
                                     + row[1] * image[1] + row[2] * image[2];
                distance2 += displacement[axis] * displacement[axis];
            }
            if (distance2 > images.cutoff2 || distance2 <= images.zero2)
                continue;
            const double scaled = pair.slope * sqrt(distance2);
            const double tail = scaled >= 60 ? 0 : exp(20 - scaled);
            const double damping = 1 / (1 + tail);
            const double inverse2 = 1 / distance2;
            const double attraction = pair.strength * damping * inverse2 * inverse2 * inverse2;
            const double gradient = attraction * inverse2 * (6 - scaled * tail * damping);
            term.energy_ha -= 0.5 * attraction;
            if (first != second)
                for (int axis = 0; axis < 3; ++axis)
                    term.force_au[axis] += gradient * displacement[axis];
            constexpr int left[] = {0, 1, 2, 0, 0, 1}, right[] = {0, 1, 2, 1, 2, 2};
            for (int lane = 0; lane < 6; ++lane)
                term.virial_ha[lane] -= 0.5 * gradient * displacement[left[lane]]
                                        * displacement[right[lane]];
        }
    }
    __shared__ Reduce::TempStorage scratch;
    const auto sum = Reduce(scratch).Reduce(term, AddTerms{});
    if (threadIdx.x == 0)
        output[first] = sum;
}

__global__ void sum_scalars(LondonTerm* terms, int count) {
    LondonTerm term{};
    for (int atom = threadIdx.x; atom < count; atom += threads)
        term = AddTerms{}(term, terms[atom]);
    __shared__ Reduce::TempStorage scratch;
    const auto sum = Reduce(scratch).Reduce(term, AddTerms{});
    if (threadIdx.x == 0) {
        terms[0].energy_ha = sum.energy_ha;
        for (int lane = 0; lane < 6; ++lane)
            terms[0].virial_ha[lane] = sum.virial_ha[lane];
    }
}

__global__ void publish_terms(Frame target, const LondonTerm* terms, int count,
                              bool forces, bool scalars, bool stress) {
    const int atom = blockIdx.x * threads + threadIdx.x;
    if (forces && atom < count) {
        auto& atoms = target.atoms;
        const auto force = terms[atom].force_au;
        constexpr double scale = units::kHartreePerBohrInEvPerAngstrom;
        add_force(atoms.fx, atom, force[0] * scale, target.force_fault);
        add_force(atoms.fy, atom, force[1] * scale, target.force_fault);
        add_force(atoms.fz, atom, force[2] * scale, target.force_fault);
    }
    if (scalars && atom == 0) {
        target.scalars->energy += terms->energy_ha * 2 * cpu::pw::qe_units::rydberg_to_ev;
        if (stress)
            for (int lane = 0; lane < 6; ++lane)
                target.scalars->stress[lane] += terms->virial_ha[lane] * units::kHartreeInEv;
    }
}
} // namespace

LondonSum::LondonSum(const electronic::LondonD2& model, const Mat3& cell,
                     std::span<const std::size_t> species, const Frame& frame,
                     cudaStream_t stream)
    : stream_(stream), count_(frame.n_atoms()) {
    if (count_ <= 0 || species.size() != std::size_t(count_))
        throw std::invalid_argument("LondonD2: missing atom species");
    for (auto index : species)
        if (index >= model.size())
            throw std::invalid_argument("LondonD2: invalid species");
    Images images{};
    images.count = 1;
    images.zero2 = 1e-10 * (cell * Vec3{1, 0, 0}).norm_squared();
    images.cutoff2 = model.cutoff() * model.cutoff();
    const auto inverse = cell.inverse();
    for (int axis = 0; axis < 3; ++axis) {
        const Vec3 row{inverse(axis, 0), inverse(axis, 1), inverse(axis, 2)};
        const double bound = model.cutoff() * row.norm();
        if (!std::isfinite(bound) || bound > (std::numeric_limits<int>::max() / 2 - 2))
            throw std::invalid_argument("LondonD2: invalid image extent");
        const int width = 2 * int(std::floor(bound + 0.5 + 16 * std::numeric_limits<AccReal>::epsilon() * (1 + bound))) + 1;
        if (images.count > (std::numeric_limits<long long>::max() - threads) / width)
            throw std::invalid_argument("LondonD2: image count overflow");
        images.extent[axis] = width;
        images.count *= width;
        for (int col = 0; col < 3; ++col)
            images.inverse[3 * axis + col] = row[col];
    }
    std::vector<electronic::LondonD2::Pair> pairs;
    for (std::size_t first = 0; first < model.size(); ++first)
        for (std::size_t second = 0; second < model.size(); ++second)
            pairs.push_back(model.pair(first, second));
    const auto bytes = pairs.size() * sizeof(*pairs_);
    try {
        ATV_CUDA_CHECK(cudaMallocHost(&host_, count_ * sizeof(*host_)));
        ATV_CUDA_CHECK(cudaMallocAsync(&device_, count_ * sizeof(*device_), stream));
        ATV_CUDA_CHECK(cudaMallocAsync(&pairs_, bytes, stream));
        ATV_CUDA_CHECK(cudaMallocAsync(&species_, species.size_bytes(), stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(pairs_, pairs.data(), bytes, cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(species_, species.data(), species.size_bytes(), cudaMemcpyHostToDevice, stream));
        if (images.count <= std::numeric_limits<unsigned>::max() - threads)
            sum_images<unsigned><<<count_, threads, 0, stream>>>(
                frame, images, count_, pairs_, species_, model.size(), device_);
        else
            sum_images<unsigned long long><<<count_, threads, 0, stream>>>(
                frame, images, count_, pairs_, species_, model.size(), device_);
        ATV_CUDA_CHECK(cudaGetLastError());
        if (count_ > 1) {
            sum_scalars<<<1, threads, 0, stream>>>(device_, count_);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    } catch (...) {
        release();
        throw;
    }
}

void LondonSum::release() {
    if (species_)
        cudaFreeAsync(species_, stream_);
    if (pairs_)
        cudaFreeAsync(pairs_, stream_);
    if (device_)
        cudaFreeAsync(device_, stream_);
    if (host_)
        cudaFreeHost(host_);
}
LondonSum::~LondonSum() { release(); }

const LondonTerm* LondonSum::retrieve(bool all_forces) {
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, device_, (all_forces ? count_ : 1) * sizeof(*host_),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return host_;
}

void LondonSum::publish(Frame& target, bool forces, bool scalars, bool stress) const {
    publish_terms<<<(count_ + threads - 1) / threads, threads, 0, stream_>>>(
        target, device_, count_, forces, scalars, stress);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::pw::internal
