#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
/// @file cuda/scf/mp2.cu
/// @brief Device-only Hartree-Fock to MP2 handoff, occupied-tiled AO-to-MO and energies.
#ifdef ATV_HAS_HF

#include "atomiverse/cuda/scf/mp2.cuh"

#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/transform_iterator.h>

#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/mp2_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <algorithm>

namespace ATV::cuda::scf::internal {
namespace {

struct Channels {
    double os;
    double ss;
    unsigned invalid;
};

struct Packet {
    Channels channels;
    double prior_ev;
    double reference;
    double correlation;
    double total;
};

struct AddChannels {
    __host__ __device__ Channels operator()(Channels a, Channels b) const {
        return {a.os + b.os, a.ss + b.ss, a.invalid | b.invalid};
    }
};

// SIMT: CUB owns thread/warp/block/grid reduction. Each mapped lane computes
// one (a,j,b) term from the contiguous a-fast tile; no contribution tensor is
// stored. Energies and products stay FP64. The exchanged integral is a tile
// transpose read; no second ovov array or global atomic is needed.
struct EnergyTerm {
    const double* tile;
    const double *ei, *ej;
    int oj;
    bool restricted;
    bool same_spin;
    int i;
    int n_occ;
    int first_occ;
    int n_active;
    int n_vir;

    __host__ __device__ Channels operator()(int index) const {
        const int a = index % n_vir;
        const int jb = index / n_vir;
        const int j = jb % n_active;
        const int b = jb / n_active;
        const double direct = tile[index];
        const double denom =
            ei[i] + ej[first_occ + j] - ei[n_occ + a] - ej[oj + b];
        if (!(denom < 0.0) || !isfinite(denom) || !isfinite(direct))
            return {0.0, 0.0, 1};
        if (!same_spin)
            return {direct * direct / denom, 0.0, 0};
        const double exchange = tile[b + j * n_vir + a * n_vir * n_active];
        if (!isfinite(exchange))
            return {0.0, 0.0, 1};
        if (!restricted) {
            const double diff = direct - exchange;
            return {0.0, 0.25 * diff * diff / denom, 0};
        }
        const double os = direct * direct / denom;
        return {os, os - direct * exchange / denom, 0};
    }
};

using Terms =
    thrust::transform_iterator<EnergyTerm, thrust::counting_iterator<int>>;

// These kernels have only O(1) scalar work, hence one thread. All O(N^5)
// transform/reduction work is cooperative cuBLAS/CUB work, not a serial kernel.
__global__ void initialize_packet(Packet* packet, const SystemScalars* scalars,
                                  bool accumulate) {
    *packet = Packet{};
    packet->prior_ev = accumulate ? scalars->energy : 0.0;
}

__global__ void accumulate_channels(Packet* packet, const Channels* channels) {
    packet->channels = AddChannels{}(packet->channels, *channels);
}

// Setup-only pointer map: one lane owns one sigma slab; a warp writes
// contiguous pointer entries and the grid covers n slabs with a tail guard.
// There is no reduction, shared scratch, atomic, or scientific-data copy.
// Repeating the read-only Co pointer lets pointer-batched cuBLAS share Co
// while every output matrix remains disjoint.
__global__ void initialize_batches(const double** left, const double** coeff,
                                   double** output, double* second,
                                   double* first, const double* co, int n,
                                   int nv, int no) {
    const int sigma = blockIdx.x * blockDim.x + threadIdx.x;
    if (sigma >= n)
        return;
    left[sigma] = second + static_cast<std::size_t>(sigma) * nv * n;
    coeff[sigma] = co;
    output[sigma] = first + static_cast<std::size_t>(sigma) * nv * no;
}

__global__ void publish_energy(Packet* packet, SystemScalars* scalars,
                               double os_scale, double ss_scale,
                               unsigned* status) {
    packet->reference = scalars->energy / units::kHartreeInEv;
    packet->correlation =
        os_scale * packet->channels.os + ss_scale * packet->channels.ss;
    packet->total = packet->reference + packet->correlation;
    if (!isfinite(packet->reference) || !isfinite(packet->correlation)
        || !isfinite(packet->total))
        packet->channels.invalid |= 2;
    if (!packet->channels.invalid)
        scalars->energy =
            packet->prior_ev + packet->total * units::kHartreeInEv;
    *status = packet->channels.invalid;
}

std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::length_error("cuda::scf::MP2: workspace size overflow");
    return a * b;
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuda::scf::MP2: cuBLAS failed (status "
                                 + std::to_string(static_cast<int>(status))
                                 + ")");
}

} // namespace

MP2Device::~MP2Device() { clear_(); }

void MP2Device::clear_() noexcept {
    if (blas_)
        cublasDestroy(blas_);
    cudaFree(first_);
    cudaFree(second_);
    cudaFree(reduction_scratch_);
    cudaFree(channels_);
    cudaFree(packet_);
    cudaFree(batch_pointers_);
    if (h_status_)
        cudaFreeHost(h_status_);
    blas_ = nullptr;
    first_ = second_ = nullptr;
    reduction_scratch_ = channels_ = packet_ = nullptr;
    batch_pointers_ = nullptr;
    h_status_ = d_status_ = nullptr;
    reduction_bytes_ = 0;
    n_ = n_occ_ = frozen_ = 0;
}

void MP2Device::build(const SCFWorkspace& ws, int frozen, double os_scale,
                      double ss_scale, std::size_t budget, cuda::Frame& frame,
                      bool accumulate, cudaStream_t stream,
                      const UhfBeta* beta) {
    if (ws.n <= 0 || ws.n_occ < 0 || ws.n_occ > ws.n || frozen < 0
        || frozen > ws.n_occ || !ws.C || !ws.eig || !ws.ERI || !frame.scalars)
        throw std::invalid_argument(
            "cuda::scf::MP2: require device C/energies/ERI/Frame scalars and "
            "0 <= frozen <= n_occ <= n_AO");
    if (!std::isfinite(os_scale) || !std::isfinite(ss_scale))
        throw std::invalid_argument(
            "cuda::scf::MP2: spin scales must be finite");

    clear_();
    n_ = ws.n;
    n_occ_ = ws.n_occ;
    frozen_ = frozen;
    os_scale_ = os_scale;
    ss_scale_ = ss_scale;
    count_ = 0;
    // UMP2 has two antisymmetrized blocks and one rectangular direct block.
    // RMP2 computes both channels from a single spatial block.
    auto append = [&](const auto& left, const auto& right, bool same) {
        const int min_count = beta && same ? 2 : 1;
        if (left.n_occ - frozen_ < min_count || n_ - left.n_occ < min_count
            || right.n_occ - frozen_ < min_count
            || n_ - right.n_occ < min_count)
            return;
        blocks_[count_++] = {left.C,     right.C,     left.eig, right.eig,
                             left.n_occ, right.n_occ, same};
    };
    append(ws, ws, true);
    if (beta) {
        if (frozen || !beta->C || !beta->eig || beta->n_occ < 0
            || beta->n_occ > n_)
            throw std::invalid_argument("cuda::scf::MP2: require all-electron "
                                        "UHF with valid beta orbitals");
        append(*beta, *beta, true);
        append(ws, *beta, false);
    }
    restricted_ = !beta;
    std::size_t first_count = 0, second_count = 0;
    for (int k = 0; k < count_; ++k) {
        const auto& block = blocks_[k];
        const int nv = n_ - block.oi;
        const std::size_t n2 = multiply(n_, n_);
        first_count = multiply(n2, n_);
        second_count = std::max(second_count, multiply(n2, nv));
        if (first_count
            > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error(
                "cuda::scf::MP2: AO cube exceeds cuBLAS int dimensions");
        Terms terms(thrust::counting_iterator<int>(0), EnergyTerm{});
        std::size_t bytes = 0;
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
            nullptr, bytes, terms, static_cast<Channels*>(nullptr),
            nv * (block.oj - frozen_) * (n_ - block.oj), AddChannels{},
            Channels{}, stream));
        reduction_bytes_ = std::max(reduction_bytes_, bytes);
    }
    const std::size_t first_bytes = multiply(first_count, sizeof(double));
    const std::size_t second_bytes = multiply(second_count, sizeof(double));
    const std::size_t pointer_bytes =
        first_count ? multiply(multiply(n_, 3 * count_), sizeof(double*)) : 0;
    // Pointer arrays are bounded by the already-checked n^3 int dimension.
    const std::size_t fixed_bytes =
        sizeof(Packet) + sizeof(Channels) + sizeof(unsigned) + pointer_bytes;
    // Use subtraction to enforce the budget without overflowing an addition.
    if (fixed_bytes > budget || reduction_bytes_ > budget - fixed_bytes
        || first_bytes > budget - fixed_bytes - reduction_bytes_
        || second_bytes > budget - fixed_bytes - reduction_bytes_ - first_bytes)
        throw std::length_error("cuda::scf::MP2: occupied-tiled scratch "
                                "exceeds workspace_budget_bytes");
    const std::size_t required =
        fixed_bytes + reduction_bytes_ + first_bytes + second_bytes;
    std::size_t free_bytes = 0, total_bytes = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (required > free_bytes - free_bytes / 5)
        throw std::length_error(
            "cuda::scf::MP2: insufficient free device memory for scratch");

    try {
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packet_, sizeof(Packet)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&channels_, sizeof(Channels)));
        ATV_CUDA_CHECK(
            cudaHostAlloc(&h_status_, sizeof(unsigned), cudaHostAllocMapped));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&d_status_, h_status_, 0));
        *h_status_ = 4u; // Pending: no scientific payload may be read yet.
        if (first_bytes) {
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&first_, first_bytes));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&second_, second_bytes));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&reduction_scratch_,
                                                    reduction_bytes_));
            ATV_CUDA_CHECK(
                ATV::cuda::device_malloc(&batch_pointers_, pointer_bytes));
            check_blas(cublasCreate(&blas_));
            check_blas(cublasSetStream(blas_, stream));
            check_blas(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_HOST));
            for (int k = 0; k < count_; ++k) {
                const auto& spin = blocks_[k];
                auto* bytes = static_cast<unsigned char*>(batch_pointers_)
                              + k * 3 * n_ * sizeof(double*);
                auto* left = reinterpret_cast<const double**>(bytes);
                auto* coeff = reinterpret_cast<const double**>(
                    bytes + n_ * sizeof(double*));
                auto* output = reinterpret_cast<double**>(
                    bytes + 2 * n_ * sizeof(double*));
                constexpr int block = 128;
                initialize_batches<<<(n_ + block - 1) / block, block, 0,
                                     stream>>>(
                    left, coeff, output, second_, first_,
                    spin.cj + static_cast<std::size_t>(frozen_) * n_, n_,
                    n_ - spin.oi, spin.oj - frozen_);
            }
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        initialize_packet<<<1, 1, 0, stream>>>(static_cast<Packet*>(packet_),
                                               frame.scalars, accumulate);
        ATV_CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        clear_();
        throw;
    }
}

void MP2Device::evaluate(const SCFWorkspace& ws, cuda::Frame& frame,
                         cudaStream_t stream) {
    if (!packet_ || ws.n != n_ || ws.n_occ != n_occ_)
        throw std::logic_error(
            "cuda::scf::MP2: correlation workspace not prepared");

    const int n2 = first_ ? n_ * n_ : 0;
    const int n3 = first_ ? n2 * n_ : 0;
    const double one = 1.0, zero = 0.0;
    for (int k = 0; k < count_; ++k) {
        const auto& spin = blocks_[k];
        const int nv = n_ - spin.oi, no = spin.oj - frozen_, nb = n_ - spin.oj;
        for (int i = frozen_; i < spin.oi; ++i) {
            // ERI is column-major [mu,nu,lambda,sigma]. Contract mu with C_i
            // without transposing the n^4 AO tensor: first[nu,lambda,sigma].
            check_blas(cublasDgemv(blas_, CUBLAS_OP_T, n_, n3, &one, ws.ERI, n_,
                                   spin.ci + static_cast<std::size_t>(i) * n_,
                                   1, &zero, first_, 1));
            // second[a,lambda,sigma] = Cv^T * first[nu,lambda,sigma].
            const double* cv = spin.ci + static_cast<std::size_t>(spin.oi) * n_;
            check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, nv, n2, n_,
                                   &one, cv, n_, first_, n_, &zero, second_,
                                   nv));
            // first[a,j,sigma]. Each sigma slab shares the occupied C block.
            auto* bytes = static_cast<unsigned char*>(batch_pointers_)
                          + k * 3 * n_ * sizeof(double*);
            const auto* left = reinterpret_cast<const double* const*>(bytes);
            const auto* coeff = reinterpret_cast<const double* const*>(
                bytes + n_ * sizeof(double*));
            auto* output =
                reinterpret_cast<double**>(bytes + 2 * n_ * sizeof(double*));
            check_blas(cublasDgemmBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, nv,
                                          no, n_, &one, left, nv, coeff, n_,
                                          &zero, output, nv, n_));
            // second[a,j,b], the only MO block materialized for this i tile.
            check_blas(cublasDgemm(
                blas_, CUBLAS_OP_N, CUBLAS_OP_N, nv * no, nb, n_, &one, first_,
                nv * no, spin.cj + spin.oj * n_, n_, &zero, second_, nv * no));
            Terms terms(thrust::counting_iterator<int>(0),
                        EnergyTerm{second_, spin.ei, spin.ej, spin.oj,
                                   restricted_, spin.same_spin, i, spin.oi,
                                   frozen_, no, nv});
            ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
                reduction_scratch_, reduction_bytes_, terms,
                static_cast<Channels*>(channels_), nv * no * nb, AddChannels{},
                Channels{}, stream));
            accumulate_channels<<<1, 1, 0, stream>>>(
                static_cast<Packet*>(packet_),
                static_cast<Channels*>(channels_));
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    publish_energy<<<1, 1, 0, stream>>>(static_cast<Packet*>(packet_),
                                        frame.scalars, os_scale_, ss_scale_,
                                        d_status_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void MP2Device::validate(cudaStream_t stream) const {
    if (!packet_ || !h_status_)
        throw std::logic_error("cuda::scf::MP2: no prepared result storage");
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (*h_status_)
        throw std::invalid_argument("cuda::scf::MP2: non-negative/non-finite "
                                    "orbital denominator or non-finite result");
}

cpu::scf::MP2Result MP2Device::result(cudaStream_t stream,
                                      double& reference_energy) {
    validate(stream);
    Packet host{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&host, packet_, sizeof(host),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    reference_energy = host.reference;
    return {host.correlation, host.total,       false,
            frozen_,          host.channels.os, host.channels.ss};
}

} // namespace ATV::cuda::scf::internal

namespace ATV::cuda::scf {

MP2::MP2(RHF& mf, std::size_t budget)
    : workspace_budget_bytes(budget), mf_(&mf) {}

MP2::MP2(UHF& mf, std::size_t budget)
    : workspace_budget_bytes(budget), uhf_(&mf) {}

MP2::~MP2() = default;

MP2::MP2(MP2&& other) noexcept
    : frozen(other.frozen), os_scale(other.os_scale), ss_scale(other.ss_scale),
      workspace_budget_bytes(other.workspace_budget_bytes), uhf_(other.uhf_),
      mf_(other.mf_), device_(std::move(other.device_)),
      result_(other.result_) {
    other.uhf_ = nullptr;
    other.mf_ = nullptr;
}

int MP2::default_budget() const {
    return uhf_ ? uhf_->max_iter : (mf_ ? mf_->max_iter : 0);
}

void MP2::build_on(cuda::Context& ctx, cuda::Frame& frame) {
    if (uhf_)
        throw std::invalid_argument(
            "cuda::scf::MP2: UMP2 requires standalone run(frame)");
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->build_on(ctx, frame);
}

void MP2::destroy_on(cuda::Context& ctx, cuda::Frame& frame) {
    device_.reset();
    if (mf_)
        mf_->destroy_on(ctx, frame);
}

int MP2::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, int budget) {
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->energy_available_ = false;
    if (ctx.exec.forces_requested)
        throw std::invalid_argument(
            "cuda::scf::MP2: nuclear forces are not implemented; mount in an "
            "energy-only phase");
    try {
        return mf_->drive_loop_(ctx, frame, budget, false, false, this, true);
    } catch (...) {
        device_.reset();
        throw;
    }
}

void MP2::prepare_device_(const SCFWorkspace& ws, cuda::Context& ctx,
                          cuda::Frame& frame, bool accumulate) {
    device_ = std::make_unique<internal::MP2Device>();
    device_->build(ws, frozen, os_scale, ss_scale, workspace_budget_bytes,
                   frame, accumulate, static_cast<cudaStream_t>(ctx.stream));
}

void MP2::evaluate_device_(const SCFWorkspace& ws, cuda::Context& ctx,
                           cuda::Frame& frame, bool retrieve) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    device_->evaluate(ws, frame, stream);
    if (!retrieve) {
        // A nested evaluator publishes only to the parent's device Frame.
        // Check the control flag, never read a physical result mirror.
        device_->validate(stream);
        device_.reset();
    }
}

double MP2::retrieve_result_(cuda::Context& ctx) {
    double reference = 0.0;
    const auto candidate =
        device_->result(static_cast<cudaStream_t>(ctx.stream), reference);
    result_ = candidate;
    device_.reset();
    return reference;
}

cpu::scf::MP2Result MP2::solve_(cpu::Frame& frame, bool write,
                                const cpu::scf::SCFInitialGuess* guess) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return solve_(native, write, guess);
        });
    if (uhf_) {
        uhf_->solve_(frame, this, guess);
        return result_;
    }
    if (guess)
        throw std::invalid_argument("cuda::scf::MP2: spin guess requires UHF");
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->energy_available_ = false;
    mf_->cache_host_types(frame);
    try {
        mf_->setup_pass(frame);
        auto& ctx = mf_->backend_->context();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        mf_->drive_loop_(ctx, mf_->backend_->frame(), mf_->max_iter, false,
                         true, this, false);
        if (write)
            mf_->teardown_pass(frame, false);
        else
            mf_->release_backend_();
    } catch (...) {
        const auto failure = std::current_exception();
        mf_->energy_available_ = false;
        device_.reset();
        try {
            mf_->release_backend_();
        } catch (...) {
            // Preserve the numerical/setup failure if cleanup also fails.
        }
        std::rethrow_exception(failure);
    }
    return result_;
}

cpu::scf::MP2Result MP2::run(cpu::Frame& frame) { return solve_(frame, true); }

cpu::scf::MP2Result MP2::run(cpu::Frame& frame,
                             const cpu::scf::SCFInitialGuess* guess) {
    return solve_(frame, true, guess);
}

cpu::scf::MP2Result MP2::run(const cpu::Frame& frame) {
    cpu::Frame scratch(frame);
    return solve_(scratch, false);
}

} // namespace ATV::cuda::scf

#endif // ATV_HAS_HF
