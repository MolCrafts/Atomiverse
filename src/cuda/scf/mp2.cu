#include "atomiverse/cpu/scf/internal/correlation_controls.h"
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
#include <utility>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/mp2_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include <algorithm>

namespace ATV::cuda::scf::internal
{
namespace
{

struct Channels
{
    double os;
    double ss;
    unsigned invalid;
};

struct Packet
{
    Channels channels;
    double prior_ev;
    double reference;
    double correlation;
    double total;
};

struct AddChannels
{
    __host__ __device__ Channels operator()(Channels a, Channels b) const
    {
        return {a.os + b.os, a.ss + b.ss, a.invalid | b.invalid};
    }
};

// SIMT: CUB owns thread/warp/block/grid reduction. Each mapped lane computes
// one (i,a,j,b) term from the contiguous i-fast tile; no contribution tensor is
// stored. Energies and products stay FP64. The exchanged integral is a tile
// transpose read; no second ovov array or global atomic is needed.
struct EnergyTerm
{
    const double* tile;
    const double *ei, *ej;
    int oj;
    bool restricted;
    bool same_spin;
    int start, width;
    int n_occ;
    int first_occ;
    int n_active;
    int n_vir;

    __host__ __device__ Channels operator()(int index) const
    {
        const int lane = index % width;
        const int i = start + lane;
        const int ajb = index / width;
        const int a = ajb % n_vir;
        const int jb = ajb / n_vir;
        const int j = jb % n_active;
        const int b = jb / n_active;
        const double direct = tile[index];
        const double denom = ei[i] + ej[first_occ + j] - ei[n_occ + a] - ej[oj + b];
        if (!(denom < 0.0) || !isfinite(denom) || !isfinite(direct))
            return {0.0, 0.0, 1};
        if (!same_spin)
            return {direct * direct / denom, 0.0, 0};
        const double exchange = tile[lane + width * (b + n_vir * (j + n_active * a))];
        if (!isfinite(exchange))
            return {0.0, 0.0, 1};
        if (!restricted)
        {
            const double diff = direct - exchange;
            return {0.0, 0.25 * diff * diff / denom, 0};
        }
        const double os = direct * direct / denom;
        return {os, os - direct * exchange / denom, 0};
    }
};

using Terms = thrust::transform_iterator<EnergyTerm, thrust::counting_iterator<int>>;

// These kernels have only O(1) scalar work, hence one thread. All O(N^5)
// transform/reduction work is cooperative cuBLAS/CUB work, not a serial kernel.
__global__ void initialize_packet(Packet* packet, const SystemScalars* scalars, bool accumulate)
{
    *packet = Packet{};
    packet->prior_ev = accumulate ? scalars->energy : 0.0;
}

__global__ void accumulate_channels(Packet* packet, const Channels* channels)
{
    packet->channels = AddChannels{}(packet->channels, *channels);
}

__global__ void publish_energy(Packet* packet, SystemScalars* scalars, double os_scale, double ss_scale,
                               unsigned* status)
{
    packet->reference = scalars->energy / units::kHartreeInEv;
    packet->correlation = os_scale * packet->channels.os + ss_scale * packet->channels.ss;
    packet->total = packet->reference + packet->correlation;
    if (!isfinite(packet->reference) || !isfinite(packet->correlation) || !isfinite(packet->total))
        packet->channels.invalid |= 2;
    if (!packet->channels.invalid)
        scalars->energy = packet->prior_ev + packet->total * units::kHartreeInEv;
    // Keep the error of an earlier solve until `validate` reads it.
    *status |= packet->channels.invalid;
}

std::size_t multiply(std::size_t a, std::size_t b)
{
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::length_error("cuda::scf::MP2: workspace size overflow");
    return a * b;
}

void check_blas(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuda::scf::MP2: cuBLAS failed (status " + std::to_string(static_cast<int>(status)) +
                                 ")");
    }
}

} // namespace

MP2Device::~MP2Device() { clear_(); }

void MP2Device::clear_() noexcept
{
    if (blas_)
        cublasDestroy(blas_);
    cudaFree(first_);
    cudaFree(second_);
    cudaFree(reduction_scratch_);
    cudaFree(channels_);
    cudaFree(packet_);
    if (h_status_)
        cudaFreeHost(h_status_);
    blas_ = nullptr;
    first_ = second_ = nullptr;
    reduction_scratch_ = channels_ = packet_ = nullptr;
    tile_width_ = 0;
    h_status_ = d_status_ = nullptr;
    reduction_bytes_ = 0;
    n_ = n_occ_ = frozen_ = 0;
}

void MP2Device::build(const SCFWorkspace& ws, int frozen, double os_scale, double ss_scale, std::size_t budget,
                      cuda::Frame& frame, cudaStream_t stream, const UhfBeta* beta)
{
    if (ws.n <= 0 || ws.n_occ < 0 || ws.n_occ > ws.n || frozen < 0 || frozen > ws.n_occ || !ws.C || !ws.eig ||
        !ws.ERI || !frame.scalars)
    {
        throw std::invalid_argument("cuda::scf::MP2: require device C/energies/ERI/Frame scalars and "
                                    "0 <= frozen <= n_occ <= n_AO");
    }
    if (!std::isfinite(os_scale) || !std::isfinite(ss_scale))
        throw std::invalid_argument("cuda::scf::MP2: spin scales must be finite");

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
        if (left.n_occ - frozen_ < min_count || n_ - left.n_occ < min_count || right.n_occ - frozen_ < min_count ||
            n_ - right.n_occ < min_count)
            return;
        blocks_[count_++] = {left.C, right.C, left.eig, right.eig, left.n_occ, right.n_occ, same};
    };
    append(ws, ws, true);
    if (beta)
    {
        if (frozen || !beta->C || !beta->eig || beta->n_occ < 0 || beta->n_occ > n_)
        {
            throw std::invalid_argument("cuda::scf::MP2: require all-electron "
                                        "UHF with valid beta orbitals");
        }
        append(ws, *beta, false);
        append(*beta, *beta, true);
    }
    restricted_ = (beta == nullptr);
    const std::size_t n2 = count_ ? multiply(n_, n_) : 0;
    const std::size_t first_count = multiply(n2, n_);
    if (first_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::length_error("cuda::scf::MP2: AO cube exceeds cuBLAS int dimensions");
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto limit = std::min(budget, free_bytes - free_bytes / 5);
    constexpr auto fixed = sizeof(Packet) + sizeof(Channels) + sizeof(unsigned);
    if (limit < fixed)
        throw std::length_error("cuda::scf::MP2: insufficient scratch budget");
    std::size_t second_count = 0;
    for (int k = 0; k < count_; ++k)
    {
        tile_width_ = std::max(tile_width_, blocks_[k].oi - frozen_);
        second_count = std::max(second_count, multiply(n2, n_ - blocks_[k].oi));
    }
    std::size_t first_bytes = 0;
    std::size_t second_bytes = 0;
    if (count_)
    {
        // Bounding B*N^3 also bounds all BLAS strides and CUB term counts.
        const auto per_column = multiply(first_count + second_count, sizeof(double));
        tile_width_ = static_cast<int>(
            std::min<std::size_t>({static_cast<std::size_t>(tile_width_), std::numeric_limits<int>::max() / first_count,
                                   (limit - fixed) / per_column}));
        Terms terms(thrust::counting_iterator<int>(0), EnergyTerm{});
        while (tile_width_)
        {
            reduction_bytes_ = 0;
            for (int k = 0; k < count_; ++k)
            {
                const auto& block = blocks_[k];
                const int active = block.oi - frozen_;
                const int terms_per_i = (n_ - block.oi) * (block.oj - frozen_) * (n_ - block.oj);
                for (int width : {std::min(active, tile_width_), active % tile_width_})
                {
                    if (!width)
                        continue;
                    std::size_t bytes = 0;
                    ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(nullptr, bytes, terms, static_cast<Channels*>(nullptr),
                                                             width * terms_per_i, AddChannels{}, Channels{}, stream));
                    reduction_bytes_ = std::max(reduction_bytes_, bytes);
                }
            }
            if (reduction_bytes_ <= limit - fixed - tile_width_ * per_column)
                break;
            --tile_width_;
        }
        if (!tile_width_)
        {
            throw std::length_error("cuda::scf::MP2: occupied-tiled scratch exceeds "
                                    "workspace_budget_bytes or available memory");
        }
        first_bytes = multiply(first_count * tile_width_, sizeof(double));
        second_bytes = multiply(second_count * tile_width_, sizeof(double));
    }

    try
    {
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&packet_, sizeof(Packet)));
        ATV_CUDA_CHECK(ATV::cuda::device_malloc(&channels_, sizeof(Channels)));
        ATV_CUDA_CHECK(cudaHostAlloc(&h_status_, sizeof(unsigned), cudaHostAllocMapped));
        ATV_CUDA_CHECK(cudaHostGetDevicePointer(&d_status_, h_status_, 0));
        *h_status_ = 0u;
        if (first_bytes)
        {
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&first_, first_bytes));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&second_, second_bytes));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&reduction_scratch_, reduction_bytes_));
            check_blas(cublasCreate(&blas_));
            check_blas(cublasSetStream(blas_, stream));
            check_blas(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_HOST));
        }
    }
    catch (...)
    {
        clear_();
        throw;
    }
}

void MP2Device::begin(const cuda::Frame& frame, bool accumulate, cudaStream_t stream)
{
    initialize_packet<<<1, 1, 0, stream>>>(static_cast<Packet*>(packet_), frame.scalars, accumulate);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void MP2Device::evaluate(const SCFWorkspace& ws, cuda::Frame& frame, cudaStream_t stream)
{
    if (!packet_ || ws.n != n_ || ws.n_occ != n_occ_)
        throw std::logic_error("cuda::scf::MP2: correlation workspace not prepared");

    const int n2 = first_ ? n_ * n_ : 0;
    const int n3 = first_ ? n2 * n_ : 0;
    const double one = 1.0;
    const double zero = 0.0;
    for (int k = 0; k < count_;)
    {
        const auto& left = blocks_[k];
        int end = k + 1;
        while (end < count_ && blocks_[end].ci == left.ci && blocks_[end].oi == left.oi)
            ++end;
        const int nv = n_ - left.oi;
        for (int i = frozen_; i < left.oi; i += tile_width_)
        {
            const int width = std::min(tile_width_, left.oi - i);
            const int rows = width * nv;
            // C_i^T * ERI -> [i,nu,lambda,sigma]. Each AO pair then
            // multiplies by the same virtual columns (zero read stride).
            check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, width, n3, n_, &one, left.ci + i * n_, n_, ws.ERI,
                                   n_, &zero, first_, width));
            check_blas(cublasDgemmStridedBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, width, nv, n_, &one, first_, width,
                                                 width * n_, left.ci + left.oi * n_, n_, 0, &zero, second_, width, rows,
                                                 n2));
            for (int t = k; t < end; ++t)
            {
                const auto& spin = blocks_[t];
                const int no = spin.oj - frozen_;
                const int nb = n_ - spin.oj;
                // Keep second_[i,a,lambda,sigma] for both right spins.
                // [i,a,j,sigma] and [i,a,j,b] fit together in first_
                // because no*(N+nb) <= (N-nb)*(N+nb) <= N^2.
                const int slab = rows * no;
                double* tile = first_ + slab * n_;
                check_blas(cublasDgemmStridedBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, rows, no, n_, &one, second_, rows,
                                                     rows * n_, spin.cj + frozen_ * n_, n_, 0, &zero, first_, rows,
                                                     slab, n_));
                check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, slab, nb, n_, &one, first_, slab,
                                       spin.cj + spin.oj * n_, n_, &zero, tile, slab));
                Terms terms(thrust::counting_iterator<int>(0),
                            EnergyTerm{tile, spin.ei, spin.ej, spin.oj, restricted_, spin.same_spin, i, width, spin.oi,
                                       frozen_, no, nv});
                auto bytes = reduction_bytes_;
                ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(reduction_scratch_, bytes, terms,
                                                         static_cast<Channels*>(channels_), slab * nb, AddChannels{},
                                                         Channels{}, stream));
                accumulate_channels<<<1, 1, 0, stream>>>(static_cast<Packet*>(packet_),
                                                         static_cast<Channels*>(channels_));
                ATV_CUDA_CHECK(cudaGetLastError());
            }
        }
        k = end;
    }
    publish_energy<<<1, 1, 0, stream>>>(static_cast<Packet*>(packet_), frame.scalars, os_scale_, ss_scale_, d_status_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void MP2Device::validate(cudaStream_t stream) const
{
    if (!packet_ || !h_status_)
        throw std::logic_error("cuda::scf::MP2: no prepared result storage");
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (std::exchange(*h_status_, 0u))
    {
        throw std::invalid_argument("cuda::scf::MP2: non-negative/non-finite "
                                    "orbital denominator or non-finite result");
    }
}

cpu::scf::MP2Result MP2Device::result(cudaStream_t stream, double& reference_energy)
{
    validate(stream);
    Packet host{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&host, packet_, sizeof(host), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    reference_energy = host.reference;
    return {host.correlation, host.total, false, frozen_, host.channels.os, host.channels.ss};
}

} // namespace ATV::cuda::scf::internal

namespace ATV::cuda::scf
{

MP2::MP2(RHF& mf, std::size_t workspace_budget_bytes) : workspace_budget_bytes_(workspace_budget_bytes), mf_(&mf) {}

MP2::MP2(UHF& mf, std::size_t workspace_budget_bytes) : workspace_budget_bytes_(workspace_budget_bytes), uhf_(&mf) {}

MP2::~MP2() = default;

MP2::MP2(MP2&& other) noexcept
    : frozen_(other.frozen_), os_scale_(other.os_scale_), ss_scale_(other.ss_scale_),
      workspace_budget_bytes_(other.workspace_budget_bytes_), uhf_(other.uhf_), mf_(other.mf_),
      device_(std::move(other.device_)), result_(other.result_)
{
    other.uhf_ = nullptr;
    other.mf_ = nullptr;
}

// A nested solve keeps its scratch, sized and filled for the old parameters.
void MP2::set_frozen(int frozen)
{
    cpu::scf::internal::check_frozen("MP2", frozen);
    frozen_ = frozen;
    device_.reset();
}

void MP2::set_spin_scaling(double opposite, double same)
{
    cpu::scf::internal::check_spin_scaling("MP2", opposite, same);
    os_scale_ = opposite;
    ss_scale_ = same;
    device_.reset();
}

int MP2::default_budget() const { return uhf_ ? uhf_->max_iter() : (mf_ ? mf_->max_iter() : 0); }

void MP2::build_on(cuda::Context& ctx, cuda::Frame& frame)
{
    if (uhf_)
        throw std::invalid_argument("cuda::scf::MP2: UMP2 requires standalone calc_energy(frame)");
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->build_on(ctx, frame);
    prepare_device_(mf_->workspace(), ctx, frame, true);
}

void MP2::destroy_on(cuda::Context& ctx, cuda::Frame& frame)
{
    device_.reset();
    if (mf_)
        mf_->destroy_on(ctx, frame);
}

int MP2::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, int budget)
{
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->energy_available_ = false;
    if (ctx.exec.forces_requested)
    {
        throw std::invalid_argument("cuda::scf::MP2: nuclear forces are not implemented; mount in an "
                                    "energy-only phase");
    }
    try
    {
        return mf_->drive_loop_(ctx, frame, budget, false, false, this, true);
    }
    catch (...)
    {
        device_.reset();
        throw;
    }
}

void MP2::prepare_device_(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& frame, bool accumulate)
{
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    // A nested solve keeps the scratch next to the workspace of its RHF.
    if (!device_)
    {
        auto device = std::make_unique<internal::MP2Device>();
        device->build(ws, frozen_, os_scale_, ss_scale_, workspace_budget_bytes_, frame, stream);
        device_ = std::move(device);
    }
    device_->begin(frame, accumulate, stream);
}

void MP2::evaluate_device_(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& frame, bool /*unused*/)
{
    // A nested evaluator publishes only to the parent's device Frame, and
    // `retrieve_nested` reports an invalid result at the end of the run.
    device_->evaluate(ws, frame, static_cast<cudaStream_t>(ctx.stream));
}

void MP2::retrieve_nested(cuda::Context& ctx)
{
    if (device_)
        device_->validate(static_cast<cudaStream_t>(ctx.stream));
}

double MP2::retrieve_result_(cuda::Context& ctx)
{
    double reference = 0.0;
    const auto candidate = device_->result(static_cast<cudaStream_t>(ctx.stream), reference);
    result_ = candidate;
    device_.reset();
    return reference;
}

cpu::scf::MP2Result MP2::solve_(cpu::Frame& frame, bool write, const cpu::scf::SCFInitialGuess* guess)
{
    if (units::needs_conversion(frame, "electronic"))
    {
        return units::evaluate_in(frame, "electronic",
                                  [&](cpu::Frame& native) { return solve_(native, write, guess); });
    }
    if (uhf_)
    {
        uhf_->solve_(frame, this, guess);
        return result_;
    }
    if (guess)
        throw std::invalid_argument("cuda::scf::MP2: spin guess requires UHF");
    if (!mf_)
        throw std::logic_error("cuda::scf::MP2: moved-from reference");
    mf_->energy_available_ = false;
    device_.reset();
    mf_->cache_host_types(frame);
    try
    {
        mf_->setup_pass(frame);
        auto& ctx = mf_->backend_->context();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        mf_->drive_loop_(ctx, mf_->backend_->frame(), mf_->max_iter(), false, true, this, false);
        if (write)
        {
            mf_->teardown_pass(frame, false);
        }
        else
        {
            mf_->release_backend_();
        }
    }
    catch (...)
    {
        const auto failure = std::current_exception();
        mf_->energy_available_ = false;
        device_.reset();
        try
        {
            mf_->release_backend_();
        }
        catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
        {
        }
        std::rethrow_exception(failure);
    }
    return result_;
}

cpu::scf::MP2Result MP2::calc_energy(cpu::Frame& frame) { return solve_(frame, true); }

cpu::scf::MP2Result MP2::calc_energy(cpu::Frame& frame, const cpu::scf::SCFInitialGuess* guess)
{
    return solve_(frame, true, guess);
}

cpu::scf::MP2Result MP2::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame scratch(frame);
    return solve_(scratch, false);
}

} // namespace ATV::cuda::scf

#endif // ATV_HAS_HF
