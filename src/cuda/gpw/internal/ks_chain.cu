/// @file cuda/gpw/internal/ks_chain.cu
/// @brief Composed device KS stage: collocate → Poisson → XC → V_eff → integrate.
///
/// All scientific loops are device kernels. Host only owns the plan/workspace
/// object and D2H of energy scalars at the end of `run`. Restricted/collinear GGA
/// reuses shared `cuda::xc` point laws and `SpectralFftDevice` (CPU
/// `gradient` / `divergence` conventions). Multigrid path reuses
/// `MultigridTransferDevice` (CPU `prolong_fft` / `restrict_fft`).

#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/gpw/internal/ks_chain.cuh"
#include "atomiverse/electronic/gpw_pbe_spin_density.h"

#if defined(ATV_HAS_PW)
#include "atomiverse/cuda/xc/xc_pbe.cuh"
#endif

#include "atomiverse/cuda/gpw/internal/gpw_forces.cuh"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <climits>
#include <stdexcept>
#include <string>

namespace ATV {
namespace cuda {
namespace gpw {
namespace internal {

namespace {

constexpr int kBlock = 256;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("cuda::gpw KsChainDevice: ") + what
                                 + " failed (" + cudaGetErrorString(e) + ")");
}

// Publish a complete buffer set only after every allocation succeeds. Retrying
// a first UKS/GGA launch after allocation failure must not see partial state.
template <std::size_t N>
std::array<double*, N> allocate_fields(std::size_t bytes) {
    std::array<double*, N> fields{};
    try {
        for (auto& field : fields)
            check_cuda(ATV::cuda::device_malloc(&field, bytes),
                       "allocate spin fields");
    } catch (...) {
        for (auto* field : fields)
            cudaFree(field);
        throw;
    }
    return fields;
}

/// @brief n[i] = rho[i] − n_ion[i]  (n_ion null ⇒ n = rho).
__global__ void n_tot_kernel(const double* __restrict__ rho,
                             const double* __restrict__ n_ion,
                             double* __restrict__ n, long nr,
                             double* __restrict__ pbe_density = nullptr) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    if (i >= nr)
        return;
    const double ion = (n_ion != nullptr) ? n_ion[i] : 0.0;
    n[i] = rho[i] - ion;
    if (pbe_density) {
        double alpha = 0.5 * rho[i], beta = alpha;
        electronic::prepare_gpw_pbe_spin_density(alpha, beta);
        pbe_density[i] = alpha + beta;
    }
}

/// @brief veff = v_es + vxc [+ v_loc]; optional local e_loc = Σ ρ V_loc (unscaled).
__global__ void assemble_veff_kernel(const double* __restrict__ v_es,
                                     const double* __restrict__ vxc,
                                     const double* __restrict__ v_loc,
                                     const double* __restrict__ rho,
                                     double* __restrict__ veff,
                                     double* __restrict__ e_loc_acc, long nr) {
    __shared__ double s[kBlock];
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    double loc = 0.0;
    if (i < nr) {
        const double vloc = (v_loc != nullptr) ? v_loc[i] : 0.0;
        veff[i] = v_es[i] + vxc[i] + vloc;
        if (v_loc != nullptr)
            loc = rho[i] * vloc;
    }
    if (e_loc_acc != nullptr) {
        s[threadIdx.x] = loc;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (static_cast<int>(threadIdx.x) < stride)
                s[threadIdx.x] += s[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            atomicAdd(e_loc_acc, s[0]);
    }
}

/// @brief Dual V_eff^σ = V_es + V_xc^σ [+ V_loc]; e_loc from total ρ = ρ_α+ρ_β.
__global__ void assemble_veff_uks_kernel(
    const double* __restrict__ v_es, const double* __restrict__ vxc_a,
    const double* __restrict__ vxc_b, const double* __restrict__ v_loc,
    const double* __restrict__ rho_a, const double* __restrict__ rho_b,
    double* __restrict__ veff_a, double* __restrict__ veff_b,
    double* __restrict__ e_loc_acc, long nr) {
    __shared__ double s[kBlock];
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    double loc = 0.0;
    if (i < nr) {
        const double vloc = (v_loc != nullptr) ? v_loc[i] : 0.0;
        const double ves = v_es[i] + vloc;
        veff_a[i] = ves + vxc_a[i];
        veff_b[i] = ves + vxc_b[i];
        if (v_loc != nullptr)
            loc = (rho_a[i] + rho_b[i]) * vloc;
    }
    if (e_loc_acc != nullptr) {
        s[threadIdx.x] = loc;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (static_cast<int>(threadIdx.x) < stride)
                s[threadIdx.x] += s[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            atomicAdd(e_loc_acc, s[0]);
    }
}

// Keep the signed physical charge for Poisson. For PBE, the effective-potential
// buffers can hold the XC inputs until the final potential assembly.
template <bool PreparePbe>
__global__ void sum_spin_fields(const double* a, const double* b, double* total,
                                double* xc_a, double* xc_b, long nr) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;
    double alpha = a[i], beta = b[i];
    total[i] = alpha + beta;
    if constexpr (PreparePbe) {
        electronic::prepare_gpw_pbe_spin_density(alpha, beta);
        xc_a[i] = alpha;
        xc_b[i] = beta;
    }
}

/// @brief vxc[i] -= div[i]  (GGA: local v_ρ minus spectral ∇·flux).
__global__ void vxc_sub_div_kernel(double* __restrict__ vxc,
                                   const double* __restrict__ div, long nr) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x
                   + static_cast<long>(threadIdx.x);
    if (i < nr)
        vxc[i] -= div[i];
}

__global__ void scale_scalar_kernel(double* x, double factor) { *x *= factor; }

GpwGridDesc to_poisson_grid(const CollocateGridDesc& c) {
    GpwGridDesc g;
    for (int d = 0; d < 3; ++d) {
        g.n[d] = c.n[d];
        g.L[d] = c.L[d];
    }
    return g;
}

// A warp shares a compact point. Lanes contract distinct AO rows, with
// both spin channels reading the same coalesced basis values.
constexpr int spin_warps = kBlock / 32;
__global__ void spin_density(DeviceCbgView grid, int nb, const double* pa,
                             const double* pb, double* ra, double* rb) {
    using Reduce = cub::WarpReduce<double, 32>;
    __shared__ typename Reduce::TempStorage scratch[2][spin_warps];
    const int a = blockIdx.x * spin_warps + threadIdx.y;
    if (a >= grid.n_active)
        return;
    double alpha = 0, beta = 0;
    const auto end = grid.off[a + 1];
    for (auto i = grid.off[a] + threadIdx.x; i < end; i += 32) {
        const auto row = static_cast<std::size_t>(grid.fu[i]) * nb;
        double upper_a = 0, upper_b = 0;
        for (auto j = i + 1; j < end; ++j) {
            const auto uv = row + grid.fu[j];
            upper_a += pa[uv] * grid.fv[j];
            upper_b += pb[uv] * grid.fv[j];
        }
        const double chi = grid.fv[i];
        alpha += chi * (chi * pa[row + grid.fu[i]] + 2 * upper_a);
        beta += chi * (chi * pb[row + grid.fu[i]] + 2 * upper_b);
    }
    alpha = Reduce(scratch[0][threadIdx.y]).Sum(alpha);
    beta = Reduce(scratch[1][threadIdx.y]).Sum(beta);
    if (threadIdx.x == 0) {
        ra[grid.gidx[a]] = alpha;
        rb[grid.gidx[a]] = beta;
    }
}

// Each chunk has one slot per four AOs. A bit denotes a point where at
// least one of those AOs is present. Only intersecting slots form tiles.
constexpr int chunk = 512, width = 4;
struct SpinSupport {
    unsigned bits[chunk / 32];
};
struct SpinTile {
    int left, right;
    unsigned slices;
};

__global__ void index_spin_rows(DeviceCbgView grid, int groups,
                                SpinSupport* support, int* occupied,
                                const int* offsets, double* basis) {
    const int a = blockIdx.x * spin_warps + threadIdx.y;
    if (a >= grid.n_active)
        return;
    const int point = a % chunk;
    for (auto i = grid.off[a] + threadIdx.x; i < grid.off[a + 1]; i += 32) {
        const int u = grid.fu[i], slot = (a / chunk) * groups + u / width;
        if (basis) {
            const size_t row = size_t(offsets[slot]) * width + u % width;
            basis[row * chunk + point] = grid.fv[i];
        } else {
            atomicOr(&support[slot].bits[point / 32], 1u << (point % 32));
            atomicExch(occupied + slot, 1);
        }
    }
}

__global__ void index_spin_tiles(int groups, int slots,
                                 const SpinSupport* support,
                                 const int* occupied, int* counts,
                                 const int* offsets, SpinTile* tiles) {
    const int left = blockIdx.x * blockDim.x + threadIdx.x;
    if (left >= slots || !occupied[left])
        return;
    int count = 0;
    for (int right = left; right < (left / groups + 1) * groups; ++right) {
        if (!occupied[right])
            continue;
        unsigned slices = 0;
        for (int i = 0; i < chunk / 32; ++i)
            if (support[left].bits[i] & support[right].bits[i])
                slices |= 1u << i;
        if (!slices)
            continue;
        if (tiles)
            tiles[offsets[left] + count] = {left, right, slices};
        ++count;
    }
    if (!tiles)
        counts[left] = count;
}

// One warp per upper-triangle pair. Reduce both spins before combining
// chunks so contention scales with occupied chunks, not grid points.
__global__ void spin_integrate(DeviceCbgView grid, int nb, int groups,
                               const SpinTile* tiles, const int* offsets,
                               const double* basis, double weight,
                               const double* va, const double* vb,
                               double* alpha, double* beta) {
    using Reduce = cub::WarpReduce<double, 32>;
    __shared__ typename Reduce::TempStorage scratch[2][width * width];
    const SpinTile tile = tiles[blockIdx.x];
    const int pair = threadIdx.y, lane = threadIdx.x;
    const int u = tile.left % groups * width + pair / width;
    const int v = tile.right % groups * width + pair % width;
    if (u > v || v >= nb)
        return;
    const size_t x = size_t(offsets[tile.left]) * width + pair / width;
    const size_t y = size_t(offsets[tile.right]) * width + pair % width;
    const int first = tile.left / groups * chunk;
    double sa = 0, sb = 0;
    for (unsigned mask = tile.slices; mask; mask &= mask - 1) {
        const int point = (__ffs(mask) - 1) * 32 + lane;
        if (first + point >= grid.n_active)
            continue;
        const auto g = grid.gidx[first + point];
        const double product =
            basis[x * chunk + point] * basis[y * chunk + point];
        sa += va[g] * product;
        sb += vb[g] * product;
    }
    sa = Reduce(scratch[0][pair]).Sum(sa);
    sb = Reduce(scratch[1][pair]).Sum(sb);
    if (!lane) {
        const auto uv = size_t(u) * nb + v;
        atomicAdd(alpha + uv, weight * sa);
        atomicAdd(beta + uv, weight * sb);
    }
}

__global__ void spin_mirror(int nb, double* va, double* vb) {
    const auto uv = static_cast<std::size_t>(blockIdx.x) * kBlock + threadIdx.x;
    const auto u = uv / nb, v = uv % nb;
    if (u < v) {
        va[v * nb + u] = va[uv];
        vb[v * nb + u] = vb[uv];
    }
}

} // namespace

struct KsChainDevice::CompactSpin {
    int nb;
    cpu::xc::XCType xc;
    thrust::device_vector<long> gidx;
    thrust::device_vector<std::size_t> off;
    thrust::device_vector<int> fu;
    thrust::device_vector<double> fv;
    int groups;
    thrust::device_vector<int> offsets;
    thrust::device_vector<double> basis;
    thrust::device_vector<SpinTile> tiles;
};

void KsChainDevice::prepare_compact_uks(const cpu::gpw::CompactBasisGrid& grid,
                                        int nb, cpu::xc::XCType xc) {
    if (nb <= 0 || grid.npts != ntot_ || grid.gidx.size() > INT_MAX
        || grid.off.size() != grid.gidx.size() + 1
        || grid.fu.size() != grid.fv.size()
        || grid.off.back() != grid.fu.size())
        throw std::invalid_argument("invalid compact UKS grid");
    prepare_uks(xc);
    auto state = std::make_unique<CompactSpin>();
    state->nb = nb;
    state->xc = xc;
    state->gidx = grid.gidx;
    state->off = grid.off;
    state->fu = grid.fu;
    state->fv = grid.fv;
    state->groups = (nb - 1) / width + 1;
    if (!grid.fu.empty()) {
        const size_t n = grid.gidx.size();
        const size_t rows = ((n + chunk - 1) / chunk) * state->groups;
        if (rows >= INT_MAX || rows * (state->groups + 1ull) / 2 > INT_MAX)
            throw std::overflow_error("compact UKS tile index range");
        const int slots = static_cast<int>(rows);
        DeviceCbgView view{state->gidx.data().get(),
                           state->off.data().get(),
                           state->fu.data().get(),
                           state->fv.data().get(),
                           nullptr,
                           static_cast<int>(n),
                           ntot_};
        thrust::device_vector<SpinSupport> support(rows);
        thrust::device_vector<int> occupied(rows + 1), counts(rows + 1),
            starts(rows + 1);
        state->offsets.resize(rows + 1);
        const dim3 threads(32, spin_warps);
        const int blocks = (n - 1) / spin_warps + 1;
        index_spin_rows<<<blocks, threads, 0, stream_>>>(
            view, state->groups, support.data().get(), occupied.data().get(),
            nullptr, nullptr);
        check_cuda(cudaGetLastError(), "index spin support");
        auto index_tiles = [&](SpinTile* out) {
            index_spin_tiles<<<(slots - 1) / kBlock + 1, kBlock, 0, stream_>>>(
                state->groups, slots, support.data().get(),
                occupied.data().get(), counts.data().get(), starts.data().get(),
                out);
            check_cuda(cudaGetLastError(), "index spin tiles");
        };
        index_tiles(nullptr);
        size_t bytes = 0;
        check_cuda(cub::DeviceScan::ExclusiveSum(
                       nullptr, bytes, counts.data().get(), starts.data().get(),
                       slots + 1, stream_),
                   "spin scan storage");
        thrust::device_vector<unsigned char> scratch(bytes);
        auto scan = [&](const int* input, int* output, int& total) {
            check_cuda(cub::DeviceScan::ExclusiveSum(scratch.data().get(),
                                                     bytes, input, output,
                                                     slots + 1, stream_),
                       "spin scan");
            check_cuda(cudaMemcpyAsync(&total, output + slots, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_),
                       "spin index size");
        };
        int groups_used, tiles_used;
        scan(occupied.data().get(), state->offsets.data().get(), groups_used);
        scan(counts.data().get(), starts.data().get(), tiles_used);
        check_cuda(cudaStreamSynchronize(stream_), "size compact spin storage");
        state->basis.resize(size_t(groups_used) * width * chunk);
        state->tiles.resize(tiles_used);
        index_spin_rows<<<blocks, threads, 0, stream_>>>(
            view, state->groups, nullptr, nullptr, state->offsets.data().get(),
            state->basis.data().get());
        check_cuda(cudaGetLastError(), "pack spin basis");
        index_tiles(state->tiles.data().get());
        check_cuda(cudaStreamSynchronize(stream_), "finish spin index setup");
    }
    compact_ = std::move(state);
}

KsChainEnergies KsChainDevice::run_compact_uks(const double* pa,
                                               const double* pb,
                                               const double* ions,
                                               const double* local, double* va,
                                               double* vb) {
    if (!compact_)
        throw std::logic_error("compact UKS grid was not prepared");
    auto& s = *compact_;
    DeviceCbgView grid{s.gidx.data().get(),
                       s.off.data().get(),
                       s.fu.data().get(),
                       s.fv.data().get(),
                       nullptr,
                       static_cast<int>(s.gidx.size()),
                       ntot_};
    const auto bytes = ntot_ * sizeof(double);
    check_cuda(cudaMemsetAsync(d_rho_a_, 0, bytes, stream_),
               "zero alpha density");
    check_cuda(cudaMemsetAsync(d_rho_b_, 0, bytes, stream_),
               "zero beta density");
    if (grid.n_active) {
        spin_density<<<(grid.n_active - 1) / spin_warps + 1,
                       dim3(32, spin_warps), 0, stream_>>>(grid, s.nb, pa, pb,
                                                           d_rho_a_, d_rho_b_);
        check_cuda(cudaGetLastError(), "compact spin density");
    }
    build_uks_fields_(ions, local, s.xc);
    const auto matrix_bytes = sizeof(double) * s.nb * s.nb;
    check_cuda(cudaMemsetAsync(va, 0, matrix_bytes, stream_),
               "zero alpha potential");
    check_cuda(cudaMemsetAsync(vb, 0, matrix_bytes, stream_),
               "zero beta potential");
    if (!s.tiles.empty()) {
        spin_integrate<<<s.tiles.size(), dim3(32, width * width), 0, stream_>>>(
            grid, s.nb, s.groups, s.tiles.data().get(), s.offsets.data().get(),
            s.basis.data().get(), weight_, d_veff_, d_veff_b_, va, vb);
        check_cuda(cudaGetLastError(), "compact spin integration");
        spin_mirror<<<(matrix_bytes / sizeof(double) - 1) / kBlock + 1, kBlock,
                      0, stream_>>>(s.nb, va, vb);
        check_cuda(cudaGetLastError(), "compact spin mirror");
    }
    return read_uks_energies_(local != nullptr);
}

KsChainDevice::KsChainDevice(const CollocateGridDesc& coll, cudaStream_t stream)
    : coll_grid_(coll), poisson_grid_(to_poisson_grid(coll)),
      ntot_(coll.npts()), weight_(coll.weight()), stream_(stream),
      poisson_(poisson_grid_, stream), spectral_(poisson_grid_, stream) {
    if (ntot_ <= 0)
        throw std::runtime_error("cuda::gpw KsChainDevice: empty grid");
    const size_t bytes = static_cast<size_t>(ntot_) * sizeof(double);
    check_cuda(ATV::cuda::device_malloc(&d_rho_, bytes), "malloc rho");
    check_cuda(ATV::cuda::device_malloc(&d_n_tot_, bytes), "malloc n_tot");
    check_cuda(ATV::cuda::device_malloc(&d_v_es_, bytes), "malloc v_es");
    check_cuda(ATV::cuda::device_malloc(&d_vxc_, bytes), "malloc vxc");
    check_cuda(ATV::cuda::device_malloc(&d_exc_, bytes), "malloc exc");
    check_cuda(ATV::cuda::device_malloc(&d_veff_, bytes), "malloc veff");
    check_cuda(ATV::cuda::device_malloc(&d_e_xc_, sizeof(double)),
               "malloc e_xc");
    check_cuda(ATV::cuda::device_malloc(&d_e_loc_, sizeof(double)),
               "malloc e_loc");
    check_cuda(ATV::cuda::device_malloc(&d_gx_, bytes), "malloc gx");
    check_cuda(ATV::cuda::device_malloc(&d_gy_, bytes), "malloc gy");
    check_cuda(ATV::cuda::device_malloc(&d_gz_, bytes), "malloc gz");
    check_cuda(ATV::cuda::device_malloc(&d_div_, bytes), "malloc div");
}

KsChainDevice::~KsChainDevice() {
    cudaFree(d_rho_);
    cudaFree(d_n_tot_);
    cudaFree(d_v_es_);
    cudaFree(d_vxc_);
    cudaFree(d_exc_);
    cudaFree(d_veff_);
    cudaFree(d_e_xc_);
    cudaFree(d_e_loc_);
    cudaFree(d_gx_);
    cudaFree(d_gy_);
    cudaFree(d_gz_);
    cudaFree(d_div_);
    cudaFree(d_rho_a_);
    cudaFree(d_rho_b_);
    cudaFree(d_vxc_b_);
    cudaFree(d_veff_b_);
    cudaFree(d_gbx_);
    cudaFree(d_gby_);
    cudaFree(d_gbz_);
}

void KsChainDevice::prepare_uks(cpu::xc::XCType xc) {
    if (xc != cpu::xc::XCType::PADE && !cpu::xc::is_pbe_family(xc))
        throw std::invalid_argument(
            "cuda::gpw KsChainDevice::prepare_uks: unsupported XC type");
#if !defined(ATV_HAS_PW)
    if (cpu::xc::is_pbe_family(xc))
        throw std::runtime_error("cuda::gpw KsChainDevice: PBE-family spin XC "
                                 "requires ATV_BUILD_PW");
#endif

    const auto bytes = static_cast<std::size_t>(ntot_) * sizeof(double);
    if (!d_rho_a_) {
        const auto fields = allocate_fields<4>(bytes);
        d_rho_a_ = fields[0];
        d_rho_b_ = fields[1];
        d_vxc_b_ = fields[2];
        d_veff_b_ = fields[3];
    }
    if (cpu::xc::is_pbe_family(xc) && !d_gbx_) {
        const auto fields = allocate_fields<3>(bytes);
        d_gbx_ = fields[0];
        d_gby_ = fields[1];
        d_gbz_ = fields[2];
    }
}

void KsChainDevice::require_uks_fields_(cpu::xc::XCType xc) const {
    if (!d_rho_a_
        || (xc != cpu::xc::XCType::PADE
            && (!cpu::xc::is_pbe_family(xc) || !d_gbx_)))
        throw std::logic_error(
            "KsChainDevice: call prepare_uks(xc) before a spin build");
}

KsChainEnergies
KsChainDevice::run_from_rho(const double* d_rho_in, const double* d_n_ion,
                            const double* d_v_loc, const DeviceProduct* d_prods,
                            int nprod, double* d_acc, cpu::xc::XCType xc) {
    if (d_rho_in == nullptr)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_from_rho: null density");

    const size_t bytes = static_cast<size_t>(ntot_) * sizeof(double);
    device_copy_field(d_rho_in, d_rho_, ntot_, stream_);

    // 2. n = ρ − n_ion
    const int grid_dim =
        static_cast<int>((ntot_ + kBlock - 1) / static_cast<long>(kBlock));
    const bool pbe = cpu::xc::is_pbe_family(xc);
    n_tot_kernel<<<grid_dim, kBlock, 0, stream_>>>(
        d_rho_, d_n_ion, d_n_tot_, ntot_, pbe ? d_veff_ : nullptr);

    // 3. Poisson(n) → V_es, e_hartree
    poisson_.solve(d_n_tot_, d_v_es_);

    // 4. XC → V_xc, ε_xc; E_xc
    const int nr = static_cast<int>(ntot_);
    if (xc == cpu::xc::XCType::PADE) {
        ::ATV::cuda::xc::xc_lda_grid(d_rho_, d_vxc_, d_exc_, nr, stream_);
        ::ATV::cuda::xc::xc_energy(d_rho_, d_exc_, nr, weight_, d_e_xc_,
                                   stream_);
    } else if (pbe) {
#if defined(ATV_HAS_PW)
        spectral_.gradient(d_rho_, d_gx_, d_gy_, d_gz_);
        ::ATV::cuda::xc::xc_pbe_grid(xc, d_veff_, d_gx_, d_gy_, d_gz_, d_vxc_,
                                     d_exc_, nr, stream_);
        ::ATV::cuda::xc::xc_energy(d_veff_, d_exc_, nr, weight_, d_e_xc_,
                                   stream_);
        spectral_.divergence(d_gx_, d_gy_, d_gz_, d_div_);
        vxc_sub_div_kernel<<<grid_dim, kBlock, 0, stream_>>>(d_vxc_, d_div_,
                                                             ntot_);
        check_cuda(cudaGetLastError(), "vxc_sub_div_kernel");
#else
        throw std::runtime_error("cuda::gpw KsChainDevice::run_from_rho: "
                                 "PBE-family XC requires "
                                 "ATV_BUILD_PW (shared cuda::xc::xc_pbe_grid)");
#endif
    } else {
        throw std::invalid_argument("cuda::gpw KsChainDevice::run_from_rho: "
                                    "unsupported cpu::xc::XCType");
    }

    // 5. Assemble V_eff; optional ∫ρ V_loc
    if (d_v_loc != nullptr)
        check_cuda(cudaMemsetAsync(d_e_loc_, 0, sizeof(double), stream_),
                   "zero e_loc");
    assemble_veff_kernel<<<grid_dim, kBlock, 0, stream_>>>(
        d_v_es_, d_vxc_, d_v_loc, d_rho_, d_veff_,
        (d_v_loc != nullptr) ? d_e_loc_ : nullptr, ntot_);
    if (d_v_loc != nullptr)
        scale_scalar_kernel<<<1, 1, 0, stream_>>>(d_e_loc_, weight_);

    // 6. Optional integrate on this grid
    if (d_acc != nullptr) {
        if (d_prods == nullptr || nprod <= 0)
            throw std::runtime_error(
                "cuda::gpw KsChainDevice::run_from_rho: d_acc needs products");
        integrate_products(coll_grid_, d_prods, nprod, d_veff_, d_acc, stream_);
    }

    KsChainEnergies out;
    check_cuda(cudaMemcpyAsync(&out.e_hartree, poisson_.last_e_hartree_device(),
                               sizeof(double), cudaMemcpyDeviceToHost, stream_),
               "D2H e_hartree");
    check_cuda(cudaMemcpyAsync(&out.e_xc, d_e_xc_, sizeof(double),
                               cudaMemcpyDeviceToHost, stream_),
               "D2H e_xc");
    if (d_v_loc != nullptr) {
        check_cuda(cudaMemcpyAsync(&out.e_locgrid, d_e_loc_, sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_),
                   "D2H e_loc");
    } else {
        out.e_locgrid = 0.0;
    }
    check_cuda(cudaStreamSynchronize(stream_), "sync energies");
    return out;
}

KsChainEnergies KsChainDevice::run(const DeviceProduct* d_prods, int nprod,
                                   const double* d_n_ion, const double* d_v_loc,
                                   double* d_acc, cpu::xc::XCType xc) {
    if (d_prods == nullptr || nprod <= 0)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run: need ≥1 product");

    const size_t bytes = static_cast<size_t>(ntot_) * sizeof(double);
    check_cuda(cudaMemsetAsync(d_rho_, 0, bytes, stream_), "zero rho");

    // 1. Collocate products → ρ
    collocate_products(coll_grid_, d_prods, nprod, d_rho_, stream_);

    // Reuse run_from_rho body from the density we just built (copy is identity
    // source = d_rho_; use internal path via temporary self-copy avoided —
    // inline steps by calling run_from_rho with d_rho_ as input is OK: copy
    // field to itself is safe as element-wise y=x).
    return run_from_rho(d_rho_, d_n_ion, d_v_loc, d_prods, nprod, d_acc, xc);
}

KsChainEnergies KsChainDevice::run_uks(const DeviceProduct* d_prods_a,
                                       int nprod_a,
                                       const DeviceProduct* d_prods_b,
                                       int nprod_b, const double* d_n_ion,
                                       const double* d_v_loc, double* d_acc_a,
                                       double* d_acc_b, cpu::xc::XCType xc) {
    if (nprod_a < 0 || nprod_b < 0)
        throw std::invalid_argument(
            "cuda::gpw KsChainDevice::run_uks: nprod_a/b must be >= 0");
    if (nprod_a > 0 && d_prods_a == nullptr)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_uks: null α products with nprod_a>0");
    if (nprod_b > 0 && d_prods_b == nullptr)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_uks: null β products with nprod_b>0");
    if (nprod_a == 0 && nprod_b == 0)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_uks: need ≥1 product in α or β");
    if (d_acc_a != nullptr && nprod_a == 0)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_uks: d_acc_a needs α products");
    if (d_acc_b != nullptr && nprod_b == 0)
        throw std::runtime_error(
            "cuda::gpw KsChainDevice::run_uks: d_acc_b needs β products");

    require_uks_fields_(xc);
    const size_t bytes_rho = static_cast<size_t>(ntot_) * sizeof(double);
    check_cuda(cudaMemsetAsync(d_rho_a_, 0, bytes_rho, stream_), "zero rho_a");
    check_cuda(cudaMemsetAsync(d_rho_b_, 0, bytes_rho, stream_), "zero rho_b");
    if (nprod_a > 0)
        collocate_products(coll_grid_, d_prods_a, nprod_a, d_rho_a_, stream_);
    if (nprod_b > 0)
        collocate_products(coll_grid_, d_prods_b, nprod_b, d_rho_b_, stream_);

    build_uks_fields_(d_n_ion, d_v_loc, xc);
    if (d_acc_a != nullptr)
        integrate_products(coll_grid_, d_prods_a, nprod_a, d_veff_, d_acc_a,
                           stream_);
    if (d_acc_b != nullptr)
        integrate_products(coll_grid_, d_prods_b, nprod_b, d_veff_b_, d_acc_b,
                           stream_);
    return read_uks_energies_(d_v_loc != nullptr);
}

KsChainEnergies KsChainDevice::run_uks_from_rho(const double* d_rho_a,
                                                const double* d_rho_b,
                                                const double* d_n_ion,
                                                const double* d_v_loc,
                                                cpu::xc::XCType xc) {
    if (d_rho_a == nullptr || d_rho_b == nullptr)
        throw std::invalid_argument(
            "cuda::gpw KsChainDevice::run_uks_from_rho: need both spin "
            "densities");
    require_uks_fields_(xc);
    device_copy_field(d_rho_a, d_rho_a_, ntot_, stream_);
    device_copy_field(d_rho_b, d_rho_b_, ntot_, stream_);
    build_uks_fields_(d_n_ion, d_v_loc, xc);
    return read_uks_energies_(d_v_loc != nullptr);
}

void KsChainDevice::build_uks_fields_(const double* d_n_ion,
                                      const double* d_v_loc,
                                      cpu::xc::XCType xc) {
    const int grid_dim =
        static_cast<int>((ntot_ + kBlock - 1) / static_cast<long>(kBlock));
    const int nr = static_cast<int>(ntot_);

    // 2. ρ = ρ_α + ρ_β; n = ρ − n_ion
    const double* xc_a = d_rho_a_;
    const double* xc_b = d_rho_b_;
    if (cpu::xc::is_pbe_family(xc)) {
        sum_spin_fields<true><<<grid_dim, kBlock, 0, stream_>>>(
            d_rho_a_, d_rho_b_, d_rho_, d_veff_, d_veff_b_, ntot_);
        xc_a = d_veff_;
        xc_b = d_veff_b_;
    } else {
        sum_spin_fields<false><<<grid_dim, kBlock, 0, stream_>>>(
            d_rho_a_, d_rho_b_, d_rho_, nullptr, nullptr, ntot_);
    }
    n_tot_kernel<<<grid_dim, kBlock, 0, stream_>>>(d_rho_, d_n_ion, d_n_tot_,
                                                   ntot_);

    // 3. Poisson(n) → V_es
    poisson_.solve(d_n_tot_, d_v_es_);

    // 4. Spin XC -> both complete functional potentials before integration.
    if (xc == cpu::xc::XCType::PADE) {
        ::ATV::cuda::xc::xc_lda_grid_lsd(d_rho_a_, d_rho_b_, d_vxc_, d_vxc_b_,
                                         d_exc_, nr, stream_);
    } else {
#if defined(ATV_HAS_PW)
        spectral_.gradient(d_rho_a_, d_gx_, d_gy_, d_gz_);
        spectral_.gradient(d_rho_b_, d_gbx_, d_gby_, d_gbz_);
        ::ATV::cuda::xc::xc_pbe_spin_grid(
            xc, xc_a, xc_b, d_gx_, d_gy_, d_gz_, d_gbx_, d_gby_, d_gbz_, d_vxc_,
            d_vxc_b_, d_exc_, nr, stream_,
            ::ATV::cuda::xc::SpinDensityPolicy::RawFunctional);
        check_cuda(cudaGetLastError(), "spin GGA point functional");
        spectral_.divergence(d_gx_, d_gy_, d_gz_, d_div_);
        vxc_sub_div_kernel<<<grid_dim, kBlock, 0, stream_>>>(d_vxc_, d_div_,
                                                             ntot_);
        check_cuda(cudaGetLastError(), "alpha spin GGA divergence subtraction");
        spectral_.divergence(d_gbx_, d_gby_, d_gbz_, d_div_);
        vxc_sub_div_kernel<<<grid_dim, kBlock, 0, stream_>>>(d_vxc_b_, d_div_,
                                                             ntot_);
        check_cuda(cudaGetLastError(), "beta spin GGA divergence subtraction");
#endif
    }
    ::ATV::cuda::xc::xc_energy_lsd(xc_a, xc_b, d_exc_, nr, weight_, d_e_xc_,
                                   stream_);

    // 5. Dual V_eff; optional ∫ρ V_loc on total ρ
    if (d_v_loc != nullptr)
        check_cuda(cudaMemsetAsync(d_e_loc_, 0, sizeof(double), stream_),
                   "zero e_loc");
    assemble_veff_uks_kernel<<<grid_dim, kBlock, 0, stream_>>>(
        d_v_es_, d_vxc_, d_vxc_b_, d_v_loc, d_rho_a_, d_rho_b_, d_veff_,
        d_veff_b_, (d_v_loc != nullptr) ? d_e_loc_ : nullptr, ntot_);
    if (d_v_loc != nullptr)
        scale_scalar_kernel<<<1, 1, 0, stream_>>>(d_e_loc_, weight_);
    check_cuda(cudaGetLastError(), "assemble_veff_uks");
}

KsChainEnergies KsChainDevice::read_uks_energies_(bool has_local_pp) {
    KsChainEnergies out;
    check_cuda(cudaMemcpyAsync(&out.e_hartree, poisson_.last_e_hartree_device(),
                               sizeof(double), cudaMemcpyDeviceToHost, stream_),
               "D2H e_hartree");
    check_cuda(cudaMemcpyAsync(&out.e_xc, d_e_xc_, sizeof(double),
                               cudaMemcpyDeviceToHost, stream_),
               "D2H e_xc");
    if (has_local_pp) {
        check_cuda(cudaMemcpyAsync(&out.e_locgrid, d_e_loc_, sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_),
                   "D2H e_loc");
    } else {
        out.e_locgrid = 0.0;
    }
    check_cuda(cudaStreamSynchronize(stream_), "sync uks energies");
    return out;
}

// ── Multi-grid chain ──────────────────────────────────────────────────────

KsMultiGridChainDevice::KsMultiGridChainDevice(const MultigridDesc& mg,
                                               cudaStream_t stream)
    : mg_(mg), stream_(stream), nlev_(mg.nlevels()) {
    if (nlev_ < 1)
        throw std::runtime_error(
            "cuda::gpw KsMultiGridChainDevice: need ≥1 multigrid level");
    fine_ = std::make_unique<KsChainDevice>(mg.fine(), stream);
    d_rho_level_.assign(static_cast<std::size_t>(nlev_), nullptr);
    d_v_level_.assign(static_cast<std::size_t>(nlev_), nullptr);

    try {
        for (int l = 0; l < nlev_; ++l) {
            const long nl = mg.level(l).npts();
            if (nl <= 0)
                throw std::runtime_error(
                    "cuda::gpw KsMultiGridChainDevice: empty level grid");
            const size_t bytes = static_cast<size_t>(nl) * sizeof(double);
            check_cuda(ATV::cuda::device_malloc(
                           &d_rho_level_[static_cast<std::size_t>(l)], bytes),
                       "malloc rho_level");
            if (l > 0)
                check_cuda(ATV::cuda::device_malloc(
                               &d_v_level_[static_cast<std::size_t>(l)], bytes),
                           "malloc v_level");
        }
        const long nfine = mg.fine().npts();
        const size_t fbytes = static_cast<size_t>(nfine) * sizeof(double);
        check_cuda(ATV::cuda::device_malloc(&d_rho_fine_, fbytes),
                   "malloc rho_fine");
        check_cuda(ATV::cuda::device_malloc(&d_prolong_scratch_, fbytes),
                   "malloc prolong scratch");

        xfer_.resize(static_cast<std::size_t>(std::max(0, nlev_ - 1)));
        for (int l = 1; l < nlev_; ++l) {
            xfer_[static_cast<std::size_t>(l - 1)] =
                std::make_unique<MultigridTransferDevice>(mg.level(l),
                                                          mg.fine(), stream);
        }
    } catch (...) {
        for (double* p : d_rho_level_)
            cudaFree(p);
        for (double* p : d_v_level_)
            cudaFree(p);
        cudaFree(d_rho_fine_);
        cudaFree(d_prolong_scratch_);
        throw;
    }
}

KsMultiGridChainDevice::~KsMultiGridChainDevice() {
    for (double* p : d_rho_level_)
        cudaFree(p);
    for (double* p : d_v_level_)
        cudaFree(p);
    cudaFree(d_rho_fine_);
    cudaFree(d_prolong_scratch_);
}

KsChainEnergies
KsMultiGridChainDevice::run(const DeviceProduct* const* d_prods_by_level,
                            const int* nprod_by_level, const double* d_n_ion,
                            const double* d_v_loc,
                            double* const* d_acc_by_level, cpu::xc::XCType xc) {
    if (d_prods_by_level == nullptr || nprod_by_level == nullptr)
        throw std::runtime_error(
            "cuda::gpw KsMultiGridChainDevice::run: null product tables");

    int nprod_tot = 0;
    for (int l = 0; l < nlev_; ++l) {
        if (nprod_by_level[l] < 0)
            throw std::runtime_error(
                "cuda::gpw KsMultiGridChainDevice::run: negative nprod");
        if (nprod_by_level[l] > 0 && d_prods_by_level[l] == nullptr)
            throw std::runtime_error(
                "cuda::gpw KsMultiGridChainDevice::run: null prods on level "
                "with nprod>0");
        nprod_tot += nprod_by_level[l];
    }
    if (nprod_tot <= 0)
        throw std::runtime_error(
            "cuda::gpw KsMultiGridChainDevice::run: need ≥1 product total");

    const long nfine = mg_.fine().npts();
    const size_t fbytes = static_cast<size_t>(nfine) * sizeof(double);
    check_cuda(cudaMemsetAsync(d_rho_fine_, 0, fbytes, stream_),
               "zero rho_fine");

    // 1–2. Per-level collocate + prolong into fine density.
    for (int l = 0; l < nlev_; ++l) {
        const CollocateGridDesc& g = mg_.level(l);
        const long nl = g.npts();
        const size_t bytes = static_cast<size_t>(nl) * sizeof(double);
        double* d_rl = d_rho_level_[static_cast<std::size_t>(l)];
        check_cuda(cudaMemsetAsync(d_rl, 0, bytes, stream_), "zero rho_level");
        if (nprod_by_level[l] > 0)
            collocate_products(g, d_prods_by_level[l], nprod_by_level[l], d_rl,
                               stream_);
        if (l == 0) {
            device_axpy_add(d_rl, d_rho_fine_, nfine, stream_);
        } else {
            MultigridTransferDevice& tr =
                *xfer_[static_cast<std::size_t>(l - 1)];
            tr.prolong(d_rl, d_prolong_scratch_);
            device_axpy_add(d_prolong_scratch_, d_rho_fine_, nfine, stream_);
        }
    }

    // 3–5. Fine-grid KS (no fine integrate — done per-level below).
    KsChainEnergies out = fine_->run_from_rho(d_rho_fine_, d_n_ion, d_v_loc,
                                              nullptr, 0, nullptr, xc);

    // 6. Restrict V_eff + integrate per level.
    if (d_acc_by_level != nullptr) {
        for (int l = 0; l < nlev_; ++l) {
            if (d_acc_by_level[l] == nullptr || nprod_by_level[l] <= 0)
                continue;
            const double* d_V = nullptr;
            if (l == 0) {
                d_V = fine_->d_veff();
            } else {
                double* d_vl = d_v_level_[static_cast<std::size_t>(l)];
                xfer_[static_cast<std::size_t>(l - 1)]->restrict(
                    fine_->d_veff(), d_vl);
                d_V = d_vl;
            }
            integrate_products(mg_.level(l), d_prods_by_level[l],
                               nprod_by_level[l], d_V, d_acc_by_level[l],
                               stream_);
        }
        check_cuda(cudaStreamSynchronize(stream_), "sync integrate");
    }
    return out;
}

} // namespace internal
} // namespace gpw
} // namespace cuda
} // namespace ATV
