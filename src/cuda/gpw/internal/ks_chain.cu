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
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <climits>
#include <map>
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

// One CSR traversal at each active point, in the order used by
// collocate_density_spin. The coalesced Gamma rows are sorted by AO.
__global__ void spin_density(DeviceCbgView grid, int nb, const double* pa,
                             const double* pb, double* ra, double* rb) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= grid.n_active)
        return;
    double alpha = 0, beta = 0;
    const auto end = grid.off[a + 1];
    for (auto i = grid.off[a]; i < end; ++i) {
        const int u = grid.fu[i];
        const auto row = static_cast<std::size_t>(u) * nb;
        const double chi = grid.fv[i];
        alpha += chi * chi * pa[row + u];
        beta += chi * chi * pb[row + u];
        double upper_a = 0, upper_b = 0;
        for (auto j = i + 1; j < end; ++j) {
            const auto uv = row + grid.fu[j];
            upper_a += pa[uv] * grid.fv[j];
            upper_b += pb[uv] * grid.fv[j];
        }
        alpha += 2 * chi * upper_a;
        beta += 2 * chi * upper_b;
    }
    ra[grid.gidx[a]] = alpha;
    rb[grid.gidx[a]] = beta;
}

constexpr int tile_width = 4, tile_size = tile_width * tile_width,
              points_per_chunk = 512;
struct SpinTile {
    int row, col;
    std::size_t begin, end;
};
struct SpinChunk {
    int tile, first;
};

// Each warp owns one upper triangle element over a fixed interval. Store
// partials by chunk index so scheduling cannot change the reduction order.
__global__ void spin_partials(DeviceCbgView grid, int nb, double weight,
                              const SpinTile* tiles, const SpinChunk* chunks,
                              const double* va, const double* vb,
                              double2* partial) {
    using Reduce = cub::WarpReduce<double, 32>;
    __shared__ typename Reduce::TempStorage scratch[2][tile_size];
    const auto chunk = chunks[blockIdx.x];
    const auto tile = tiles[chunk.tile];
    const int pair = threadIdx.y;
    const int u = tile.row + pair / tile_width,
              v = tile.col + pair % tile_width;
    if (u > v || v >= nb)
        return;
    double alpha = 0, beta = 0;
    for (int k = threadIdx.x;
         k < points_per_chunk && k < grid.n_active - chunk.first; k += 32) {
        const int a = chunk.first + k;
        const auto end = grid.off[a + 1];
        auto i = grid.off[a];
        while (i < end && grid.fu[i] < u)
            ++i;
        if (i == end || grid.fu[i] != u)
            continue;
        auto j = i;
        while (j < end && grid.fu[j] < v)
            ++j;
        if (j == end || grid.fu[j] != v)
            continue;
        const auto g = grid.gidx[a];
        const double product = grid.fv[i] * grid.fv[j];
        alpha += weight * va[g] * product;
        beta += weight * vb[g] * product;
    }
    alpha = Reduce(scratch[0][pair]).Sum(alpha);
    beta = Reduce(scratch[1][pair]).Sum(beta);
    if (threadIdx.x == 0)
        partial[static_cast<std::size_t>(blockIdx.x) * tile_size + pair] =
            make_double2(alpha, beta);
}

__global__ void spin_writeback(int nb, const SpinTile* tiles,
                               const double2* partial, double* va, double* vb) {
    const auto tile = tiles[blockIdx.x];
    const int pair = threadIdx.x;
    const int u = tile.row + pair / tile_width,
              v = tile.col + pair % tile_width;
    if (u > v || v >= nb)
        return;
    double alpha = 0, beta = 0;
    for (auto c = tile.begin; c < tile.end; ++c) {
        const auto p = partial[c * tile_size + pair];
        alpha += p.x;
        beta += p.y;
    }
    va[u * nb + v] = va[v * nb + u] = alpha;
    vb[u * nb + v] = vb[v * nb + u] = beta;
}

} // namespace

struct KsChainDevice::CompactSpin {
    int nb;
    cpu::xc::XCType xc;
    thrust::device_vector<long> gidx;
    thrust::device_vector<std::size_t> off;
    thrust::device_vector<int> fu;
    thrust::device_vector<double> fv;
    thrust::device_vector<SpinTile> tiles;
    thrust::device_vector<SpinChunk> chunks;
    thrust::device_vector<double2> partial;
};

void KsChainDevice::prepare_compact_uks(const cpu::gpw::CompactBasisGrid& grid,
                                        int nb, cpu::xc::XCType xc) {
    if (nb <= 0 || grid.npts != ntot_ || grid.gidx.size() > INT_MAX
        || grid.off.size() != grid.gidx.size() + 1
        || grid.fu.size() != grid.fv.size()
        || grid.off.back() != grid.fu.size())
        throw std::invalid_argument("invalid compact UKS grid");
    prepare_uks(xc);
    // Record a chunk only once per populated tile, independent of the number
    // of points in it. No dense chunk x basis x basis workspace.
    std::map<std::pair<int, int>, std::vector<int>> support;
    std::vector<int> rows;
    for (std::size_t a = 0; a < grid.gidx.size(); ++a) {
        const int first =
            static_cast<int>(a) / points_per_chunk * points_per_chunk;
        rows.clear();
        for (auto i = grid.off[a]; i < grid.off[a + 1]; ++i) {
            int row = grid.fu[i] / tile_width * tile_width;
            if (rows.empty() || rows.back() != row)
                rows.push_back(row);
        }
        for (auto u = rows.begin(); u != rows.end(); ++u)
            for (auto v = u; v != rows.end(); ++v) {
                auto& list = support[{*u, *v}];
                if (list.empty() || list.back() != first)
                    list.push_back(first);
            }
    }
    std::vector<SpinTile> tiles;
    std::vector<SpinChunk> chunks;
    for (const auto& [key, list] : support) {
        if (list.size() > INT_MAX - chunks.size())
            throw std::overflow_error(
                "compact UKS chunk count exceeds launch limit");
        for (int first : list)
            chunks.push_back({static_cast<int>(tiles.size()), first});
        tiles.push_back({key.first, key.second, chunks.size() - list.size(),
                         chunks.size()});
    }
    auto state = std::make_unique<CompactSpin>();
    state->nb = nb;
    state->xc = xc;
    state->gidx = grid.gidx;
    state->off = grid.off;
    state->fu = grid.fu;
    state->fv = grid.fv;
    state->tiles = tiles;
    state->chunks = chunks;
    state->partial.resize(chunks.size() * tile_size);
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
        spin_density<<<(grid.n_active - 1) / kBlock + 1, kBlock, 0, stream_>>>(
            grid, s.nb, pa, pb, d_rho_a_, d_rho_b_);
        check_cuda(cudaGetLastError(), "compact spin density");
    }
    build_uks_fields_(ions, local, s.xc);
    const auto matrix_bytes = sizeof(double) * s.nb * s.nb;
    check_cuda(cudaMemsetAsync(va, 0, matrix_bytes, stream_),
               "zero alpha potential");
    check_cuda(cudaMemsetAsync(vb, 0, matrix_bytes, stream_),
               "zero beta potential");
    if (!s.tiles.empty()) {
        spin_partials<<<s.chunks.size(), dim3(32, tile_size), 0, stream_>>>(
            grid, s.nb, weight_, s.tiles.data().get(), s.chunks.data().get(),
            d_veff_, d_veff_b_, s.partial.data().get());
        check_cuda(cudaGetLastError(), "compact spin partials");
        spin_writeback<<<s.tiles.size(), tile_size, 0, stream_>>>(
            s.nb, s.tiles.data().get(), s.partial.data().get(), va, vb);
        check_cuda(cudaGetLastError(), "compact spin writeback");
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
