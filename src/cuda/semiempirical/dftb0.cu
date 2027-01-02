#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_sk_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "atomiverse/semiempirical/internal/dftb0_density.h"
#include "dftb_pairs.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <cmath>
#include <stdexcept>
#include <thrust/device_vector.h>

namespace ATV::cuda::semiempirical
{
namespace
{
using namespace cpu::semiempirical::basis_data;
using namespace internal::sk;

// Each warp visits one partner slot across the neighboring clusters.
// Use the original atom order for the directed SK tables and gradient sign.
template <bool Gradient>
__global__ void cluster_pairs(PairList list, Frame::Atoms atoms, Box box, int count, const Site* sites,
                              const Table* tables, const double* data, int n, double* h, double* s, double* terms,
                              Bond* bonds, int* error, unsigned char* needed)
{
    const int slot = blockIdx.x / 8;
    const int a = list.cl_orig_index[slot];
    if (a < 0)
        return;
    const int ci = slot / kNeighborClusterSize;
    const int j = blockIdx.x % 8 * 4 + threadIdx.x / 32;
    for (int p = list.cl_row_ptr[ci]; p < list.cl_row_ptr[ci + 1]; ++p)
    {
        if (!(cluster_mask_jbits(list.cl_mask, p, slot % kNeighborClusterSize) & (1u << j)))
            continue;
        const int b = list.cl_orig_index[list.cl_col_idx[p] * kNeighborClusterSize + j];
        if (a < b)
            bond<Gradient>(atoms, box, a, b, a * count + b, sites, tables, data, n, h, s, terms, bonds, error, nullptr,
                           needed);
    }
}

__global__ void check_solution(int n, int occ, const double* eps, const double* hc, const double* sc,
                               const double* metric, double* terms, int* status)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n * n)
        return;
    int j = id / n;
    double residual = hc[id] - sc[id] * eps[j];
    double delta = metric[id] - static_cast<double>(id % n == j);
    if (status[1] || status[2] || status[3] || !(fabs(residual) <= 1e-9 * (1 + fabs(hc[id]))) ||
        !(fabs(delta) <= 1e-10) || (j && eps[j] < eps[j - 1]))
        atomicCAS(status, 0, 2);
    if (id < occ)
        terms[id] = 2 * eps[id];
}

using ATV::semiempirical::internal::Dftb0Density;

constexpr int threads = 128;
// A warp of residual outputs shares one list across all occupied states.
// Compact only columns with a nonzero H or S entry in these rows.
constexpr int row_tile = 32;
__global__ void active_columns(int n, const double* h, const double* s, int* lists)
{
    using Scan = cub::BlockScan<int, threads>;
    __shared__ Scan::TempStorage temp;
    int first = blockIdx.x * row_tile;
    int* list = lists + blockIdx.x * (n + 1);
    int count = 0;
    for (int base = 0; base < n; base += threads)
    {
        int col = base + threadIdx.x;
        int active = 0;
        if (col < n)
        {
            for (int i = first; i < min(first + row_tile, n); ++i)
            {
                if (h[i + n * col] != 0 || s[i + n * col] != 0)
                {
                    active = 1;
                    break;
                }
            }
        }
        int offset = 0;
        int total = 0;
        Scan(temp).ExclusiveSum(active, offset, total);
        if (active)
            list[1 + count + offset] = col;
        count += total;
        __syncthreads();
    }
    if (!threadIdx.x)
        list[0] = count;
}

__global__ void residual(Dftb0Density d, const double* h, const double* s, double* sc, double* low, double* r,
                         const int* lists)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < d.n)
    {
        const int* list = lists + (row / row_tile) * (d.n + 1);
        d.residual(row + blockIdx.y * d.n, h, s, sc, low, r, list + 1, list[0]);
    }
}

__global__ void correction(Dftb0Density d, const double* sc, const double* low, const double* r, double* x, double* y)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < d.n * d.occ)
        d.correction(id, sc, low, r, x, y);
}

__global__ void contract(Dftb0Density d, const double* cx, const double* cy, double* p, double* w,
                         const unsigned char* needed)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < d.n * d.n && (needed[id] || id % d.n == id / d.n))
        d.contract(id, cx, cy, p, w);
}

__global__ void observables(PairList list, int count, const Site* sites, int n, const double* density,
                            const double* overlap, const Bond* bonds, double* q, Bond* force, int* error)
{
    const int slot = blockIdx.x;
    const int a = list.cl_orig_index[slot];
    if (a < 0)
        return;
    const int ci = slot / kNeighborClusterSize;
    Site site = sites[a];
    double pop = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
    {
        for (int i = 0; i < site.count; i++)
        {
            int index = site.first + i + n * j;
            if (overlap[index] != 0.)
            {
                const int row = site.first + i;
                pop += density[min(row, j) + n * max(row, j)] * overlap[index];
            }
        }
    }
    using Reduce = cub::BlockReduce<double, 128>;
    __shared__ Reduce::TempStorage temp;
    double total = Reduce(temp).Sum(pop);
    if (!threadIdx.x)
    {
        q[a] = site.valence - total;
        if (!isfinite(q[a]))
            atomicCAS(error, 0, 3);
    }
    if (!bonds)
        return;
    for (int k = 0; k < 3; k++)
    {
        double f = 0;
        const int j = threadIdx.x % kNeighborClusterSize;
        for (int p = list.cl_row_ptr[ci] + threadIdx.x / kNeighborClusterSize; p < list.cl_row_ptr[ci + 1];
             p += blockDim.x / kNeighborClusterSize)
        {
            if (!(cluster_mask_jbits(list.cl_mask, p, slot % kNeighborClusterSize) & (1u << j)))
                continue;
            const int b = list.cl_orig_index[list.cl_col_idx[p] * kNeighborClusterSize + j];
            if (b > a)
                f += bonds[a * count + b].f[k];
            if (b < a)
                f -= bonds[b * count + a].f[k];
        }
        __syncthreads();
        double sum = Reduce(temp).Sum(f);
        if (!threadIdx.x)
        {
            force[a].f[k] = sum;
            if (!isfinite(sum))
                atomicCAS(error, 0, 3);
        }
    }
}
__global__ void publish(Frame::Atoms atoms, ForceFault* fault, SystemScalars* scalars, int count, const double* energy,
                        const double* q, const Bond* force, const int* error)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || *error || !isfinite(*energy))
        return;
    if (!i && scalars)
        scalars->energy += *energy;
    atoms.charge[i] = q[i];
    if (force)
    {
        add_force_owned(atoms.fx, i, force[i].f[0], fault);
        add_force_owned(atoms.fy, i, force[i].f[1], fault);
        add_force_owned(atoms.fz, i, force[i].f[2], fault);
    }
}

void check_library(int code, const char* call)
{
    if (code)
        throw std::runtime_error(std::string("CUDA DFTB0: ") + call + " failed (" + std::to_string(code) + ")");
}
#define DFTB_CHECK(call) check_library((call), #call)
} // namespace

struct DFTB0::Workspace
{
    int count = 0, n = 0, occ = 0;
    size_t bytes = 0;
    cudaStream_t stream{};
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    linalg::EigenSolver eigen;
    thrust::device_vector<double> divide_conquer;
    thrust::device_vector<int> columns;
    thrust::device_vector<unsigned char> needed;
    thrust::device_vector<Site> sites;
    thrust::device_vector<Table> tables;
    thrust::device_vector<double> data, storage;
    thrust::device_vector<double*> factor;
    thrust::device_vector<int> status;
    thrust::device_vector<Bond> bonds, force;
    thrust::device_vector<unsigned char> scratch, blas_work;
    double *h{}, *s{}, *l{}, *a{}, *c{}, *p{}, *w{}, *scaled{}, *eps{}, *terms{}, *energy{}, *q{};

    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
    }

    void prepare(const BuildContext& ctx, bool standalone_forces)
    {
        stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        count = ctx.frame.n_local();
        if (ctx.runtime.units.style != units::Style::metal)
            throw std::invalid_argument("CUDA DFTB0 requires metal units for attached evaluations");
        if (count < 1 || count > 46340 || !ctx.frame.atoms.atomic_number)
            throw std::invalid_argument("CUDA DFTB0 requires atoms with atomic numbers");
        std::vector<int> species(count);
        ATV_CUDA_CHECK(cudaMemcpyAsync(species.data(), ctx.frame.atoms.atomic_number, count * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<Site> host;
        for (int z : species)
        {
            const auto* row = std::ranges::find_if(kDftbElements, [z](auto& e) { return e.z == z; });
            if (row == std::end(kDftbElements))
                throw std::runtime_error("CUDA DFTB0 supports H/C/N/O only");
            host.push_back({z, n, row->n_ao, row->n_val, row->e_s, row->e_p});
            n += row->n_ao;
            occ += static_cast<int>(row->n_val);
        }
        if (occ % 2)
            throw std::invalid_argument("CUDA DFTB0: odd valence electron count");
        occ /= 2;
        if (n > 46340)
            throw std::invalid_argument("CUDA DFTB0: AO matrix exceeds 32-bit indexing");
        sites = host;
        std::vector<Table> index(81);
        std::vector<double> packed;
        pack_mio(index, packed);
        tables = index;
        data = packed;
        // Failure code, Cholesky status, then the eigensolver status.
        status.resize(4);
        force.resize(count);
        bonds.resize(count * count);
        const size_t nn = static_cast<size_t>(n) * n;
        storage.resize(8 * nn + n + count * count + occ + 1 + count);
        h = storage.data().get();
        s = h + nn;
        l = s + nn;
        a = l + nn;
        c = a + nn;
        p = c + nn;
        w = p + nn;
        scaled = w + nn;
        eps = scaled + nn;
        terms = eps + n;
        energy = terms + count * count + occ;
        q = energy + 1;
        factor.resize(1);
        factor[0] = l;
        DFTB_CHECK(cublasCreate(&blas));
        DFTB_CHECK(cublasSetStream(blas, stream));
        blas_work.resize(4 << 20);
        DFTB_CHECK(cublasSetWorkspace(blas, blas_work.data().get(), blas_work.size()));
        DFTB_CHECK(cusolverDnCreate(&solver));
        DFTB_CHECK(cusolverDnSetStream(solver, stream));
        // A single, non-iterative force call can use divide and conquer.
        // The library reads a norm on the host for large matrices. A driver
        // loop instead needs the resident solver, including in graph capture.
        if (standalone_forces && n > linalg::EigenSolver::library_limit)
        {
            int size = 0;
            DFTB_CHECK(cusolverDnDsyevd_bufferSize(solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, n,
                                                   eps, &size));
            divide_conquer.resize(size);
        }
        else
        {
            eigen.build(n, stream);
        }
        columns.resize((n + row_tile - 1) / row_tile * (n + 1));
        needed.resize(nn);
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, bytes, terms, energy, count * count + occ, stream));
        scratch.resize(bytes);
    }
};

DFTB0::DFTB0() = default;
DFTB0::~DFTB0() = default;
double DFTB0::neighbor_cutoff() const
{
    double reach = 0;
    for (const auto& t : kMioSkPairs)
        reach = std::max({reach, t.rep_cutoff_bohr, t.grid_dist_bohr * t.n_grid + kMioSk_distFudge_Bohr});
    return reach * units::kBohrInAngstrom;
}

void DFTB0::build(const BuildContext& ctx)
{
    clear_results_();
    const auto* list = ctx.runtime.md.pair_list;
    if (!list || !(list->cutoff >= neighbor_cutoff()))
        throw std::invalid_argument("CUDA DFTB0: register a NeighborList covering the mio tables");
    list->hooks->require_cluster_pairs();
    if (ctx.frame.row_counts || ctx.frame.n_local() != ctx.frame.n_atoms())
        throw std::invalid_argument("CUDA DFTB0 requires one device with all atoms");
    work_ = std::make_unique<Workspace>();
    work_->prepare(ctx, !mutable_standalone_forces_().empty());
}
void DFTB0::destroy(const DestroyContext& /*ctx*/) { work_.reset(); }

void DFTB0::launch(const LaunchContext& ctx)
{
    auto& d = *work_;
    auto& f = ctx.frame;
    auto* stream = d.stream;
    int n = d.n;
    int m = d.count;
    size_t bytes = static_cast<size_t>(n) * n * sizeof(double);
    int* status = d.status.data().get();
    auto* sites = d.sites.data().get();
    auto* tables = d.tables.data().get();
    auto* data = d.data.data().get();
    auto* bonds = d.bonds.data().get();
    auto* needed = d.needed.data().get();
    ATV_CUDA_CHECK(cudaMemsetAsync(needed, 0, d.needed.size(), stream));
    int blocks = (m + 127) / 128;
    const auto* list = ctx.runtime.md.pair_list;
    if (!list || !list->cl_row_ptr || !list->cl_mask || list->num_clusters != (m + 31) / 32)
        throw std::runtime_error("CUDA DFTB0: rebuild the cluster neighbor list");
    const int slots = list->num_clusters * kNeighborClusterSize;
    const int tiles = slots * 8;
    ATV_CUDA_CHECK(cudaMemsetAsync(d.h, 0, bytes, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d.s, 0, bytes, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(d.terms, 0, m * m * sizeof(double), stream));
    diagonal<<<blocks, 128, 0, stream>>>(f.atoms, m, sites, n, d.h, d.s, status);
    cluster_pairs<false><<<tiles, 128, 0, stream>>>(*list, f.atoms, ctx.runtime.host_box, m, sites, tables, data, n,
                                                    d.h, d.s, d.terms, nullptr, status, needed);

    // Reduce to L^-1 H L^-T, retaining both inputs for the residual.
    ATV_CUDA_CHECK(cudaMemcpyAsync(d.l, d.s, bytes, cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(d.a, d.h, bytes, cudaMemcpyDeviceToDevice, stream));
    DFTB_CHECK(cusolverDnDpotrfBatched(d.solver, CUBLAS_FILL_MODE_LOWER, n, d.factor.data().get(), n, status + 1, 1));
    const double one = 1;
    const double zero = 0;
    const double two = 2;
    auto solve = [&](double* x, cublasSideMode_t side, cublasOperation_t op) {
        DFTB_CHECK(
            cublasDtrsm(d.blas, side, CUBLAS_FILL_MODE_LOWER, op, CUBLAS_DIAG_NON_UNIT, n, n, &one, d.l, n, x, n));
    };
    solve(d.a, CUBLAS_SIDE_LEFT, CUBLAS_OP_N);
    solve(d.a, CUBLAS_SIDE_RIGHT, CUBLAS_OP_T);
    double* c = d.c;
    double* r = d.a;
    if (d.divide_conquer.empty())
    {
        d.eigen.launch(n, d.a, c, d.eps, stream, status + 2);
    }
    else
    {
        // The in-place solve leaves the other matrix free for the residual.
        std::swap(c, r);
        DFTB_CHECK(cusolverDnDsyevd(d.solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, c, n, d.eps,
                                    d.divide_conquer.data().get(), static_cast<int>(d.divide_conquer.size()),
                                    status + 2));
    }
    solve(c, CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
    auto product = [&](cublasOperation_t left, cublasOperation_t right, int cols, int k, const double* alpha, double* x,
                       double* y, double* z) {
        DFTB_CHECK(cublasDgemm(d.blas, left, right, n, cols, k, alpha, x, n, y, n, &zero, z, n));
    };
    product(CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, d.h, c, d.p);
    product(CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, d.s, c, d.w);
    product(CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, c, d.w, d.l);
    check_solution<<<(n * n + 127) / 128, 128, 0, stream>>>(n, d.occ, d.eps, d.p, d.w, d.l, d.terms + m * m, status);
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(d.scratch.data().get(), d.bytes, d.terms, d.energy, m * m + d.occ, stream));
    if (!ctx.forces_requested)
    {
        product(CUBLAS_OP_N, CUBLAS_OP_T, n, d.occ, &two, c, c, d.p);
    }
    else
    {
        // Reuse the metric and the solved matrix after validation.
        Dftb0Density density{n, d.occ, c, d.eps};
        int blocks = (n * d.occ + 127) / 128;
        auto* columns = d.columns.data().get();
        active_columns<<<(n + row_tile - 1) / row_tile, threads, 0, stream>>>(n, d.h, d.s, columns);
        const dim3 grid((n + threads - 1) / threads, d.occ);
        residual<<<grid, threads, 0, stream>>>(density, d.h, d.s, d.l, d.scaled, r, columns);
        correction<<<blocks, 128, 0, stream>>>(density, d.l, d.scaled, r, d.p, d.w);
        product(CUBLAS_OP_N, CUBLAS_OP_N, d.occ, n, &one, c, d.p, d.l);
        product(CUBLAS_OP_N, CUBLAS_OP_N, d.occ, n, &one, c, d.w, d.scaled);
        contract<<<(n * n + 127) / 128, 128, 0, stream>>>(density, d.l, d.scaled, d.p, d.w, needed);
        cluster_pairs<true><<<tiles, 128, 0, stream>>>(*list, f.atoms, ctx.runtime.host_box, m, sites, tables, data, n,
                                                       d.p, d.w, nullptr, bonds, status, needed);
    }
    observables<<<slots, 128, 0, stream>>>(*list, m, sites, n, d.p, d.s, ctx.forces_requested ? bonds : nullptr, d.q,
                                           d.force.data().get(), status);
    publish<<<blocks, 128, 0, stream>>>(f.atoms, f.force_fault, ctx.energy_requested ? f.scalars : nullptr, m, d.energy,
                                        d.q, ctx.forces_requested ? d.force.data().get() : nullptr, status);
    ATV_CUDA_CHECK(cudaGetLastError());
}
#undef DFTB_CHECK

void DFTB0::on_retrieve(const BuildContext& ctx)
{
    clear_results_();
    auto& d = *work_;
    int error = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&error, d.status.data().get(), sizeof(int), cudaMemcpyDeviceToHost));
    if (error == 1)
        throw std::invalid_argument("CUDA DFTB0: invalid geometry or changed species");
    if (error == 2)
    {
        throw std::runtime_error("CUDA DFTB0: generalized eigensolver failed "
                                 "convergence or metric check");
    }
    double e = 0.0;
    ATV_CUDA_CHECK(cudaMemcpy(&e, d.energy, sizeof(double), cudaMemcpyDeviceToHost));
    if (error || !std::isfinite(e))
        throw std::runtime_error("CUDA DFTB0: non-finite result");
    mutable_charges_().resize(d.count);
    ATV_CUDA_CHECK(cudaMemcpy(mutable_charges_().data(), d.q, d.count * sizeof(double), cudaMemcpyDeviceToHost));
    if (!mutable_standalone_forces_().empty())
    {
        static_assert(sizeof(Bond) == 3 * sizeof(double));
        ATV_CUDA_CHECK(cudaMemcpy(mutable_standalone_forces_().data(), d.force.data().get(), d.count * sizeof(Bond),
                                  cudaMemcpyDeviceToHost));
    }
    set_energy_ev_(e);
    accept_results_(ctx);
}
} // namespace ATV::cuda::semiempirical
