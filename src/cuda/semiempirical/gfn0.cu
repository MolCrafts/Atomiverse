/// @file cuda/semiempirical/gfn0.cu
/// @brief Single-pass GFN0 with separate Hamiltonian and D4 response solves.
#include "../../cpu/semiempirical/gfn0_basis.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/dftd4_tables.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <atomiverse/cuda/device/compat/cublas_v2.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>
#include <limits>

namespace ATV::cuda::semiempirical
{
namespace
{
using namespace ATV::cpu::semiempirical::basis_data;
// dE/dR [Hartree/Bohr] to force [eV/Å].
constexpr double kForceScale = -units::kHartreeInEv * units::kAngstromInBohr;
struct System
{
    int n, m, charge, occupied;
    double *xyz, *grad, *energy, *cn, *dc;
    double *j, *eeq, *q, *adj, *jd, *qd, *ad;
    double origin;
    double *h, *overlap, *p, *w, *eps;
    int *error, *partners, *counts, *first_ao;
    double cutoff2;
};

#include "gfn0_ao.cuh"
#include "gfn0_pairs.cuh"
#include "gfn0_projector.cuh"

// D4 also uses PairDistance and the CN constants.
#include "gfn0_d4.cuh"

__global__ void geometry(System s, Frame f, Box box, const int* species)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n)
        return;
    const auto& a = f.atoms;
    const auto r = cuda::internal::open_position(a, box.current(), i);
    s.counts[i] = 0;
    s.xyz[i] = r.x * units::kAngstromInBohr;
    s.xyz[s.n + i] = r.y * units::kAngstromInBohr;
    s.xyz[2 * s.n + i] = r.z * units::kAngstromInBohr;
    if (species[i] != a.atomic_number[i] || !isfinite(s.xyz[i]) || !isfinite(s.xyz[s.n + i]) ||
        !isfinite(s.xyz[2 * s.n + i]))
        atomicCAS(s.error, 0, 1);
}

__global__ void validate(System s, bool forces, const int* info)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && (info[0] || info[1] || info[2] || info[3] || info[4]))
        atomicCAS(s.error, 0, info[0] || info[1] ? 2 : (info[2] ? 3 : 4));
    if (i < s.n && (!isfinite(*s.energy) || !isfinite(s.q[i]) ||
                    (forces && (!isfinite(s.grad[i]) || !isfinite(s.grad[s.n + i]) || !isfinite(s.grad[2 * s.n + i])))))
        atomicCAS(s.error, 0, 5);
}
__global__ void publish(System s, Frame frame, bool forces)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error)
        return;
    if (i == 0)
        frame.scalars->energy += *s.energy * units::kHartreeInEv;
    frame.atoms.charge[i] = s.q[i];
    if (forces)
    {
        add_force_owned(frame.atoms.fx, i, kForceScale * s.grad[i], frame.force_fault);
        add_force_owned(frame.atoms.fy, i, kForceScale * s.grad[s.n + i], frame.force_fault);
        add_force_owned(frame.atoms.fz, i, kForceScale * s.grad[2 * s.n + i], frame.force_fault);
    }
}

void library(int status)
{
    if (status)
        throw std::runtime_error("GFN0 CUDA linear algebra failure " + std::to_string(status));
}
} // namespace

struct GFN0::Workspace
{
    System s{};
    unit_boundary::ElectronicFrame native;
    std::vector<void*> allocations;
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    linalg::EigenSolver eigen;
    GraphRing fallback;
    cudaStream_t retry_stream{};
    int *pivots{}, *info{}, *species{};
    double** batch{};
    Orbital* ao{};
    PairAtom* pair{};
    D4Atom* d4{};
    D4Table* table{};
    const PairList* list{};

    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        fallback.reset();
        if (retry_stream)
            cudaStreamDestroy(retry_stream);
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        for (auto* ptr : allocations)
            cudaFree(ptr);
    }
    template <class T>
    T* allocate(size_t count, const T* initial = nullptr)
    {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        if (initial)
            ATV_CUDA_CHECK(cudaMemcpy(ptr, initial, count * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }

    void prepare(const BuildContext& ctx, int charge)
    {
        const int n = ctx.frame.n_atoms();
        if (n <= 0 || !ctx.frame.atoms.charge)
            throw std::invalid_argument("GFN0 requires a nonempty Frame with charges");
        if (!ctx.frame.atoms.atomic_number)
            throw std::invalid_argument(std::string("GFN0 needs species. ") + atom_field_how_to("atomic_number"));
        auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        std::vector<int> z(n);
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<const Gfn0Element*> elements;
        const auto electrons = basis::resolve_elements(z, charge, elements);
        const auto basis_set = orbitals(elements);
        if (electrons <= 0 || electrons % 2 || electrons / 2 > static_cast<std::int64_t>(basis_set.size()))
        {
            throw std::invalid_argument("GFN0 requires a positive closed-shell "
                                        "occupation within the basis");
        }
        if (basis_set.size() > std::numeric_limits<int>::max() / basis_set.size())
            throw std::length_error("GFN0 dense matrix index overflow");
        const int m = static_cast<int>(basis_set.size());
        const int d = n + 1;
        s.n = n;
        s.m = m;
        s.charge = charge;
        // Subtract a constant multiple of S before orthogonalization.
        // The mean atomic level centers the orbital energies near zero
        // without changing the occupied subspace.
        s.origin = 0.;
        for (const auto& orbital : basis_set)
            s.origin += orbital.self_e / m;
        s.occupied = static_cast<int>(electrons / 2);
        list = ctx.runtime.md.pair_list;
        if (!list || list->num_clusters != (n + kNeighborClusterSize - 1) / kNeighborClusterSize)
            throw std::invalid_argument("GFN0: register a NeighborList covering the molecule");
        list->hooks->require_cluster_pairs();
        const auto& run = ctx.runtime.exec.inherited_units ? *ctx.runtime.exec.inherited_units : ctx.runtime.units;
        const double cutoff = units::convert(list->cutoff, run.physical().length(),
                                             units::PhysicalUnits::from_style("electronic").length()) *
                              units::kAngstromInBohr;
        s.cutoff2 = cutoff * cutoff;
        native.configure(ctx.runtime, ctx.frame, true);
        allocations.reserve(32);
        species = allocate(n, z.data());
        ao = allocate(m, basis_set.data());
        std::vector<int> offsets(n + 1, m);
        for (int mu = m - 1; mu >= 0; --mu)
            offsets[basis_set[mu].atom] = mu;
        s.first_ao = allocate(n + 1, offsets.data());
        s.partners = allocate<int>(n * n);
        s.counts = allocate<int>(n);
        std::vector<PairAtom> pairs;
        setup_pairs(pairs, elements);
        pair = allocate(n, pairs.data());
        std::vector<D4Atom> atoms;
        D4Table data{};
        setup_d4(atoms, elements, data);
        d4 = allocate(n, atoms.data());
        table = allocate(1, &data);
        s.xyz = allocate<double>(3 * n);
        s.grad = allocate<double>(3 * n);
        s.energy = allocate<double>(1);
        s.cn = allocate<double>(n);
        s.dc = allocate<double>(n);
        s.eps = allocate<double>(std::max(m, projection_steps + 2));
        s.error = allocate<int>(1);
        ATV_CUDA_CHECK(cudaMemsetAsync(s.error, 0, sizeof(int), stream));
        for (auto* ptr : {&s.j, &s.jd, &s.eeq})
            *ptr = allocate<double>(d * d);
        for (auto* ptr : {&s.q, &s.qd, &s.adj, &s.ad})
            *ptr = allocate<double>(d);
        for (auto* ptr : {&s.h, &s.overlap, &s.p, &s.w})
            *ptr = allocate<double>(m * m);
        double* pointers[] = {s.j, s.jd, s.q, s.qd, s.adj, s.ad, s.overlap, s.eps};
        batch = allocate(8, pointers);
        pivots = allocate<int>(2 * d);
        // Two LU, one Cholesky, two eigensolver words and a retry flag.
        info = allocate<int>(6);
        library(cublasCreate(&blas));
        library(cublasSetStream(blas, stream));
        constexpr size_t blas_bytes = 4 << 20;
        library(cublasSetWorkspace(blas, allocate<char>(blas_bytes), blas_bytes));
        library(cusolverDnCreate(&solver));
        library(cusolverDnSetStream(solver, stream));
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&retry_stream, cudaStreamNonBlocking));
        eigen.build(m, retry_stream);
        fallback.build([&](int) {
            cudaGraph_t graph{};
            ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            try
            {
                capture_retry(stream);
            }
            catch (...)
            {
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        });
    }

    void capture_retry(cudaStream_t stream)
    {
        graph_capture::splice_conditional(
            stream, retry_stream, cudaGraphCondTypeIf,
            [&](auto handle) { choose_solver<<<grid_size(s.m * s.m), 256, 0, stream>>>(s, info + 3, handle); },
            [&](cudaStream_t body, auto) { eigen.launch(s.m, s.h, s.p, s.eps, body, info + 3); });
    }

    void project(cudaStream_t stream)
    {
        const int m = s.m;
        const int grid = grid_size(m * m);
        int* retry = info + 5;
        ATV_CUDA_CHECK(cudaMemsetAsync(retry, 0, sizeof(int), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(s.eps, 0, (projection_steps + 2) * sizeof(double), stream));
        spectral_bound<<<m, 256, 0, stream>>>(s);
        seed_density<<<grid, 256, 0, stream>>>(s);
        constexpr double one = 1.;
        constexpr double zero = 0.;
        auto square = [&](int columns) {
            library(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, m, columns, &one, s.p, m, &zero, s.w, m));
        };
        for (int step = 0; step <= projection_steps; ++step)
        {
            square(m);
            update_density<<<grid, 256, 0, stream>>>(s, step, retry);
        }
        if (graph_capture::active(stream))
        {
            capture_retry(stream);
        }
        else
        {
            ATV_CUDA_CHECK(fallback.launch(stream));
        }
        // After a retry form U_occ U_occ^T from the sorted eigenvectors.
        square(s.occupied);
        spin_density<<<grid, 256, 0, stream>>>(s, retry);
        // W = (F - origin I) P in the orthogonal basis.
        const double scale = kXtbEvInHartree;
        library(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &scale, s.h, m, s.p, m, &zero, s.w, m));
        band_energy<<<grid_size(m), 256, 0, stream>>>(s);
    }

    // Two independent indefinite bordered systems in a single pivoted batch.
    // getrs returns only argument validation on host. LU status stays on device.
    void solve(bool response, cudaStream_t stream) const
    {
        int d = s.n + 1;
        if (!response)
        {
            ATV_CUDA_CHECK(cudaMemcpyAsync(s.eeq, s.j, d * d * sizeof(double), cudaMemcpyDeviceToDevice, stream));
            library(cublasDgetrfBatched(blas, d, batch, d, pivots, info, 2));
        }
        else
        {
            // H is no longer needed after the orbital force contraction.
            ATV_CUDA_CHECK(cudaMemcpyAsync(s.h, s.adj, d * sizeof(double), cudaMemcpyDeviceToDevice, stream));
        }
        int argument = 0;
        library(cublasDgetrsBatched(blas, CUBLAS_OP_N, d, 1, batch, d, pivots, batch + (response ? 4 : 2), d, &argument,
                                    2));
        library(argument);

        // Refine both the Hamiltonian charges and their adjoint against
        // the unfactored matrix, using the same pivoted LU.
        double* solution = response ? s.adj : s.q;
        eeq_residual<<<d, 128, 0, stream>>>(s, pair, solution, response);
        library(cublasDgetrsBatched(blas, CUBLAS_OP_N, d, 1, batch, d, pivots, batch + 7, d, &argument, 1));
        library(argument);
        const double unit = 1.;
        library(cublasDaxpy(blas, d, &unit, s.eps, 1, solution, 1));
    }

    template <bool Grad>
    void evaluate(Frame frame, const Box& box, cudaStream_t stream)
    {
        int n = s.n;
        int m = s.m;
        int blocks = (n + 127) / 128;
        int rows = (n + 3) / 4;
        dim3 orbitals_grid(n, m);
        ATV_CUDA_CHECK(cudaMemsetAsync(s.energy, 0, sizeof(double), stream));
        if constexpr (Grad)
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(s.grad, 0, 3 * n * sizeof(double), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(s.dc, 0, n * sizeof(double), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(s.adj, 0, (n + 1) * sizeof(double), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(s.ad, 0, (n + 1) * sizeof(double), stream));
        }
        geometry<<<blocks, 128, 0, stream>>>(s, frame, box, species);
        pair_setup<<<rows, 128, 0, stream>>>(s, pair, *list);
        d4_setup<<<rows, 128, 0, stream>>>(s, d4);
        solve(false, stream);
        pair_energy<Grad><<<rows, 128, 0, stream>>>(s, pair, info);
        d4_weights<Grad><<<blocks, 128, 0, stream>>>(s, d4);
        d4_energy<Grad><<<rows, 128, 0, stream>>>(s, d4, table);
        ao_pairs<false><<<orbitals_grid, 128, 0, stream>>>(s, ao);

        library(cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_LOWER, m, batch + 6, m, info + 2, 1));
        const double one = 1;
        auto triangular = [&](double* x, cublasSideMode_t side, cublasOperation_t op) {
            library(cublasDtrsm(blas, side, CUBLAS_FILL_MODE_LOWER, op, CUBLAS_DIAG_NON_UNIT, m, m, &one, s.overlap, m,
                                x, m));
        };
        triangular(s.h, CUBLAS_SIDE_LEFT, CUBLAS_OP_N);
        triangular(s.h, CUBLAS_SIDE_RIGHT, CUBLAS_OP_T);
        // Form the occupied projector directly even for small systems.
        // Roundoff in individual eigenvectors can overwhelm weak couplings
        // that enter the overlap derivative along a nearly planar axis.
        project(stream);
        if constexpr (Grad)
        {
            for (auto* matrix : {s.p, s.w})
            {
                triangular(matrix, CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
                triangular(matrix, CUBLAS_SIDE_RIGHT, CUBLAS_OP_N);
            }
            ao_pairs<true><<<orbitals_grid, 128, 0, stream>>>(s, ao);
            solve(true, stream);
            pair_response<<<rows, 128, 0, stream>>>(s, pair);
            d4_response<<<rows, 128, 0, stream>>>(s, d4);
        }
        validate<<<blocks, 128, 0, stream>>>(s, Grad, info);
        publish<<<blocks, 128, 0, stream>>>(s, frame, Grad);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

GFN0::GFN0(int charge) : charge_(charge) {}
GFN0::GFN0(GFN0&&) noexcept = default;
GFN0::~GFN0() = default;
void GFN0::build(const BuildContext& ctx)
{
    clear_results_();
    auto workspace = std::make_unique<Workspace>();
    workspace->prepare(ctx, charge_);
    work_ = std::move(workspace);
}
void GFN0::launch(const LaunchContext& ctx)
{
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime, ctx.frame);
    if (ctx.forces_requested)
    {
        work_->evaluate<true>(scope.frame(), ctx.runtime.host_box, stream);
    }
    else
    {
        work_->evaluate<false>(scope.frame(), ctx.runtime.host_box, stream);
    }
    scope.publish();
}
void GFN0::on_retrieve(const BuildContext& ctx)
{
    clear_results_();
    int error = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&error, work_->s.error, sizeof(int), cudaMemcpyDeviceToHost));
    if (error)
    {
        constexpr const char* failures[] = {"",
                                            "invalid geometry or changed atomic numbers",
                                            "singular EEQ matrix",
                                            "overlap is not positive definite",
                                            "orbital eigensolver did not converge",
                                            "nonfinite result",
                                            "register a NeighborList covering every molecular pair without the skin"};
        throw std::runtime_error(std::string("GFN0: ") + failures[error]);
    }
    const auto& s = work_->s;
    std::vector<double> charges(s.n);
    ATV_CUDA_CHECK(cudaMemcpy(charges.data(), s.q, s.n * sizeof(double), cudaMemcpyDeviceToHost));
    if (!mutable_standalone_forces_().empty())
    {
        std::vector<double> gradient(3 * s.n);
        ATV_CUDA_CHECK(cudaMemcpy(gradient.data(), s.grad, gradient.size() * sizeof(double), cudaMemcpyDeviceToHost));
        for (int i = 0; i < s.n; ++i)
        {
            for (int k = 0; k < 3; ++k)
                mutable_standalone_forces_()[3 * i + k] = kForceScale * gradient[k * s.n + i];
        }
    }
    double energy = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&energy, s.energy, sizeof(double), cudaMemcpyDeviceToHost));
    set_energy_ev_(energy * units::kHartreeInEv);
    mutable_charges_() = std::move(charges);
    accept_results_(ctx);
}
void GFN0::destroy(const DestroyContext& /*ctx*/) { work_.reset(); }
} // namespace ATV::cuda::semiempirical
