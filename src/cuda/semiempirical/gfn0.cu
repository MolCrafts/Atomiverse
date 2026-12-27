/// @file cuda/semiempirical/gfn0.cu
/// @brief Single-pass GFN0 with separate Hamiltonian and D4 response solves.
#include "../../cpu/semiempirical/gfn0_basis.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/dftd4_tables.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/linalg/eigen_solver.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include <algorithm>
#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <limits>
#include <utility>

namespace ATV::cuda::semiempirical {
namespace {
using namespace ATV::cpu::semiempirical::basis_data;
struct System {
    int n, m, charge, occupied;
    double *xyz, *grad, *energy, *cn, *dc;
    double *j, *q, *adj, *jd, *qd, *ad;
    double *h, *overlap, *p, *w, *eps;
    int* error;
};

#include "gfn0_ao.cuh"
#include "gfn0_pairs.cuh"
#include "gfn0_projector.cuh"

// D4 also uses PairDistance and the CN constants.
#include "gfn0_d4.cuh"

__global__ void geometry(System s, Frame f, const int* species) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n)
        return;
    const auto& a = f.atoms;
    s.xyz[i] = load_position(a.x, a.x_corr, i) * units::kAngstromInBohr;
    s.xyz[s.n + i] = load_position(a.y, a.y_corr, i) * units::kAngstromInBohr;
    s.xyz[2 * s.n + i] =
        load_position(a.z, a.z_corr, i) * units::kAngstromInBohr;
    if (species[i] != a.atomic_number[i] || !isfinite(s.xyz[i])
        || !isfinite(s.xyz[s.n + i]) || !isfinite(s.xyz[2 * s.n + i]))
        atomicCAS(s.error, 0, 1);
}

__global__ void check_info(int* error, const int* info, int code) {
    if (*info)
        atomicCAS(error, 0, code);
}

template <bool Grad>
__global__ void occupied_levels(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.occupied && !*s.error)
        atomicAdd(s.energy, 2 * s.eps[i] * kGfn0EvToAu);
    if constexpr (Grad)
        if (i < s.m * s.occupied)
            s.w[i] = *s.error ? 0.0 : s.h[i] * s.eps[i / s.m] * kGfn0EvToAu;
}

__global__ void validate(System s, bool forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.n
        && (!isfinite(*s.energy) || !isfinite(s.q[i])
            || (forces
                && (!isfinite(s.grad[i]) || !isfinite(s.grad[s.n + i])
                    || !isfinite(s.grad[2 * s.n + i])))))
        atomicCAS(s.error, 0, 5);
}
__global__ void publish(System s, Frame frame, bool forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error)
        return;
    if (i == 0)
        frame.scalars->energy += *s.energy * units::kHartreeInEv;
    frame.atoms.charge[i] = s.q[i];
    if (forces) {
        constexpr double scale = -units::kHartreeInEv * units::kAngstromInBohr;
        add_force_owned(frame.atoms.fx, i, scale * s.grad[i],
                        frame.force_fault);
        add_force_owned(frame.atoms.fy, i, scale * s.grad[s.n + i],
                        frame.force_fault);
        add_force_owned(frame.atoms.fz, i, scale * s.grad[2 * s.n + i],
                        frame.force_fault);
    }
}

void library(int status) {
    if (status)
        throw std::runtime_error("GFN0 CUDA linear algebra failure "
                                 + std::to_string(status));
}
} // namespace

struct GFN0::Workspace {
    System s{};
    unit_boundary::ElectronicFrame native;
    std::vector<void*> allocations;
    cublasHandle_t blas{};
    cusolverDnHandle_t solver{};
    linalg::EigenSolver eigen;
    int *pivots, *info, *species;
    double** batch;
    Orbital* ao;
    PairAtom* pair;
    D4Atom* d4;
    D4Table* table;

    ~Workspace() {
        if (solver)
            cusolverDnDestroy(solver);
        if (blas)
            cublasDestroy(blas);
        for (auto ptr : allocations)
            cudaFree(ptr);
    }
    template <class T>
    T* allocate(size_t count, const T* initial = nullptr) {
        T* ptr = nullptr;
        ATV_CUDA_CHECK(device_malloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        if (initial)
            ATV_CUDA_CHECK(cudaMemcpy(ptr, initial, count * sizeof(T),
                                      cudaMemcpyHostToDevice));
        return ptr;
    }

    void prepare(const BuildContext& ctx, int charge) {
        const int n = ctx.frame.n_atoms();
        if (n <= 0 || !ctx.frame.atoms.charge)
            throw std::invalid_argument(
                "GFN0 requires a nonempty Frame with charges");
        if (!ctx.frame.atoms.atomic_number)
            throw std::invalid_argument(std::string("GFN0 needs species. ")
                                        + atom_field_how_to("atomic_number"));
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        std::vector<int> z(n);
        ATV_CUDA_CHECK(cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number,
                                       n * sizeof(int), cudaMemcpyDeviceToHost,
                                       stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<const Gfn0Element*> elements;
        const auto electrons = basis::resolve_elements(z, charge, elements);
        const auto basis_set = orbitals(elements);
        if (electrons <= 0 || electrons % 2
            || electrons / 2 > static_cast<std::int64_t>(basis_set.size()))
            throw std::invalid_argument("GFN0 requires a positive closed-shell "
                                        "occupation within the basis");
        if (basis_set.size()
            > std::numeric_limits<int>::max() / basis_set.size())
            throw std::length_error("GFN0 dense matrix index overflow");
        const int m = basis_set.size(), d = n + 1;
        s.n = n;
        s.m = m;
        s.charge = charge;
        s.occupied = electrons / 2;
        native.configure(ctx.runtime, ctx.frame, true);
        allocations.reserve(32);
        species = allocate(n, z.data());
        ao = allocate(m, basis_set.data());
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
        s.eps = allocate<double>(m);
        s.error = allocate<int>(1);
        ATV_CUDA_CHECK(cudaMemsetAsync(s.error, 0, sizeof(int), stream));
        for (auto ptr : {&s.j, &s.jd})
            *ptr = allocate<double>(d * d);
        for (auto ptr : {&s.q, &s.qd, &s.adj, &s.ad})
            *ptr = allocate<double>(d);
        for (auto ptr : {&s.h, &s.overlap, &s.p, &s.w})
            *ptr = allocate<double>(m * m);
        double* pointers[] = {s.j, s.jd, s.q, s.qd, s.adj, s.ad, s.overlap};
        batch = allocate(7, pointers);
        pivots = allocate<int>(2 * d);
        info = allocate<int>(6);
        library(cublasCreate(&blas));
        library(cublasSetStream(blas, stream));
        constexpr size_t blas_bytes = 4 << 20;
        library(
            cublasSetWorkspace(blas, allocate<char>(blas_bytes), blas_bytes));
        library(cusolverDnCreate(&solver));
        library(cusolverDnSetStream(solver, stream));
        eigen.build(m, s.p, s.eps, stream);
    }

    // Two independent indefinite bordered systems in a single pivoted batch.
    // getrs returns only argument validation on host. LU status stays on device.
    void solve(bool response, cudaStream_t stream) {
        int d = s.n + 1;
        if (!response) {
            library(cublasDgetrfBatched(blas, d, batch, d, pivots, info, 2));
            check_info<<<1, 1, 0, stream>>>(s.error, info, 2);
            check_info<<<1, 1, 0, stream>>>(s.error, info + 1, 2);
        }
        int argument = 0;
        library(cublasDgetrsBatched(blas, CUBLAS_OP_N, d, 1, batch, d, pivots,
                                    batch + (response ? 4 : 2), d, &argument,
                                    2));
        library(argument);
    }

    template <bool Grad>
    void evaluate(Frame frame, cudaStream_t stream) {
        int n = s.n, m = s.m, o = s.occupied;
        int blocks = (n + 127) / 128, rows = (n + 3) / 4;
        dim3 orbitals_grid((m + 3) / 4, m);
        ATV_CUDA_CHECK(cudaMemsetAsync(s.energy, 0, sizeof(double), stream));
        if constexpr (Grad) {
            ATV_CUDA_CHECK(
                cudaMemsetAsync(s.grad, 0, 3 * n * sizeof(double), stream));
            ATV_CUDA_CHECK(
                cudaMemsetAsync(s.dc, 0, n * sizeof(double), stream));
            ATV_CUDA_CHECK(
                cudaMemsetAsync(s.adj, 0, (n + 1) * sizeof(double), stream));
            ATV_CUDA_CHECK(
                cudaMemsetAsync(s.ad, 0, (n + 1) * sizeof(double), stream));
        }
        geometry<<<blocks, 128, 0, stream>>>(s, frame, species);
        pair_setup<<<rows, 128, 0, stream>>>(s, pair);
        d4_setup<<<blocks, 128, 0, stream>>>(s, d4);
        solve(false, stream);
        pair_energy<Grad><<<rows, 128, 0, stream>>>(s, pair);
        d4_weights<Grad><<<blocks, 128, 0, stream>>>(s, d4);
        d4_energy<Grad><<<blocks, 128, 0, stream>>>(s, d4, table);
        ao_pairs<false><<<orbitals_grid, 128, 0, stream>>>(s, ao);

        library(cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_LOWER, m,
                                        batch + 6, m, info + 2, 1));
        check_info<<<1, 1, 0, stream>>>(s.error, info + 2, 3);
        const double one = 1, two = 2, zero = 0;
        System matrices = s;
        auto triangular = [&](cublasSideMode_t side, cublasOperation_t op) {
            library(cublasDtrsm(blas, side, CUBLAS_FILL_MODE_LOWER, op,
                                CUBLAS_DIAG_NON_UNIT, m, m, &one,
                                matrices.overlap, m, matrices.h, m));
        };
        triangular(CUBLAS_SIDE_LEFT, CUBLAS_OP_N);
        triangular(CUBLAS_SIDE_RIGHT, CUBLAS_OP_T);
        if (m > linalg::EigenSolver::jacobi_limit) {
            static_assert(projection_steps + 2
                          <= linalg::EigenSolver::jacobi_limit);
            const int grid = (m * m - 1) / 256 + 1;
            int* retry = info + 5;
            ATV_CUDA_CHECK(cudaMemsetAsync(retry, 0, sizeof(int), stream));
            ATV_CUDA_CHECK(cudaMemsetAsync(
                s.eps, 0, (projection_steps + 2) * sizeof(double), stream));
            spectral_bound<<<m, 256, 0, stream>>>(s);
            seed_density<<<grid, 256, 0, stream>>>(s);
            auto square = [&](int columns) {
                library(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                    m, columns, &one, s.p, m, &zero, s.w, m));
            };
            for (int step = 0; step <= projection_steps; ++step) {
                square(m);
                update_density<<<grid, 256, 0, stream>>>(s, step, retry);
            }
            // With a small or vanishing gap SP2 may not separate the frontier.
            // In that case replace P with sorted vectors, then recover Uo Uo^T.
            eigen.launch(m, s.h, s.p, s.eps, stream, info + 3, nullptr, retry);
            check_info<<<1, 1, 0, stream>>>(s.error, info + 3, 4);
            check_info<<<1, 1, 0, stream>>>(s.error, info + 4, 4);
            square(o);
            spin_density<<<grid, 256, 0, stream>>>(s, retry);
            // W = F P in the orthogonal basis. Its trace is the band energy.
            const double scale = kGfn0EvToAu;
            library(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &scale,
                                s.h, m, s.p, m, &zero, s.w, m));
            band_energy<<<(m + 255) / 256, 256, 0, stream>>>(s);
            if constexpr (Grad) {
                for (auto matrix : {s.p, s.w}) {
                    matrices.h = matrix;
                    triangular(CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
                    triangular(CUBLAS_SIDE_RIGHT, CUBLAS_OP_N);
                }
            }
        } else {
            eigen.launch(m, matrices.h, matrices.p, s.eps, stream, info + 3);
            check_info<<<1, 1, 0, stream>>>(s.error, info + 3, 4);
            check_info<<<1, 1, 0, stream>>>(s.error, info + 4, 4);
            // Keep the eigenvectors in place and reuse the input for density.
            std::swap(matrices.h, matrices.p);
            if constexpr (Grad)
                triangular(CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
            occupied_levels<Grad>
                <<<((Grad ? m * o : o) + 255) / 256, 256, 0, stream>>>(
                    matrices);
            if constexpr (Grad) {
                // C now occupies H. Recycle the Cholesky storage for W.
                library(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                    m, o, &two, matrices.h, m, &zero,
                                    matrices.p, m));
                library(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, m, o,
                                    &two, matrices.w, m, matrices.h, m, &zero,
                                    matrices.overlap, m));
                matrices.w = matrices.overlap;
            }
        }
        if constexpr (Grad) {
            ao_pairs<true><<<orbitals_grid, 128, 0, stream>>>(matrices, ao);
            solve(true, stream);
            pair_response<<<rows, 128, 0, stream>>>(s, pair);
            d4_response<<<blocks, 128, 0, stream>>>(s, d4);
        }
        validate<<<blocks, 128, 0, stream>>>(s, Grad);
        publish<<<blocks, 128, 0, stream>>>(s, frame, Grad);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

GFN0::GFN0(int charge) : charge(charge) {}
GFN0::GFN0(GFN0&&) noexcept = default;
GFN0::~GFN0() = default;
void GFN0::build(const BuildContext& ctx) {
    auto workspace = std::make_unique<Workspace>();
    workspace->prepare(ctx, charge);
    work_ = std::move(workspace);
}
void GFN0::launch(const LaunchContext& ctx) {
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    unit_boundary::ElectronicFrame::Scope scope(work_->native, ctx.runtime,
                                                ctx.frame);
    if (with_forces && ctx.forces_requested)
        work_->evaluate<true>(scope.frame(), stream);
    else
        work_->evaluate<false>(scope.frame(), stream);
    scope.publish();
}
void GFN0::on_retrieve(const BuildContext&) {
    int error;
    ATV_CUDA_CHECK(cudaMemcpy(&error, work_->s.error, sizeof(int),
                              cudaMemcpyDeviceToHost));
    if (error) {
        constexpr const char* failures[] = {
            "",
            "invalid geometry or changed atomic numbers",
            "singular EEQ matrix",
            "overlap is not positive definite",
            "Jacobi eigensolver did not converge",
            "nonfinite result"};
        throw std::runtime_error(std::string("GFN0: ") + failures[error]);
    }
    ATV_CUDA_CHECK(cudaMemcpy(&energy_, work_->s.energy, sizeof(double),
                              cudaMemcpyDeviceToHost));
    energy_ *= units::kHartreeInEv;
}
void GFN0::destroy(const DestroyContext&) { work_.reset(); }
} // namespace ATV::cuda::semiempirical
