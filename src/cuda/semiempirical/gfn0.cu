/// @file cuda/semiempirical/gfn0.cu
/// @brief Single-pass GFN0 with separate Hamiltonian and D4 response solves.
#include "../../cpu/semiempirical/gfn0_basis.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/dftd4_tables.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "atomiverse/cuda/units/electronic_frame.cuh"
#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <limits>

namespace ATV::cuda::semiempirical {
namespace {
using namespace ATV::cpu::semiempirical::basis_data;
// dE/dR [Hartree/Bohr] to force [eV/Å].
constexpr double kForceScale = -units::kHartreeInEv * units::kAngstromInBohr;
struct System {
    int n, m, charge, occupied;
    double *xyz, *grad, *energy, *cn, *dc;
    double *j, *q, *adj, *jd, *qd, *ad;
    double *h, *overlap, *p, *w, *eps;
    int* error;
};

#include "gfn0_ao.cuh"
#include "gfn0_pairs.cuh"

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

// Round-robin Jacobi above the batched library range. All supported bases
// have even order. Disjoint rotations update two columns (A and U), then
// two rows (A) per task. Global scratch removes the shared-memory order limit.
__global__ void diagonalize(System s, double* rotation, double* values,
                            int* indices) {
    int m = s.m, half = m / 2, t = threadIdx.x;
    // Always define the radix-sort inputs, including the failure path.
    for (int i = t; i < m; i += blockDim.x) {
        values[i] = 0;
        indices[i] = i;
    }
    if (*s.error)
        return;
    for (int k = t; k < m * m; k += blockDim.x)
        s.p[k] = (k % (m + 1) == 0);
    __syncthreads();
    for (int sweep = 0; sweep < 100; ++sweep) {
        bool changed = false;
        for (int round = 0; round < m - 1; ++round) {
            for (int pair = t; pair < half; pair += blockDim.x) {
                int i = pair ? (round + pair) % (m - 1) : m - 1;
                int j = (round - pair + m - 1) % (m - 1);
                double x = s.h[i + i * m], y = s.h[j + j * m],
                       b = s.h[i + j * m];
                double tangent = 0;
                if (fabs(b) > 2.e-16 * fmax(1., fabs(x) + fabs(y))) {
                    double d = 0.5 * (y - x);
                    tangent = b / (d + copysign(hypot(d, b), d));
                    changed = true;
                }
                double c = 1 / sqrt(1 + tangent * tangent);
                rotation[pair] = c;
                rotation[pair + half] = c * tangent;
            }
            __syncthreads();
            for (int pass = 0; pass < 2; ++pass) {
                for (int task = t; task < half * m; task += blockDim.x) {
                    int pair = task / m, k = task % m;
                    int i = pair ? (round + pair) % (m - 1) : m - 1;
                    int j = (round - pair + m - 1) % (m - 1);
                    double c = rotation[pair], sn = rotation[pair + half];
                    if (sn == 0)
                        continue;
                    int a = pass ? i + k * m : k + i * m;
                    int b = pass ? j + k * m : k + j * m;
                    double u = s.h[a], v = s.h[b];
                    s.h[a] = c * u - sn * v;
                    s.h[b] = sn * u + c * v;
                    if (!pass) {
                        u = s.p[a];
                        v = s.p[b];
                        s.p[a] = c * u - sn * v;
                        s.p[b] = sn * u + c * v;
                    }
                }
                __syncthreads();
            }
        }
        if (!__syncthreads_or(changed)) {
            for (int i = t; i < m; i += blockDim.x) {
                values[i] = s.h[i + i * m];
            }
            return;
        }
    }
    if (!t)
        atomicCAS(s.error, 0, 4);
}

__global__ void reorder(System s, const int* order) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m * s.m && !*s.error)
        s.h[i] = s.p[i % s.m + s.m * order[i / s.m]];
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
        add_force_owned(frame.atoms.fx, i, kForceScale * s.grad[i],
                        frame.force_fault);
        add_force_owned(frame.atoms.fy, i, kForceScale * s.grad[s.n + i],
                        frame.force_fault);
        add_force_owned(frame.atoms.fz, i, kForceScale * s.grad[2 * s.n + i],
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
    syevjInfo_t params{};
    int *pivots, *info, *species, *indices{}, *order{};
    double **batch, *scratch{}, *rotation{}, *values{};
    int scratch_size{};
    size_t bytes{};
    Orbital* ao;
    PairAtom* pair;
    D4Atom* d4;
    D4Table* table;

    ~Workspace() {
        if (params)
            cusolverDnDestroySyevjInfo(params);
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
        info = allocate<int>(4);
        library(cublasCreate(&blas));
        library(cublasSetStream(blas, stream));
        constexpr size_t blas_bytes = 4 << 20;
        library(
            cublasSetWorkspace(blas, allocate<char>(blas_bytes), blas_bytes));
        library(cusolverDnCreate(&solver));
        library(cusolverDnSetStream(solver, stream));
        if (m <= 32) {
            library(cusolverDnCreateSyevjInfo(&params));
            library(cusolverDnXsyevjSetSortEig(params, 1));
            library(cusolverDnDsyevjBatched_bufferSize(
                solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m,
                s.h, m, s.eps, &scratch_size, params, 1));
            scratch = allocate<double>(scratch_size);
        } else {
            rotation = allocate<double>(m);
            values = allocate<double>(m);
            indices = allocate<int>(m);
            order = allocate<int>(m);
            ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                nullptr, bytes, values, s.eps, indices, order, m, 0, 64,
                stream));
            scratch = allocate<double>((bytes + 7) / 8);
        }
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
        auto triangular = [&](cublasSideMode_t side, cublasOperation_t op) {
            library(cublasDtrsm(blas, side, CUBLAS_FILL_MODE_LOWER, op,
                                CUBLAS_DIAG_NON_UNIT, m, m, &one, s.overlap, m,
                                s.h, m));
        };
        triangular(CUBLAS_SIDE_LEFT, CUBLAS_OP_N);
        triangular(CUBLAS_SIDE_RIGHT, CUBLAS_OP_T);
        if (params) {
            library(cusolverDnDsyevjBatched(
                solver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, m,
                s.h, m, s.eps, scratch, scratch_size, info + 3, params, 1));
            check_info<<<1, 1, 0, stream>>>(s.error, info + 3, 4);
        } else {
            diagonalize<<<1, 256, 0, stream>>>(s, rotation, values, indices);
            ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                scratch, bytes, values, s.eps, indices, order, m, 0, 64,
                stream));
            reorder<<<(m * m + 255) / 256, 256, 0, stream>>>(s, order);
        }
        if constexpr (Grad)
            triangular(CUBLAS_SIDE_LEFT, CUBLAS_OP_T);
        occupied_levels<Grad>
            <<<((Grad ? m * o : o) + 255) / 256, 256, 0, stream>>>(s);
        if constexpr (Grad) {
            // C now occupies H. Recycle the Cholesky storage for W.
            library(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, m, o,
                                &two, s.h, m, &zero, s.p, m));
            library(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, m, o, &two,
                                s.w, m, s.h, m, &zero, s.overlap, m));
            System density = s;
            density.w = s.overlap;
            ao_pairs<true><<<orbitals_grid, 128, 0, stream>>>(density, ao);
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
    if (ctx.forces_requested)
        work_->evaluate<true>(scope.frame(), stream);
    else
        work_->evaluate<false>(scope.frame(), stream);
    scope.publish();
}
void GFN0::on_retrieve(const BuildContext& ctx) {
    clear_results_();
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
    const auto& s = work_->s;
    std::vector<double> charges(s.n);
    ATV_CUDA_CHECK(cudaMemcpy(charges.data(), s.q, s.n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    if (!standalone_forces_.empty()) {
        std::vector<double> gradient(3 * s.n);
        ATV_CUDA_CHECK(cudaMemcpy(gradient.data(), s.grad,
                                  gradient.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        for (int i = 0; i < s.n; ++i)
            for (int k = 0; k < 3; ++k)
                standalone_forces_[3 * i + k] =
                    kForceScale * gradient[k * s.n + i];
    }
    ATV_CUDA_CHECK(
        cudaMemcpy(&energy_, s.energy, sizeof(double), cudaMemcpyDeviceToHost));
    energy_ *= units::kHartreeInEv;
    charges_ = std::move(charges);
    accept_results_(ctx);
}
void GFN0::destroy(const DestroyContext&) { work_.reset(); }
} // namespace ATV::cuda::semiempirical
