/// @file cuda/semiempirical/gfn1_orbitals.cu
/// @brief GFN1 orbital transformation and accepted occupations.
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "gfn1_workspace.cuh"
#include "ipea_projector.cuh"
#include <cmath>
#include <limits>

namespace ATV::cuda::semiempirical
{
namespace
{
using gfn1::System;
#ifndef ATV_GPU_HIP
enum class OrbitalStep
{
    response,
    thermal,
    projector
};

// Check the projector last. Only that branch can change thermal_steps
// and hence the choice of algorithm for the following iteration. GFN1
// publishes its orbital energies, so it never replaces them by a projector.
__global__ void orbital_gate(System s, OrbitalStep choice, double* reference, double* change,
                             cudaGraphConditionalHandle gate)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto step = s.g.ipea && s.state->thermal_steps < 2 ? OrbitalStep::projector
                      : s.state->response.predicting()       ? OrbitalStep::response
                                                             : OrbitalStep::thermal;
    if (!i)
        cudaGraphSetConditional(gate, static_cast<unsigned>(step == choice));
    if (choice != step || i >= s.shells)
        return;
    if (step == OrbitalStep::response)
    {
        change[i] = s.v[i] - reference[i];
    }
    else
    {
        reference[i] = s.v[i];
    }
}

// Only the changes enter the two trial products. Rounding errors then
// scale with the displacement, even near a self-consistent density.
__global__ void response_columns(int n, const int* shell, const double* change, const double* c, const double* metric,
                                 float* columns, float* scaled, float* dual)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
    {
        columns[i] = static_cast<float>(c[i]);
        scaled[i] = static_cast<float>(change[shell[i % n]] * c[i]);
        dual[i] = static_cast<float>(metric[i]);
    }
}

__global__ void response_change(int n, const double* occ, const double* density, float* change)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        change[i] = static_cast<float>(density[i] - (i % (n + 1) == 0 ? occ[i / n] : 0.));
}

template <bool restore>
__global__ void response_product(int n, const float* change, const double* occ, const double* c, double* result)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    double value = change[i];
    if constexpr (restore)
        value += occ[i % n] * c[i / n + (i % n) * n];
    result[i] = value;
}

#endif

__global__ void identity(int n, double* x, const int* info, int* error)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i && *info)
        atomicCAS(error, 0, -2);
    if (i < n * n)
        x[i] = static_cast<double>(i % (n + 1) == 0);
}

__global__ void inverse_root(System s, const double* u, double* scaled)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n * s.n)
        return;
    double x = s.eps[i / s.n];
    if (!(x > 0) || !isfinite(x))
        atomicCAS(&s.state->error, 0, -2);
    scaled[i] = x > 0 ? u[i] / sqrt(x) : 0;
}
} // namespace

void internal::Gfn1Workspace::product(const double* a, const double* b, double* result, cublasOperation_t left,
                                      cublasOperation_t right, double alpha, double beta, cublasHandle_t handle) const
{
    const int n = s.n;
    check_blas(cublasDgemm(handle ? handle : blas, left, right, n, n, n, &alpha, a, n, b, n, &beta, result, n));
}

internal::Gfn1Workspace::Gfn1Workspace() = default;
internal::Gfn1Workspace::~Gfn1Workspace()
{
    if (cholesky)
        cusolverDnDestroy(cholesky);
    if (solver)
        cusolverDnDestroy(solver);
    if (blas)
        cublasDestroy(blas);
    if (orbital_stream)
        cudaStreamDestroy(orbital_stream);
    for (auto* ptr : allocations)
        cudaFree(ptr);
}

void internal::Gfn1Workspace::setup_solver(int pairs, cudaStream_t stream)
{
#ifndef ATV_GPU_HIP
    const int n = s.n;
    check_solver(cusolverDnCreate(&solver));
    check_solver(cusolverDnSetStream(solver, stream));
    factor_batch = allocate(1, &u);
    if (n > linalg::EigenSolver::jacobi_limit)
    {
        reference_shifts = allocate<double>(s.shells);
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&orbital_stream, cudaStreamNonBlocking));
        check_solver(cusolverDnSetStream(solver, orbital_stream));
        if (s.g.ipea)
        {
            projector = std::make_unique<IpeaProjector>();
            projector->prepare(pairs, allocate<Purification>(1), allocate<Column>(n), allocate<char>(blas_bytes),
                               blas_bytes);
        }
    }
#endif
}
void internal::Gfn1Workspace::setup_cholesky(cudaStream_t stream)
{
    const int n = s.n;
    check_solver(cusolverDnCreate(&cholesky));
    check_solver(cusolverDnSetStream(cholesky, stream));
    check_solver(cusolverDnDpotrf_bufferSize(cholesky, CUBLAS_FILL_MODE_LOWER, n, u, n, &factor_size));
    factor_work = allocate<double>(factor_size);
}

void internal::Gfn1Workspace::orthogonalize(cudaStream_t stream)
{
#ifndef ATV_GPU_HIP
    if (solver)
    {
        interactions().orthogonalize(solver, blas, s.g.overlap, u, factor_batch, x, info, &s.state->error, stream);
        return;
    }
#endif
    if (cholesky)
    {
        const int n = s.n;
        ATV_CUDA_CHECK(cudaMemcpyAsync(u, s.g.overlap, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        check_solver(cusolverDnDpotrf(cholesky, CUBLAS_FILL_MODE_LOWER, n, u, n, factor_work, factor_size, info));
        identity<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n, x, info, &s.state->error);
        const double one = 1.;
        check_blas(cublasDtrsm(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, n, n,
                               &one, u, n, x, n));
    }
    else
    {
        eigen.launch(s.n, s.g.overlap, u, s.eps, stream, info, &s.state->error);
        inverse_root<<<grid_size(s.n * s.n), kDefaultBlock, 0, stream>>>(s, u, tmp);
        product(tmp, u, x, CUBLAS_OP_N, CUBLAS_OP_T);
    }
}

// The eigensolver inside the loop rotates from the columns of X and takes
// longest when they are far from eigenvectors. The library is faster on
// such a matrix, but above order 512 it waits on the host and cannot be
// captured. So solve the first Hamiltonian here, before the loop.
void internal::Gfn1Workspace::start_basis(cudaStream_t stream)
{
    interactions().hamiltonian(s.q, s.g.gamma, s.cubic, s.ao_shell, s.g.overlap, s.g.h0, s.v, h, stream);
    product(h, x, tmp);
    product(x, tmp, orth, CUBLAS_OP_T);
    dense.launch(cholesky ? cholesky : solver, s.n, orth, s.eps, &s.state->eigen_info, stream);
    product(x, orth, c);
    ATV_CUDA_CHECK(cudaMemcpyAsync(x, c, sizeof(double) * s.n * s.n, cudaMemcpyDeviceToDevice, stream));
}

void internal::Gfn1Workspace::diagonalize(cudaStream_t stream)
{
#ifndef ATV_GPU_HIP
    if (orbital_stream && loop.spectrum_step() != gfn1::SpectrumStep::diagonalize)
    {
        // The charge seeds run on the main stream, without a choice of solver.
        auto bind = [this](cudaStream_t target) {
            check_blas(cublasSetStream(blas, target));
            check_blas(cublasSetWorkspace(blas, blas_scratch, blas_bytes));
        };
        bind(stream);
        solve_orbitals(stream, false);
        bind(orbital_stream);
        return;
    }
    if (orbital_stream)
    {
        for (auto step : {OrbitalStep::response, OrbitalStep::thermal, OrbitalStep::projector})
        {
            if (step == OrbitalStep::projector && !projector)
                continue;
            graph_capture::splice_conditional(
                stream, orbital_stream, cudaGraphCondTypeIf,
                [&](auto gate) {
                    orbital_gate<<<grid_size(s.shells), kDefaultBlock, 0, stream>>>(s, step, reference_shifts, h, gate);
                },
                [&](auto lane, auto) {
                    if (step == OrbitalStep::response)
                    {
                        predict_charges(lane);
                    }
                    else
                    {
                        solve_orbitals(lane, step == OrbitalStep::projector);
                    }
                });
        }
        return;
    }
#endif
    solve_orbitals(stream, false);
}

#ifndef ATV_GPU_HIP
void internal::Gfn1Workspace::predict_charges(cudaStream_t stream) const
{
    // Only shell shifts change within SCC. H is scratch for the change
    // and the two moments that enforce a constant electron count.
    const int n = s.n;
    const auto blocks = grid_size(n * n);
    // Each unused double matrix holds two float matrices. The shell
    // changes and moments fit in the first half of H on this path.
    auto* scaled = reinterpret_cast<float*>(tmp);
    auto* dual = scaled + n * n;
    auto* columns = reinterpret_cast<float*>(h) + n * n;
    auto* delta = reinterpret_cast<float*>(w);
    response_columns<<<blocks, kDefaultBlock, 0, stream>>>(n, s.ao_shell, h, c, u, columns, scaled, dual);
    constexpr float one = 1.f;
    constexpr float zero = 0.f;
    check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dual, n, scaled, n, &zero, delta, n));
    response_product<false><<<blocks, kDefaultBlock, 0, stream>>>(n, delta, nullptr, nullptr, orth);
    fermi_response(n, width, s.eps, s.occ, orth, h + s.shells, w, stream);
    // Restore the exact reference diag(f) C^T before reducing the
    // column dot products of D C^T and (SC)^T in double precision.
    response_change<<<blocks, kDefaultBlock, 0, stream>>>(n, s.occ, w, scaled);
    check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, scaled, n, columns, n, &zero, delta, n));
    response_product<true><<<blocks, kDefaultBlock, 0, stream>>>(n, delta, s.occ, c, tmp);
    populations().excess(s.shells, s.offset, s.neutral, tmp, u, s.out, stream);
}
#endif

void internal::Gfn1Workspace::solve_orbitals(cudaStream_t stream, [[maybe_unused]] bool purify)
{
    product(h, x, tmp);
    product(x, tmp, orth, CUBLAS_OP_T);
    if (loop.spectrum_step() != gfn1::SpectrumStep::diagonalize)
    {
        predict(stream);
        populations().excess(s.shells, s.offset, s.neutral, p, s.g.overlap, s.out, stream);
        return;
    }
    if (newton && cholesky)
    {
        // Each Newton step moves the spectrum too far for a warm start.
        dense.launch(cholesky, s.n, orth, s.eps, &s.state->eigen_info, stream);
        populations().fill(s.eps, s.occ, &s.state->entropy, stream);
        product(x, orth, c);
        product(s.g.overlap, c, w);
        populations().density(blas, c, s.occ, nullptr, tmp, p, stream);
        populations().excess(s.shells, s.offset, s.neutral, p, s.g.overlap, s.out, stream);
        return;
    }
    auto solve = [this](cudaStream_t current, cublasHandle_t handle) {
        eigen.launch(s.n, orth, u, s.eps, current, info, &s.state->error);
        populations().fill(s.eps, s.occ, &s.state->entropy, current);
        product(x, u, c, CUBLAS_OP_N, CUBLAS_OP_N, 1., 0., handle);
        // Reuse the last complete eigenbasis across thermal solves.
        // One Newton step on C^T S C repairs the orthogonality of X.
        // Save (SC)^T in the space previously used by the eigenvectors.
        product(c, s.g.overlap, u, CUBLAS_OP_T, CUBLAS_OP_N, 1., 0., handle);
        product(u, c, orth, CUBLAS_OP_N, CUBLAS_OP_N, 1., 0., handle);
        ATV_CUDA_CHECK(cudaMemcpyAsync(x, c, sizeof(double) * s.n * s.n, cudaMemcpyDeviceToDevice, current));
        product(c, orth, x, CUBLAS_OP_N, CUBLAS_OP_N, -0.5, 1.5, handle);
    };
#ifndef ATV_GPU_HIP
    if (purify)
    {
        auto invert = [this, stream](int* failed) {
            interactions().orthogonalize(solver, blas, c, u, factor_batch, tmp, info, failed, stream);
        };
        auto transform = [this] { product(x, u, c); };
        projector->record(stream, blas, s.n, width, orth, u, tmp, c, s.occ, &s.state->entropy, invert, transform, solve,
                          &s.state->previous_residual, &s.state->predictor, &s.state->thermal_steps);
    }
    else
#endif
    {
        solve(stream, blas);
    }
    if (newton)
        product(s.g.overlap, c, w);
    populations().density(blas, c, s.occ, nullptr, tmp, p, stream);
    populations().excess(s.shells, s.offset, s.neutral, p, s.g.overlap, s.out, stream);
    if (s.g.ipea)
    {
        interactions().electronic_energy(s.out, s.g.gamma, s.cubic, p, s.g.h0, width, &s.state->entropy, s.charges,
                                         &s.state->internal, &s.state->energy, stream);
    }
}

void GFN1::retrieve_orbitals_()
{
    const auto& s = work_->s;
    std::vector<double> orbitals(2 * s.n);
    ATV_CUDA_CHECK(cudaMemcpy(orbitals.data(), s.occ, orbitals.size() * sizeof(double), cudaMemcpyDeviceToHost));
    orbitals_ = std::move(orbitals);
    n_alpha_ = work_->n_alpha;
}

std::span<const double> GFN1::last_orbital_energies() const
{
    // Standalone Frame validation may fail before build() runs.
    if (std::isnan(last_energy()))
        return {};
    return std::span<const double>(orbitals_).subspan(orbitals_.size() / 2);
}
double GFN1::last_homo_lumo_gap() const
{
    const auto levels = last_orbital_energies();
    if (n_alpha_ == 0 || n_alpha_ >= levels.size())
        return std::numeric_limits<double>::quiet_NaN();
    return levels[n_alpha_] - levels[n_alpha_ - 1];
}
} // namespace ATV::cuda::semiempirical
