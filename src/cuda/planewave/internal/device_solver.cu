/// @file cuda/planewave/internal/device_solver.cu
/// @brief Device-resident plane-wave band solver (block Davidson).
///
/// Follows cpu/planewave/internal/davidson.cpp step for step: same subspace
/// initialization (shared host helper), same preconditioner and residual
/// policy, eigenpairs ascending. The per-G hot loops run as CUDA kernels;
/// subspace algebra runs as cuBLAS ZGEMM/ZGEMV on column-major matrices whose
/// column j is subspace vector j; the dense subspace eigenproblem runs as
/// bounded device sweeps following cpu/planewave/internal/pw_subspace.cpp
/// jacobi_eigh_hermitian, restricted to the active leading principal block.

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ATV {
namespace cuda {
namespace pw {
namespace internal {

static_assert(std::is_same<AccReal, double>::value,
              "cuda::pw requires ATV_REAL=double (cuFFT Z2Z path, matching "
              "the CPU PW solver which always runs FFTW in double)");

namespace {

constexpr int kBlock = 256;

inline void check_cufft(cufftResult r, const char* what) {
    if (r != CUFFT_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuFFT error in ") + what
                                 + ": " + std::to_string(r));
}

inline void check_cublas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuBLAS error in ") + what
                                 + ": " + std::to_string(s));
}

inline int n_blocks(int n) { return (n + kBlock - 1) / kBlock; }

// ── Kernels ──────────────────────────────────────────────────────────

__global__ void k_scatter(const cufftDoubleComplex* __restrict__ psi,
                          const int* __restrict__ idx, int ng,
                          cufftDoubleComplex* __restrict__ grid, int nr = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng)
        grid[size_t(blockIdx.y) * nr + idx[i]] =
            psi[size_t(blockIdx.y) * ng + i];
}

__global__ void k_mul_veff(cufftDoubleComplex* __restrict__ grid,
                           const double* __restrict__ veff, int nr,
                           double inv_nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) {
        double v = veff[i] * inv_nr;
        grid += size_t(blockIdx.y) * nr;
        grid[i].x *= v;
        grid[i].y *= v;
    }
}

/// hpsi[i] = grid[idx[i]] + T(G_i)·psi[i] (grid already normalized)
__global__ void k_gather_combine(const cufftDoubleComplex* __restrict__ grid,
                                 const int* __restrict__ idx,
                                 const double* __restrict__ tg,
                                 const cufftDoubleComplex* __restrict__ psi,
                                 int ng, cufftDoubleComplex* __restrict__ hpsi,
                                 int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        grid += size_t(blockIdx.y) * nr;
        psi += size_t(blockIdx.y) * ng;
        hpsi += size_t(blockIdx.y) * ng;
        cufftDoubleComplex g = grid[idx[i]];
        hpsi[i].x = g.x + tg[i] * psi[i].x;
        hpsi[i].y = g.y + tg[i] * psi[i].y;
    }
}

__global__ void k_accum_density(const cufftDoubleComplex* __restrict__ grid,
                                double scale, int nr, double* __restrict__ rho,
                                const double* occupation = nullptr,
                                int bands = 1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr)
        return;
    double density = rho[i];
    for (int band = 0; band < bands; ++band) {
        const auto value = grid[size_t(band) * nr + i];
        const double weight = occupation ? scale * occupation[band] : scale;
        density += weight * (value.x * value.x + value.y * value.y);
    }
    rho[i] = density;
}

__global__ void k_scale_cols(cufftDoubleComplex* __restrict__ c,
                             const double* __restrict__ d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c += size_t(blockIdx.y) * n;
        c[i].x *= d[i];
        c[i].y *= d[i];
    }
}

/// inv = 1/norm, or 0 when the vector is at rounding level.
///
/// The zero is what makes the unconditional pipeline safe: a band that will
/// be rejected still gets scaled, and scaling by 0 leaves a clean zero vector
/// instead of inf/NaN propagating into the Gram-Schmidt that follows.
__global__ void k_safe_reciprocal(const double* __restrict__ norm,
                                  double* __restrict__ inv) {
    *inv = (*norm > 0.0) ? 1.0 / *norm : 0.0;
}

struct DavidsonState {
    int active, previous, destination, failure, remaining;
    bool frozen, certified, warm;
};

__device__ double fermi_fraction(double argument) {
    const double tail = exp(-fabs(argument));
    return (argument > 0 ? tail : 1.) / (1. + tail);
}

__global__ void fill_spectrum(const double* spectrum, double* occupations,
                              FermiState* state, int bands, int channels,
                              int electrons, double width) {
    const int count = bands * channels;
    const double degeneracy = 2. / channels;
    double lower = spectrum[0], upper = lower;
    for (int index = 0; index < count; ++index) {
        if (!isfinite(spectrum[index]))
            state->failure = 1;
        lower = fmin(lower, spectrum[index]);
        upper = fmax(upper, spectrum[index]);
    }
    lower -= 64 * width;
    upper += 64 * width;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double middle = (lower + upper) * .5;
        if (middle == lower || middle == upper)
            break;
        double charge = 0;
        for (int index = 0; index < count; ++index)
            charge +=
                degeneracy * fermi_fraction((spectrum[index] - middle) / width);
        if (charge < electrons)
            lower = middle;
        else
            upper = middle;
    }
    state->mu = (lower + upper) * .5;
    state->charge = state->magnetization = state->band = state->entropy_energy =
        0;
    for (int index = 0; index < count; ++index) {
        const double argument = (spectrum[index] - state->mu) / width;
        const double occupation = degeneracy * fermi_fraction(argument);
        occupations[index] = occupation;
        state->charge += occupation;
        if (channels == 2)
            state->magnetization += index < bands ? occupation : -occupation;
        state->band += occupation * spectrum[index];
        const double distance = fabs(argument);
        state->entropy_energy -=
            width * degeneracy
            * (log1p(exp(-distance)) + distance * fermi_fraction(distance));
    }
    if (!isfinite(state->band) || !isfinite(state->entropy_energy)
        || fabs(state->charge - electrons) > 1e-9)
        state->failure = 1;
}

// A filled restricted panel has no chemical-potential search or entropy.
__global__ void fill_closed_shell(const double* spectrum, double* occupations,
                                  FermiState* state, int bands) {
    double sum = 0;
    for (int b = 0; b < bands; ++b) {
        occupations[b] = 2.;
        sum += 2. * spectrum[b];
    }
    state->band = sum;
    state->charge = 2. * bands;
    if (!isfinite(sum))
        state->failure = 1;
}

__global__ void initialize(DavidsonState* state, int initial, int rounds,
                           const FermiState* scf, int bands, int budget,
                           double density_tolerance) {
    // A vanishing preconditioned direction or exhausted sweep budget alone
    // does not certify the occupied panel. Always finish from the full seed.
    const bool warm = scf && scf->iterations && scf->iterations + 1 < budget
                      && scf->residual >= density_tolerance && state->certified
                      && !state->failure;
    const int count = warm ? bands : initial;
    *state = {count, count, -1, 0, rounds, false, false, warm};
}

__global__ void seed_panel(const DavidsonState* state, int ng,
                           const cuDoubleComplex* seed,
                           const cuDoubleComplex* ritz, cuDoubleComplex* basis) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < state->active * ng)
        basis[i] = state->warm ? ritz[i] : seed[i];
}

__global__ void restart_panel(const DavidsonState* state, int ng, int bands,
                              int capacity, const cuDoubleComplex* ritz,
                              const cuDoubleComplex* hritz,
                              cuDoubleComplex* basis, cuDoubleComplex* image) {
    if (capacity == ng || state->active + bands <= capacity || state->frozen)
        return;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < capacity * ng) {
        basis[index] = index < bands * ng ? ritz[index] : cuDoubleComplex{};
        image[index] = index < bands * ng ? hritz[index] : cuDoubleComplex{};
    }
}

__global__ void prepare_expansion(DavidsonState* state, int ng, int bands,
                                  int capacity, const double* roots,
                                  cuDoubleComplex* projection) {
    if (!threadIdx.x)
        state->certified = true;
    if (capacity < ng && state->active + bands > capacity) {
        // Restart in the orthonormal Ritz basis, X†(V†HV)X = diag(epsilon).
        for (int i = threadIdx.x; i < bands * bands; i += blockDim.x) {
            const int row = i % bands, col = i / bands;
            projection[col * capacity + row] = {row == col ? roots[col] : 0.,
                                                0.};
        }
        __syncthreads();
        if (!threadIdx.x)
            state->previous = state->active = bands;
    }
}

#if CUDART_VERSION >= 12040
__global__ void begin_sweep(cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, 1);
}

__global__ void check_projection(const DavidsonState* panel,
                                 FermiState* state) {
    if (panel->failure)
        state->failure = panel->failure;
}

__global__ void finish_iteration(FermiState* state, const DavidsonState* panel,
                                 const double* terms, double ewald,
                                 double tolerance, int budget,
                                 cudaGraphConditionalHandle handle) {
    state->previous = state->energy;
    state->energy = state->band - 2 * terms[1] - terms[2] + terms[1] + terms[0]
                    + ewald + state->entropy_energy;
    state->residual = terms[4];
    ++state->iterations;
    if (!isfinite(state->energy) || !isfinite(state->residual))
        state->failure = 1;
    // A small residual in an invariant excited subspace is insufficient.
    // Confirm the occupied solution with the original seed on the next step.
    state->converged = !state->failure && !panel->warm && state->iterations > 2
                       && state->residual < tolerance;
    cudaGraphSetConditional(handle, !state->failure && !state->converged
                                        && state->iterations < budget);
}

__global__ void repeat_sweep(const DavidsonState* state,
                             cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, !state->failure && !state->frozen);
}
#endif

__device__ void rotate_pair(cuDoubleComplex& left, cuDoubleComplex& right,
                            cuDoubleComplex phase, double cosine, double sine) {
    const cuDoubleComplex phased{phase.x * right.x - phase.y * right.y,
                                 phase.x * right.y + phase.y * right.x};
    right = {sine * left.x + cosine * phased.x,
             sine * left.y + cosine * phased.y};
    left = {cosine * left.x - sine * phased.x,
            cosine * left.y - sine * phased.y};
}

// One warp per disjoint pair, at most 32 pairs in a block.
constexpr int kParallelWidth = 64;

__device__ void parallel_jacobi(const cuDoubleComplex* matrix, int width,
                                cuDoubleComplex* vectors, double* roots,
                                DavidsonState* state) {
    const int stride = width | 1;
    extern __shared__ cuDoubleComplex tile[];
    const int active = state->active;
    const int lane = threadIdx.x % 32, pair = threadIdx.x / 32;
    for (int index = threadIdx.x; index < active * active;
         index += blockDim.x) {
        const int row = index % active, col = index / active;
        tile[col * stride + row] = matrix[col * width + row];
    }
    __syncthreads();
    const int ring = active - 1 + (active % 2);
    for (int sweep = 0; sweep < 48; ++sweep) {
        bool changed = false;
        for (int round = 0; round < ring; ++round) {
            const int first = (round + pair) % ring;
            const int second = pair ? (round + ring - pair) % ring : ring;
            const bool valid = pair <= ring / 2 && second < active;
            double cosine = 1, sine = 0;
            cuDoubleComplex phase{};
            if (valid) {
                const auto entry = tile[second * stride + first];
                // Screen converged pairs before normalizing the phase. For
                // accepted pivots neither squared norm can underflow. Retain
                // scaled hypot for finite inputs whose squares overflow.
                const double norm2 = entry.x * entry.x + entry.y * entry.y;
                const double magnitude =
                    isfinite(norm2) ? sqrt(norm2) : hypot(entry.x, entry.y);
                if (!isfinite(magnitude)) {
                    if (!lane)
                        atomicExch(&state->failure, -1);
                } else if (magnitude >= 1e-14) {
                    changed = true;
                    const double low = tile[first * stride + first].x;
                    const double high = tile[second * stride + second].x;
                    const double gap = .5 * (high - low);
                    const double radius2 = gap * gap + norm2;
                    const double radius = isfinite(radius2)
                                              ? sqrt(radius2)
                                              : hypot(gap, magnitude);
                    const double tangent =
                        magnitude / (gap + copysign(radius, gap));
                    cosine = rsqrt(1 + tangent * tangent);
                    sine = tangent * cosine;
                    const double inverse =
                        isfinite(norm2) ? rsqrt(norm2) : 1. / magnitude;
                    phase = {entry.x * inverse, -entry.y * inverse};
                    __syncwarp();
                    if (!lane) {
                        tile[first * stride + first] = {
                            low - tangent * magnitude, 0};
                        tile[second * stride + second] = {
                            high + tangent * magnitude, 0};
                        tile[second * stride + first] =
                            tile[first * stride + second] = {0, 0};
                    }
                    for (int row = lane; row < active; row += 32) {
                        rotate_pair(vectors[first * width + row],
                                    vectors[second * width + row], phase,
                                    cosine, sine);
                        if (row != first && row != second)
                            rotate_pair(tile[first * stride + row],
                                        tile[second * stride + row], phase,
                                        cosine, sine);
                    }
                }
            }
            __syncthreads();
            if (sine != 0) {
                for (int col = lane; col < active; col += 32)
                    if (col != first && col != second)
                        rotate_pair(tile[col * stride + first],
                                    tile[col * stride + second],
                                    {phase.x, -phase.y}, cosine, sine);
            }
            __syncthreads();
        }
        if (!__syncthreads_or(changed))
            break;
        if (sweep == 47 && !threadIdx.x && !state->failure)
            state->failure = -2;
    }
    if (threadIdx.x < active)
        roots[threadIdx.x] = tile[threadIdx.x * (stride + 1)].x;
}

__device__ void serial_jacobi(cuDoubleComplex* matrix, int width,
                              cuDoubleComplex* vectors, double* roots,
                              DavidsonState* state) {
    const int active = state->active;
    const int lane = threadIdx.x;
    __shared__ double cosine, sine;
    __shared__ cuDoubleComplex phase;
    __shared__ int changed, rotate;
    for (int sweep = 0; sweep < 48; ++sweep) {
        if (!lane)
            changed = 0;
        __syncthreads();
        for (int first = 0; first < active - 1; ++first) {
            for (int second = first + 1; second < active; ++second) {
                if (!lane) {
                    const auto entry = matrix[second * width + first];
                    const double magnitude = hypot(entry.x, entry.y);
                    rotate = magnitude >= 1e-14;
                    if (!isfinite(magnitude))
                        state->failure = -1;
                    if (rotate) {
                        changed = 1;
                        phase = {entry.x / magnitude, -entry.y / magnitude};
                        auto& low = matrix[first * width + first].x;
                        auto& high = matrix[second * width + second].x;
                        const double angle =
                            .5 * atan2(2 * magnitude, high - low);
                        cosine = cos(angle);
                        sine = sin(angle);
                        const double cross = 2 * cosine * sine * magnitude;
                        const double next =
                            cosine * cosine * low + sine * sine * high - cross;
                        high =
                            sine * sine * low + cosine * cosine * high + cross;
                        low = next;
                        matrix[second * width + first] = {0, 0};
                        matrix[first * width + second] = {0, 0};
                    }
                }
                __syncthreads();
                if (rotate) {
                    for (int row = lane; row < active; row += blockDim.x) {
                        rotate_pair(vectors[first * width + row],
                                    vectors[second * width + row], phase,
                                    cosine, sine);
                        if (row == first || row == second)
                            continue;
                        auto& left = matrix[first * width + row];
                        auto& right = matrix[second * width + row];
                        rotate_pair(left, right, phase, cosine, sine);
                        matrix[row * width + first] = {left.x, -left.y};
                        matrix[row * width + second] = {right.x, -right.y};
                    }
                }
                __syncthreads();
            }
        }
        if (!changed)
            break;
        __syncthreads();
    }
    if (!lane && changed && !state->failure)
        state->failure = -2;
    for (int col = lane; col < active; col += blockDim.x)
        roots[col] = matrix[col * width + col].x;
}

template <bool Parallel>
__global__ __launch_bounds__(Parallel ? 1024 : 128) void diagonalize_projection(
    cuDoubleComplex* matrix, int width, cuDoubleComplex* output, double* roots,
    int bands, DavidsonState* state, bool cache_vectors = false) {
    extern __shared__ cuDoubleComplex tile[];
    auto* vectors = cache_vectors ? tile + width * (width | 1) : output;
    if (state->frozen || state->failure)
        return;
    const int active = state->active;
    const int lane = threadIdx.x;
    for (int index = lane; index < width * width; index += blockDim.x) {
        const int row = index % width, col = index / width;
        vectors[index] = {double(row == col && row < active), 0};
        if (row > col) {
            const auto upper = matrix[row * width + col];
            matrix[index] = {upper.x, -upper.y};
        } else if (row == col) {
            matrix[index].y = 0;
        }
    }
    __syncthreads();
    if constexpr (Parallel)
        parallel_jacobi(matrix, width, vectors, roots, state);
    else
        serial_jacobi(matrix, width, vectors, roots, state);
    __shared__ int selected;
    __syncthreads();
    for (int band = 0; band < bands; ++band) {
        if (!lane) {
            selected = band;
            for (int col = band; col < active; ++col) {
                if (!isfinite(roots[col]) && !state->failure)
                    state->failure = -3;
                if (roots[col] < roots[selected])
                    selected = col;
            }
            const double value = roots[selected];
            roots[selected] = roots[band];
            roots[band] = value;
        }
        __syncthreads();
        for (int row = lane; row < active; row += blockDim.x) {
            const auto value = vectors[selected * width + row];
            vectors[selected * width + row] = vectors[band * width + row];
            vectors[band * width + row] = value;
        }
        __syncthreads();
    }
    if (cache_vectors)
        for (int index = lane; index < width * bands; index += blockDim.x)
            output[index] = vectors[index];
}

__global__ void commit_ritz(const DavidsonState* state, int ng, int bands,
                            const cuDoubleComplex* trial, const double* roots,
                            cuDoubleComplex* committed, double* spectrum) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (state->failure || state->frozen)
        return;
    if (index < bands)
        spectrum[index] = roots[index];
    if (index < ng * bands)
        committed[index] = trial[index];
}

__device__ void select_direction(const double* norms, DavidsonState* state,
                                 int capacity, double tolerance) {
    state->destination = -1;
    if (!(norms[0] <= tolerance))
        state->certified = false;
    if (state->failure || state->frozen || state->active == capacity)
        return;
    if (!isfinite(norms[0]) || !isfinite(norms[1]) || !isfinite(norms[2])) {
        state->failure = -3;
        return;
    }
    if (norms[0] > tolerance && norms[1] >= 1e-12 && norms[2] >= 1e-12)
        state->destination = state->active++;
}

__global__ void accept_direction(const double* norms, DavidsonState* state,
                                 int capacity, double tolerance) {
    select_direction(norms, state, capacity, tolerance);
}

__global__ void normalize_and_select(cuDoubleComplex* direction, int count,
                                     double* norms, DavidsonState* state,
                                     int capacity, double tolerance) {
    using Reduction = cub::BlockReduce<double, kBlock>;
    __shared__ Reduction::TempStorage storage;
    __shared__ double inverse;
    double squared = 0;
    for (int i = threadIdx.x; i < count; i += kBlock) {
        const auto value = direction[i];
        squared += value.x * value.x + value.y * value.y;
    }
    const double total = Reduction(storage).Sum(squared);
    if (!threadIdx.x) {
        norms[2] = sqrt(total);
        select_direction(norms, state, capacity, tolerance);
        inverse = state->destination >= 0 ? 1. / norms[2] : 0.;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += kBlock) {
        direction[i].x *= inverse;
        direction[i].y *= inverse;
    }
}

__global__ void append_direction(const DavidsonState* state, int ng,
                                 const cuDoubleComplex* delta,
                                 cuDoubleComplex* trial, int* destination,
                                 cuDoubleComplex* basis) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (!index)
        *destination = state->destination;
    if (index < ng)
        trial[index] =
            state->destination >= 0 ? delta[index] : cuDoubleComplex{};
    if (index < ng && state->destination >= 0) {
        const auto offset =
            static_cast<size_t>(state->destination) * ng + index;
        basis[offset] = delta[index];
    }
}

__global__ void append_images(int ng, const int* destinations,
                              const cuDoubleComplex* images,
                              cuDoubleComplex* hsub) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = destinations[blockIdx.y];
    if (index < ng && column >= 0)
        hsub[size_t(column) * ng + index] =
            images[size_t(blockIdx.y) * ng + index];
}

// The batch keeps rejected directions as zero columns. Only accepted
// images contribute to the upper triangle consumed by the next sweep.
__global__ void append_projection(int width, const int* destinations,
                                  const cuDoubleComplex* block,
                                  cuDoubleComplex* projection) {
    const int col = destinations[blockIdx.y];
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row <= col)
        projection[col * width + row] = block[blockIdx.y * width + row];
}

__global__ void finish_round(DavidsonState* state) {
    state->frozen = state->active == state->previous || --state->remaining == 0;
    state->previous = state->active;
}

/// R = Hψ − ε·ψ
__global__ void k_residual(const cufftDoubleComplex* __restrict__ hpsi,
                           const cufftDoubleComplex* __restrict__ psi,
                           const double* eps, int ng,
                           cufftDoubleComplex* __restrict__ r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        r[i].x = hpsi[i].x - *eps * psi[i].x;
        r[i].y = hpsi[i].y - *eps * psi[i].y;
    }
}

__device__ double precondition_scale(double denom) {
    if (fabs(denom) < 1e-2)
        denom = denom >= 0 ? 1e-2 : -1e-2;
    return -1. / denom;
}

__global__ void k_precondition(cufftDoubleComplex* r, const double* tg,
                               const double* eps, int ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const double inv = precondition_scale(tg[i] - *eps);
        r[i].x *= inv;
        r[i].y *= inv;
    }
}

// A single block can normalize a short direction without a grid barrier.
// Keep the unscaled residual norm for the independent convergence decision.
__global__ void precondition_short(const cuDoubleComplex* hpsi,
                                   const cuDoubleComplex* psi, const double* tg,
                                   const double* eps, int count,
                                   cuDoubleComplex* direction, double* norms) {
    using Reduction = cub::BlockReduce<double, kBlock>;
    __shared__ Reduction::TempStorage storage;
    __shared__ double inverse;
    double residual2 = 0, direction2 = 0;
    for (int i = threadIdx.x; i < count; i += kBlock) {
        const double x = hpsi[i].x - *eps * psi[i].x;
        const double y = hpsi[i].y - *eps * psi[i].y;
        residual2 += x * x + y * y;
        const double scale = precondition_scale(tg[i] - *eps);
        const cuDoubleComplex v{x * scale, y * scale};
        direction2 += v.x * v.x + v.y * v.y;
        direction[i] = v;
    }
    const double r2 = Reduction(storage).Sum(residual2);
    __syncthreads();
    const double d2 = Reduction(storage).Sum(direction2);
    if (!threadIdx.x) {
        norms[0] = sqrt(r2);
        norms[1] = sqrt(d2);
        inverse = norms[1] > 0 ? 1. / norms[1] : 0.;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += kBlock) {
        direction[i].x *= inverse;
        direction[i].y *= inverse;
    }
}

// Real spherical harmonics for one (l, m), matching
// cpu::pw::internal::compute_ylm exactly.
__device__ double ylm_single(int l, int m, double x, double y, double z,
                             double r) {
    constexpr double four_pi = 4.0 * M_PI;
    if (l == 0)
        return 1.0 / sqrt(four_pi);
    if (l == 1) {
        double n = sqrt(3.0 / four_pi);
        double ir = (r > 1e-16) ? 1.0 / r : 0.0;
        if (m == 0)
            return n * y * ir; // p_y
        if (m == 1)
            return n * z * ir; // p_z
        return n * x * ir;     // p_x
    }
    if (l == 2) {
        double ir2 = (r > 1e-16) ? 1.0 / (r * r) : 0.0;
        switch (m) {
        case 0:
            return sqrt(15.0 / four_pi) * x * y * ir2; // d_xy
        case 1:
            return sqrt(15.0 / four_pi) * y * z * ir2; // d_yz
        case 2:
            return sqrt(5.0 / (4.0 * four_pi)) * (3.0 * z * z * ir2 - 1.0);
        case 3:
            return sqrt(15.0 / four_pi) * x * z * ir2; // d_xz
        default:
            return sqrt(15.0 / (4.0 * four_pi)) * (x * x - y * y) * ir2;
        }
    }
    return 0.0;
}

/// β_{j}(G_i) = (4π/√Ω)·(−i)^l·Y_lm(Ĝ)·f_l(G)·exp(−iG·R_a), column-major
/// (ng × ncol). Zero where the radial table is negligible or absent —
/// identical to the CPU `continue` on |f_l| < 1e-30.
__global__ void
k_build_beta(const double* __restrict__ gx, const double* __restrict__ gy,
             const double* __restrict__ gz, const int* __restrict__ col_l,
             const int* __restrict__ col_m, const double* __restrict__ col_pos,
             const int* __restrict__ col_fgoff,
             const int* __restrict__ col_fglen, const double* __restrict__ fg,
             double pref, int ng, int ncol,
             cufftDoubleComplex* __restrict__ beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= ng || j >= ncol)
        return;

    cufftDoubleComplex out{0.0, 0.0};
    double fl = (i < col_fglen[j]) ? fg[col_fgoff[j] + i] : 0.0;
    if (fl != 0.0) {
        double Gx = gx[i], Gy = gy[i], Gz = gz[i];
        double Gr = sqrt(Gx * Gx + Gy * Gy + Gz * Gz);
        int l = col_l[j];
        double y = ylm_single(l, col_m[j], Gx, Gy, Gz, Gr);
        double phase = Gx * col_pos[3 * j] + Gy * col_pos[3 * j + 1]
                       + Gz * col_pos[3 * j + 2];
        double c = cos(phase), s = sin(phase);
        // (−i)^l for l ≤ 2: 1, −i, −1
        double re_il = (l == 0) ? 1.0 : (l == 1 ? 0.0 : -1.0);
        double im_il = (l == 1) ? -1.0 : 0.0;
        // im_l · exp(−i·phase) = (re_il + i·im_il)(c − i·s)
        double pr = re_il * c + im_il * s;
        double pi = im_il * c - re_il * s;
        double amp = pref * y * fl;
        out.x = amp * pr;
        out.y = amp * pi;
    }
    beta[static_cast<size_t>(j) * ng + i] = out;
}

/// work[i] = scale[i] * psi[i]  (real scale × complex).
__global__ void k_mul_real_scale(const cufftDoubleComplex* __restrict__ psi,
                                 const double* __restrict__ scale, int n,
                                 cufftDoubleComplex* __restrict__ work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double s = scale[i];
        work[i].x = s * psi[i].x;
        work[i].y = s * psi[i].y;
    }
}

/// F[ia] += 2 D pref Im(c* s_α) for each projector column (CPU twin).
__global__ void k_nl_force_from_proj(const cufftDoubleComplex* __restrict__ c,
                                     const cufftDoubleComplex* __restrict__ sx,
                                     const cufftDoubleComplex* __restrict__ sy,
                                     const cufftDoubleComplex* __restrict__ sz,
                                     const double* __restrict__ D,
                                     const int* __restrict__ atom, double pref,
                                     int ncol, double* __restrict__ forces) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ncol)
        return;
    const double Dj = D[j];
    if (Dj == 0.0)
        return;
    const int ia = atom[j];
    if (ia < 0)
        return;
    // Im(conj(c) * s) = c.x * s.y - c.y * s.x
    const cufftDoubleComplex cj = c[j];
    const double scale = 2.0 * Dj * pref;
    const cufftDoubleComplex sjx = sx[j], sjy = sy[j], sjz = sz[j];
    atomicAdd(forces + 3 * ia + 0, scale * (cj.x * sjx.y - cj.y * sjx.x));
    atomicAdd(forces + 3 * ia + 1, scale * (cj.x * sjy.y - cj.y * sjy.x));
    atomicAdd(forces + 3 * ia + 2, scale * (cj.x * sjz.y - cj.y * sjz.x));
}

template <typename T>
void device_free(T*& p) {
    if (p) {
        cudaFree(p);
        p = nullptr;
    }
}

template <typename T>
T* device_alloc(size_t n) {
    T* p = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

} // namespace

// ── DeviceBandSolver ─────────────────────────────────────────────────

DeviceBandSolver::DeviceBandSolver(int fft_nx, int fft_ny, int fft_nz,
                                   int n_bands, cudaStream_t stream,
                                   double tolerance)
    : tolerance_(tolerance), nx_(fft_nx), ny_(fft_ny), nz_(fft_nz),
      nr_(fft_nx * fft_ny * fft_nz), n_bands_(n_bands), stream_(stream) {
    if (!(tolerance > 0) || !std::isfinite(tolerance))
        throw std::invalid_argument(
            "Davidson requires a finite positive tolerance");
    // Configure once before graph capture. Every instance opts in to the
    // same device limit, but launches reserve only the tiles they need.
    int device, limit;
    cudaFuncAttributes attributes{};
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(
        &limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    ATV_CUDA_CHECK(
        cudaFuncGetAttributes(&attributes, diagonalize_projection<true>));
    jacobi_shared_bytes_ = limit - attributes.sharedSizeBytes;
    ATV_CUDA_CHECK(cudaFuncSetAttribute(
        diagonalize_projection<true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(jacobi_shared_bytes_)));
    if (!stream_) {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream_));
        owns_stream_ = true;
    }
    // FFTW plans in fft.cpp are (nz, ny, nx) with x fastest; match exactly.
    int shape[]{nz_, ny_, nx_};
    size_t workspace = 0;
    for (auto* plan : {&fft_plan_, &panel_plan_}) {
        size_t bytes = 0;
        check_cufft(cufftCreate(plan), "create band FFT");
        check_cufft(cufftSetAutoAllocation(*plan, 0), "disable FFT allocation");
        check_cufft(cufftMakePlanMany(
                        *plan, 3, shape, nullptr, 1, nr_, nullptr, 1, nr_,
                        CUFFT_Z2Z, plan == &fft_plan_ ? 1 : n_bands_, &bytes),
                    "plan band FFT");
        check_cufft(cufftSetStream(*plan, stream_), "band FFT stream");
        workspace = std::max(workspace, bytes);
    }
    if (workspace) {
        d_fft_work_ = device_alloc<unsigned char>(workspace);
        for (auto plan : {fft_plan_, panel_plan_})
            check_cufft(cufftSetWorkArea(plan, d_fft_work_),
                        "band FFT workspace");
    }
    check_cublas(cublasCreate(&blas_), "cublasCreate");
    check_cublas(cublasSetStream(blas_, stream_), "cublasSetStream");
    check_cublas(cublasCreate(&blas_dev_), "cublasCreate device-pointer");
    check_cublas(cublasSetPointerMode(blas_dev_, CUBLAS_POINTER_MODE_DEVICE),
                 "cublasSetPointerMode");
    check_cublas(cublasSetStream(blas_dev_, stream_),
                 "cublasSetStream device-pointer");
    constexpr size_t work_bytes = 4 * 1024 * 1024;
    d_blas_work_ = device_alloc<unsigned char>(work_bytes);
    for (auto handle : {blas_, blas_dev_})
        check_cublas(cublasSetWorkspace(handle, d_blas_work_, work_bytes),
                     "Davidson workspace");
    d_grid_ = device_alloc<cufftDoubleComplex>(size_t(nr_) * n_bands_);
    d_destinations_ = device_alloc<int>(n_bands_);
    d_nrm_ = device_alloc<double>(3);
    d_inv_ = device_alloc<double>(2);
    d_state_ = device_alloc<unsigned char>(sizeof(DavidsonState));
    d_spectrum_ = device_alloc<double>(n_bands_);
}

void DeviceBandSolver::free_tables() {
    for (auto sweep : sweeps_)
        if (sweep)
            cudaGraphExecDestroy(sweep);
    sweeps_.clear();
    device_free(d_idx_all_);
    device_free(d_tg_all_);
    device_free(d_qx_all_);
    device_free(d_qy_all_);
    device_free(d_qz_all_);
    device_free(d_cl_all_);
    device_free(d_cm_all_);
    device_free(d_co_all_);
    device_free(d_cn_all_);
    device_free(d_cia_all_);
    device_free(d_cd_all_);
    device_free(d_cp_all_);
    device_free(d_fg_all_);
    device_free(d_sub0_all_);
    device_free(d_ritz_cache_);
    device_free(d_beta_);
    device_free(d_proj_c_);
    // Views into what was just freed.
    d_idx_ = nullptr;
    d_tg_ = nullptr;
    d_betad_ = nullptr;
    d_sub0_ = nullptr;
    k_ritz_off_.clear();
    ng_ = 0;
    n_proj_ = 0;
    n_sub0_ = 0;
    bound_k_ = -1;
}

DeviceBandSolver::~DeviceBandSolver() {
    if (stream_)
        cudaStreamSynchronize(stream_);
    device_free(d_grid_);
    free_tables();
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_trial_);
    device_free(d_hdelta_);
    device_free(d_projection_);
    device_free(d_hs_);
    device_free(d_eig_);
    device_free(d_evd_work_);
    device_free(d_work_);
    device_free(d_ovlp_);
    device_free(d_nrm_);
    device_free(d_inv_);
    device_free(d_state_);
    device_free(d_levels_);
    device_free(d_fermi_);
    if (h_fermi_)
        cudaFreeHost(h_fermi_);
    device_free(d_spectrum_);
    device_free(d_blas_work_);
    if (fft_plan_)
        cufftDestroy(fft_plan_);
    if (panel_plan_)
        cufftDestroy(panel_plan_);
    device_free(d_fft_work_);
    device_free(d_destinations_);
    if (blas_)
        cublasDestroy(blas_);
    if (blas_dev_)
        cublasDestroy(blas_dev_);
    if (owns_stream_ && stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void DeviceBandSolver::bind_grids(double* d_rho_accum, const double* d_veff_r) {
    rho_accum_ = d_rho_accum;
    veff_r_ = d_veff_r;
}

namespace {
/// Shared guard for every entry point that touches the borrowed grids.
inline void require_bound(const void* rho_accum, const void* veff_r) {
    if (!rho_accum || !veff_r)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver: bind_grids() must run "
            "before solve()/accumulate_density()");
}
} // namespace

void DeviceBandSolver::build_kpoints(
    const cpu::pw::internal::PWKMesh& mesh, std::span<const Vec3> positions,
    AccReal volume, const xt::xarray<std::complex<AccReal>>& trial) {
    const int n_k = static_cast<int>(mesh.gv_k.size());
    if (n_k <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: mesh.gv_k is empty — "
            "setup_pw_problem() must run first");

    n_kpts_ = n_k;
    pref_ = 4.0 * M_PI / std::sqrt(static_cast<double>(volume));

    k_ng_.assign(n_k, 0);
    k_ncol_.assign(n_k, 0);
    k_nsub_.assign(n_k, 0);
    k_goff_.assign(n_k, 0);
    k_coff_.assign(n_k, 0);
    k_fgoff_.assign(n_k, 0);
    k_soff_.assign(n_k, 0);

    // Host staging, filled once for every k-point. These are the exact
    // arrays the old per-iteration set_kpoint() rebuilt from scratch.
    std::vector<int> h_idx, h_cl, h_cm, h_co, h_cn, h_cia;
    std::vector<double> h_tg, h_qx, h_qy, h_qz, h_cd, h_cp, h_fg;
    std::vector<std::complex<AccReal>> h_sub0;

    int max_ng = 0, max_ncol = 0;

    for (int ik = 0; ik < n_k; ++ik) {
        const auto point = mesh.point(ik);
        const auto& gv = point.modes;
        const int ng = gv.count();
        k_ng_[ik] = ng;
        k_goff_[ik] = h_idx.size();
        max_ng = std::max(max_ng, ng);

        // G → flat c2c FFT-grid index map (same modular fold as pad_to_fft).
        for (int ig = 0; ig < ng; ++ig) {
            const int ix = ((gv.h[ig] % nx_) + nx_) % nx_;
            const int iy = ((gv.k[ig] % ny_) + ny_) % ny_;
            const int iz = ((gv.l[ig] % nz_) + nz_) % nz_;
            h_idx.push_back(ix + nx_ * (iy + ny_ * iz));
            h_tg.push_back(static_cast<double>(gv.ekin[ig]));
            // Bloch states live on q = k+G (Y_lm direction, phase).
            h_qx.push_back(gv.g[ig][0] + gv.kvec[0]);
            h_qy.push_back(gv.g[ig][1] + gv.kvec[1]);
            h_qz.push_back(gv.g[ig][2] + gv.kvec[2]);
        }

        // ── KB projector columns ──
        // Flatten (atom, projector, m) into β columns; skip |D| < 1e-16
        // projectors exactly like the CPU apply_hamiltonian. f_G offsets are
        // relative to this k's block, so the kernel receives a base pointer.
        k_coff_[ik] = h_cl.size();
        k_fgoff_[ik] = h_fg.size();
        const std::size_t fg_base = h_fg.size();
        for (std::size_t ia = 0; ia < point.projectors.size(); ++ia) {
            const auto& pos = positions[ia];
            for (std::size_t ip = 0; ip < point.projectors[ia].size(); ++ip) {
                const auto& proj = point.projectors[ia][ip];
                if (proj.d == AccReal(0))
                    continue;
                const int fg_off = static_cast<int>(h_fg.size() - fg_base);
                const int fg_len = static_cast<int>(std::min<std::size_t>(
                    proj.f_G.size(), static_cast<std::size_t>(ng)));
                for (int ig = 0; ig < fg_len; ++ig)
                    h_fg.push_back(static_cast<double>(proj.f_G[ig]));
                const int nm = 2 * proj.l + 1;
                for (int m = 0; m < nm; ++m) {
                    h_cl.push_back(proj.l);
                    h_cm.push_back(m);
                    h_cia.push_back(static_cast<int>(ia));
                    h_cd.push_back(static_cast<double>(proj.d));
                    h_cp.push_back(pos[0]);
                    h_cp.push_back(pos[1]);
                    h_cp.push_back(pos[2]);
                    h_co.push_back(fg_off);
                    h_cn.push_back(fg_len);
                }
            }
        }
        k_ncol_[ik] = static_cast<int>(h_cl.size() - k_coff_[ik]);
        max_ncol = std::max(max_ncol, k_ncol_[ik]);

        // ── Initial Davidson subspace ──
        // A pure function of T_G / atom_wfc / gvec / atom_pos_bohr, i.e. of
        // the geometry: identical in every SCF iteration, so it is built and
        // uploaded once here instead of once per k per iteration.
        std::vector<std::complex<AccReal>> sub_host;
        k_nsub_[ik] = cpu::pw::internal::init_subspace(
            gv, point.orbitals, positions, trial, n_bands_, sub_host);
        k_soff_[ik] = h_sub0.size();
        h_sub0.insert(h_sub0.end(), sub_host.begin(), sub_host.end());
    }

    // Fail with the figure rather than a bare cudaMalloc error. The subspace
    // block dominates; k-batching is the answer if a cell ever exceeds this.
    const std::size_t bytes =
        h_idx.size() * sizeof(int) + h_tg.size() * sizeof(double)
        + (h_qx.size() + h_qy.size() + h_qz.size()) * sizeof(double)
        + (h_cl.size() + h_cm.size() + h_co.size() + h_cn.size()) * sizeof(int)
        + (h_cd.size() + h_cp.size() + h_fg.size()) * sizeof(double)
        + h_sub0.size() * sizeof(cufftDoubleComplex)
        + static_cast<std::size_t>(max_ng) * max_ncol
              * sizeof(cufftDoubleComplex);
    std::size_t free_b = 0, total_b = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (bytes >= free_b)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: the per-k tables for "
            + std::to_string(n_k) + " k-points need "
            + std::to_string(bytes / (1024 * 1024)) + " MiB but only "
            + std::to_string(free_b / (1024 * 1024)) + " of "
            + std::to_string(total_b / (1024 * 1024))
            + " MiB is free on this device. Reduce k_mesh or ecut_ry; "
              "batching the k-tables is not implemented. (The Davidson "
              "subspace is allocated after this and is not counted here.)");

    auto upload_i = [this](const std::vector<int>& h, int*& d) {
        if (h.empty())
            return;
        d = device_alloc<int>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
    };
    auto upload_d = [this](const std::vector<double>& h, double*& d) {
        if (h.empty())
            return;
        d = device_alloc<double>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_));
    };

    free_tables();
    upload_i(h_idx, d_idx_all_);
    upload_d(h_tg, d_tg_all_);
    upload_d(h_qx, d_qx_all_);
    upload_d(h_qy, d_qy_all_);
    upload_d(h_qz, d_qz_all_);
    upload_i(h_cl, d_cl_all_);
    upload_i(h_cm, d_cm_all_);
    upload_i(h_co, d_co_all_);
    upload_i(h_cn, d_cn_all_);
    upload_i(h_cia, d_cia_all_);
    upload_d(h_cd, d_cd_all_);
    upload_d(h_cp, d_cp_all_);
    upload_d(h_fg, d_fg_all_);

    if (!h_sub0.empty()) {
        // std::complex<double> and cufftDoubleComplex are both two adjacent
        // doubles; the CPU path already relies on this layout equivalence.
        static_assert(sizeof(std::complex<AccReal>)
                          == sizeof(cufftDoubleComplex),
                      "initial subspace upload assumes layout equivalence");
        d_sub0_all_ = device_alloc<cufftDoubleComplex>(h_sub0.size());
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(d_sub0_all_, h_sub0.data(),
                            h_sub0.size() * sizeof(cufftDoubleComplex),
                            cudaMemcpyHostToDevice, stream_));
    }
    // Host vectors go out of scope after this call — fence before return.
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));

    int max_capacity = 0;
    for (int point = 0; point < n_k; ++point)
        max_capacity = std::max(
            max_capacity,
            std::min(k_ng_[point], std::max(k_nsub_[point], 8 * n_bands_)));
    ensure_subspace_capacity(max_ng, std::max(max_capacity, n_bands_ + 2));

    // β and its ⟨β|ψ⟩ workspace are rebuilt per bind_kpoint, so one
    // allocation at the largest k-point serves every k.
    if (max_ncol > 0) {
        d_beta_ = device_alloc<cufftDoubleComplex>(
            static_cast<std::size_t>(max_ng) * max_ncol);
        d_proj_c_ =
            device_alloc<cufftDoubleComplex>(size_t(max_ncol) * n_bands_);
    }
    sweeps_.resize(n_k);
    if (veff_r_) {
        for (int point = 0; point < n_k; ++point) {
            bind_kpoint(point);
            capture_sweep();
        }
    }
    bound_k_ = -1;
}

void DeviceBandSolver::bind_kpoint(int ik) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::runtime_error(
            "DeviceBandSolver::bind_kpoint: k-point index " + std::to_string(ik)
            + " out of range for " + std::to_string(n_kpts_)
            + " built k-points (build_kpoints() must run first)");

    ng_ = k_ng_[ik];
    n_proj_ = k_ncol_[ik];
    n_sub0_ = k_nsub_[ik];
    bound_k_ = ik;

    const std::size_t go = k_goff_[ik], co = k_coff_[ik];
    d_idx_ = d_idx_all_ + go;
    d_tg_ = d_tg_all_ + go;
    d_betad_ = d_cd_all_ ? d_cd_all_ + co : nullptr;
    d_sub0_ = d_sub0_all_ ? d_sub0_all_ + k_soff_[ik] : nullptr;

    if (n_proj_ > 0) {
        // Inputs are already resident: one launch, no alloc, no H2D, and no
        // sync (the following kernels are ordered behind it on stream_).
        const dim3 grid(n_blocks(ng_), n_proj_);
        k_build_beta<<<grid, kBlock, 0, stream_>>>(
            d_qx_all_ + go, d_qy_all_ + go, d_qz_all_ + go, d_cl_all_ + co,
            d_cm_all_ + co, d_cp_all_ + 3 * co, d_co_all_ + co, d_cn_all_ + co,
            d_fg_all_ + k_fgoff_[ik], pref_, ng_, n_proj_, d_beta_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::ensure_subspace_capacity(int ng, int cap) {
    // Per-vector length must cover the largest k-sphere bound so far —
    // k-spheres differ in size, so growth in EITHER dimension reallocates.
    if (cap <= cap_sub_ && ng <= ng_cap_ && d_sub_ != nullptr)
        return;
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_trial_);
    device_free(d_hdelta_);
    device_free(d_projection_);
    device_free(d_hs_);
    device_free(d_eig_);
    device_free(d_evd_work_);
    device_free(d_work_);
    device_free(d_ovlp_);
    cap_sub_ = std::max(cap, cap_sub_);
    ng_cap_ = std::max(ng, ng_cap_);
    cap = cap_sub_;
    size_t ngs = static_cast<size_t>(ng_cap_);
    d_sub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_hsub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_ritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_trial_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hdelta_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_projection_ =
        device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
    d_hs_ = device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
    d_eig_ = device_alloc<double>(cap);
    d_work_ = device_alloc<cufftDoubleComplex>(ngs);
    d_ovlp_ = device_alloc<cufftDoubleComplex>(cap);

    d_evd_work_ =
        device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
}

void DeviceBandSolver::inverse_panel(const cufftDoubleComplex* psi,
                                     int columns) {
    ATV_CUDA_CHECK(cudaMemsetAsync(
        d_grid_, 0, size_t(columns) * nr_ * sizeof(*d_grid_), stream_));
    k_scatter<<<dim3(n_blocks(ng_), columns), kBlock, 0, stream_>>>(
        psi, d_idx_, ng_, d_grid_, nr_);
    check_cufft(cufftExecZ2Z(columns == 1 ? fft_plan_ : panel_plan_, d_grid_,
                             d_grid_, CUFFT_INVERSE),
                "inverse band FFT");
}

void DeviceBandSolver::apply_h(const cufftDoubleComplex* psi,
                               cufftDoubleComplex* hpsi, int columns) {
    inverse_panel(psi, columns);
    k_mul_veff<<<dim3(n_blocks(nr_), columns), kBlock, 0, stream_>>>(
        d_grid_, veff_r_, nr_, 1. / nr_);
    check_cufft(cufftExecZ2Z(columns == 1 ? fft_plan_ : panel_plan_, d_grid_,
                             d_grid_, CUFFT_FORWARD),
                "Z2Z forward (H·psi)");
    k_gather_combine<<<dim3(n_blocks(ng_), columns), kBlock, 0, stream_>>>(
        d_grid_, d_idx_, d_tg_, psi, ng_, hpsi, nr_);
    ATV_CUDA_CHECK(cudaGetLastError());

    if (n_proj_ > 0) {
        const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
        // c = βᴴ ψ
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_proj_,
                                 columns, ng_, &one, d_beta_, ng_, psi, ng_,
                                 &zero, d_proj_c_, n_proj_),
                     "Zgemm beta^H psi");
        k_scale_cols<<<dim3(n_blocks(n_proj_), columns), kBlock, 0, stream_>>>(
            d_proj_c_, d_betad_, n_proj_);
        ATV_CUDA_CHECK(cudaGetLastError());
        // Hψ += β (D∘c)
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng_, columns,
                                 n_proj_, &one, d_beta_, ng_, d_proj_c_,
                                 n_proj_, &one, hpsi, ng_),
                     "Zgemm beta c");
    }
}

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter) {
    require_bound(rho_accum_, veff_r_);
    if (bound_k_ < 0)
        throw std::runtime_error(
            "DeviceBandSolver::solve: bind_kpoint() must select a k-point "
            "built by build_kpoints() first");
    int nb = n_bands_;

    eigenvalues.resize({static_cast<std::size_t>(nb)});
    enqueue_solve(max_iter);
    DavidsonState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, d_state_, sizeof(result),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(eigenvalues.data(), d_spectrum_,
                                   nb * sizeof(double), cudaMemcpyDeviceToHost,
                                   stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (result.failure)
        throw std::runtime_error("CUDA Davidson projection failed: "
                                 + std::to_string(result.failure));
}

void DeviceBandSolver::enqueue_solve(int max_iter, bool reuse_ritz) {
    initialize_panel(max_iter, reuse_ritz);
    if (sweeps_[bound_k_])
        ATV_CUDA_CHECK(cudaGraphLaunch(sweeps_[bound_k_], stream_));
    else
        for (int round = 0; round < std::min(max_iter, 40); ++round)
            enqueue_sweep();
}

void DeviceBandSolver::initialize_panel(int max_iter, bool reuse_ritz,
                                        const FermiState* scf, int budget,
                                        double density_tolerance) {
    const int ng = ng_, nb = n_bands_;

    // At the derivative boundary the potential has just been refreshed from
    // the accepted mixed density. Reapply H to the last SCF Ritz panel and
    // refine it to the same residual tolerance as a fresh solve.
    const int initial = reuse_ritz ? nb : n_sub0_;
    if (max_iter < 1)
        throw std::invalid_argument(
            "Davidson requires a positive iteration budget");
    const int rounds = initial == ng ? 1 : std::min(max_iter, 40);
    const int capacity = std::min(ng, std::max(n_sub0_, 8 * nb));
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    initialize<<<1, 1, 0, stream_>>>(state, initial, rounds, scf, nb, budget,
                                      density_tolerance);
    ATV_CUDA_CHECK(cudaMemsetAsync(
        d_projection_, 0, size_t(capacity) * capacity * sizeof(cuDoubleComplex),
        stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_evd_work_, 0,
                                   static_cast<size_t>(capacity) * capacity
                                       * sizeof(cufftDoubleComplex),
                                   stream_));
    const auto bytes = static_cast<size_t>(ng) * sizeof(cufftDoubleComplex);
    if (!reuse_ritz && !scf)
        ATV_CUDA_CHECK(cudaMemsetAsync(d_ritz_, 0, nb * bytes, stream_));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(d_spectrum_, 0, nb * sizeof(double), stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_sub_, 0, capacity * bytes, stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_hsub_, 0, capacity * bytes, stream_));
    if (scf) {
        // The graph has fixed dimensions. Pad inactive columns with zeros
        // and recompute both H and the projection at the new potential.
        seed_panel<<<n_blocks(ng * initial), kBlock, 0, stream_>>>(
            state, ng, d_sub0_, d_ritz_, d_sub_);
        ATV_CUDA_CHECK(cudaGetLastError());
    } else {
        ATV_CUDA_CHECK(cudaMemcpyAsync(d_sub_, reuse_ritz ? d_ritz_ : d_sub0_,
                                       initial * bytes, cudaMemcpyDeviceToDevice,
                                       stream_));
    }
    for (int col = 0; col < initial;) {
        const auto offset = static_cast<size_t>(col) * ng;
        const int columns = initial - col >= nb ? nb : 1;
        apply_h(d_sub_ + offset, d_hsub_ + offset, columns);
        col += columns;
    }
    const cuDoubleComplex one{1., 0.}, zero{};
    check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, initial, initial,
                             ng, &one, d_sub_, ng, d_hsub_, ng, &zero,
                             d_projection_, capacity),
                 "initial V^H HV");
}

void DeviceBandSolver::fill_fermi(const double* spectrum, double* occupations,
                                  FermiState* state, int bands, int channels,
                                  int electrons, double width,
                                  cudaStream_t stream) {
    if (bands < 1 || (channels != 1 && channels != 2) || electrons <= 0
        || electrons > 2 * bands || !std::isfinite(width) || width <= 0)
        throw std::invalid_argument("invalid FD spectrum or width");
    fill_spectrum<<<1, 1, 0, stream>>>(spectrum, occupations, state, bands,
                                       channels, electrons, width);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::enqueue_scf(DeviceDensity& density, int channels,
                                   int electrons, double width, double volume,
                                   double ewald, double tolerance, int budget,
                                   FermiState* destination) {
#if CUDART_VERSION >= 12040
    if ((width == 0. && (channels != 1 || electrons != 2 * n_bands_))
        || budget < 1 || n_kpts_ != 1 || density.stream() != stream_
        || d_levels_ || (channels != 1 && channels != 2)
        || (channels == 2 && cache_channels_ < 2))
        throw std::invalid_argument("invalid Gamma SCF graph binding");
    bind_kpoint(0);
    struct Run {
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        ~Run() {
            if (executable)
                cudaGraphExecDestroy(executable);
            if (graph)
                cudaGraphDestroy(graph);
        }
    } run;
    d_levels_ = device_alloc<double>(2 * channels * n_bands_);
    if (!destination) {
        d_fermi_ = device_alloc<FermiState>(1);
        ATV_CUDA_CHECK(cudaMallocHost(&h_fermi_, sizeof(FermiState)));
    }
    auto* state = destination ? destination : d_fermi_;
    double* occupations = d_levels_ + channels * n_bands_;
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(FermiState), stream_));
    ATV_CUDA_CHECK(cudaGraphCreate(&run.graph, 0));
    cudaGraphConditionalHandle outer;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &outer, run.graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = outer;
    cudaGraphNode_t loop;
    ATV_CUDA_CHECK(
        cudaGraphAddNode(&loop, run.graph, nullptr, nullptr, 0, &params));
    const auto body = params.conditional.phGraph_out[0];
    bool capturing = false;
    auto begin = [&](cudaGraph_t graph, cudaGraphNode_t* dependency = nullptr) {
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream_, graph, dependency, nullptr, dependency ? 1 : 0,
            cudaStreamCaptureModeThreadLocal));
        capturing = true;
    };
    auto end = [&] {
        cudaGraph_t captured{};
        capturing = false;
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream_, &captured));
    };
    try {
        begin(body);
        if (channels == 2)
            density.sync_total_rho();
        density.hartree();
        if (channels == 2)
            density.exchange_correlation_spin();
        else {
            density.exchange_correlation();
            density.assemble_veff();
        }
        for (int spin = 0; spin < channels; ++spin) {
            if (channels == 2)
                density.assemble_veff_spin(spin);
            const bool recycle =
                width == 0. && n_sub0_ >= n_bands_ && n_sub0_ < ng_;
            initialize_panel(40, false, recycle ? state : nullptr, budget,
                             tolerance);
            cudaGraphConditionalHandle inner;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                &inner, body, 0, cudaGraphCondAssignDefault));
            begin_sweep<<<1, 1, 0, stream_>>>(inner);
            cudaStreamCaptureStatus status;
            const cudaGraphNode_t* tails = nullptr;
            size_t count = 0;
            ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(
                stream_, &status, nullptr, nullptr, &tails, nullptr, &count));
            std::vector<cudaGraphNode_t> dependencies(tails, tails + count);
            end();
            cudaGraphNodeParams sweep{};
            sweep.type = cudaGraphNodeTypeConditional;
            sweep.conditional.type = cudaGraphCondTypeWhile;
            sweep.conditional.size = 1;
            sweep.conditional.handle = inner;
            cudaGraphNode_t node;
            ATV_CUDA_CHECK(cudaGraphAddNode(&node, body, dependencies.data(),
                                            nullptr, count, &sweep));
            begin(sweep.conditional.phGraph_out[0]);
            enqueue_sweep();
            auto* panel = reinterpret_cast<DavidsonState*>(d_state_);
            repeat_sweep<<<1, 1, 0, stream_>>>(panel, inner);
            end();
            begin(body, &node);
            check_projection<<<1, 1, 0, stream_>>>(panel, state);
            ATV_CUDA_CHECK(cudaMemcpyAsync(
                d_levels_ + spin * n_bands_, d_spectrum_,
                n_bands_ * sizeof(double), cudaMemcpyDeviceToDevice, stream_));
            if (channels == 2)
                stash_ritz(spin);
        }
        if (width == 0.)
            fill_closed_shell<<<1, 1, 0, stream_>>>(d_levels_, occupations,
                                                    state, n_bands_);
        else
            fill_fermi(d_levels_, occupations, state, n_bands_, channels,
                       electrons, width, stream_);
        for (int spin = 0; spin < channels; ++spin) {
            density.zero_accumulator();
            const auto* panel =
                channels == 2 ? d_ritz_cache_ + spin * cache_stride_ : d_ritz_;
            accumulate_device_density(panel, occupations + spin * n_bands_,
                                      volume);
            if (channels == 2)
                density.collect_spin_out(spin);
            else
                density.collect();
        }
        if (channels == 2)
            density.mix_spin(0, &state->iterations);
        else
            density.mix(0, &state->iterations);
        const double* terms = channels == 2 ? density.reduce_spin_device(volume)
                                            : density.reduce_device(volume);
        finish_iteration<<<1, 1, 0, stream_>>>(
            state, reinterpret_cast<DavidsonState*>(d_state_), terms, ewald,
            tolerance, budget, outer);
        end();
    } catch (...) {
        if (capturing) {
            cudaGraph_t captured{};
            cudaStreamEndCapture(stream_, &captured);
        }
        throw;
    }
    ATV_CUDA_CHECK(cudaGraphInstantiate(&run.executable, run.graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(run.executable, stream_));
#else
    throw std::runtime_error("Gamma SCF graph requires CUDA 12.4");
#endif
}

FermiState DeviceBandSolver::retrieve_scf() {
    if (!h_fermi_)
        throw std::logic_error("no standalone FD result");
    ATV_CUDA_CHECK(cudaMemcpyAsync(h_fermi_, d_fermi_, sizeof(FermiState),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (h_fermi_->failure)
        throw std::runtime_error(
            "Gamma SCF projection, filling or reduction failed");
    return *h_fermi_;
}

void DeviceBandSolver::accumulate_device_density(
    const cufftDoubleComplex* panel, const double* occupations, double volume) {
    inverse_panel(panel, n_bands_);
    k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(
        d_grid_, 1. / volume, nr_, rho_accum_, occupations, n_bands_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::capture_sweep() {
#if CUDART_VERSION >= 12040
    cudaGraph_t graph = nullptr;
    ATV_CUDA_CHECK(cudaGraphCreate(&graph, 0));
    bool capturing = false;
    cudaGraph_t captured = nullptr;
    try {
        cudaGraphConditionalHandle handle;
        ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &handle, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = handle;
        params.conditional.type = cudaGraphCondTypeWhile;
        params.conditional.size = 1;
        cudaGraphNode_t loop;
        ATV_CUDA_CHECK(
            cudaGraphAddNode(&loop, graph, nullptr, nullptr, 0, &params));
        ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream_, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
            cudaStreamCaptureModeThreadLocal));
        capturing = true;
        enqueue_sweep();
        repeat_sweep<<<1, 1, 0, stream_>>>(
            reinterpret_cast<DavidsonState*>(d_state_), handle);
        capturing = false;
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream_, &captured));
        ATV_CUDA_CHECK(cudaGraphInstantiate(&sweeps_[bound_k_], graph, 0));
    } catch (...) {
        if (capturing)
            cudaStreamEndCapture(stream_, &captured);
        cudaGraphDestroy(graph);
        throw;
    }
    ATV_CUDA_CHECK(cudaGraphDestroy(graph));
#endif
}

void DeviceBandSolver::enqueue_sweep() {
    const int ng = ng_, nb = n_bands_;
    const int capacity = std::min(ng, std::max(n_sub0_, 8 * nb));
    const int n_sub = capacity;
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    const cuDoubleComplex c_one{1.0, 0.0}, c_zero{0.0, 0.0}, c_mone{-1.0, 0.0};
    // Jacobi overwrites its input. The cached projection survives each sweep.
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_hs_, d_projection_,
                        size_t(capacity) * capacity * sizeof(cuDoubleComplex),
                        cudaMemcpyDeviceToDevice, stream_));
    const size_t tile_bytes =
        size_t(n_sub) * (n_sub | 1) * sizeof(cuDoubleComplex);
    if (n_sub <= kParallelWidth && tile_bytes <= jacobi_shared_bytes_) {
        const size_t vector_bytes =
            size_t(n_sub) * n_sub * sizeof(cuDoubleComplex);
        const bool cache = tile_bytes + vector_bytes <= jacobi_shared_bytes_;
        const size_t bytes = tile_bytes + (cache ? vector_bytes : 0);
        diagonalize_projection<true>
            <<<1, 32 * ((n_sub + 1) / 2), bytes, stream_>>>(
                d_hs_, n_sub, d_evd_work_, d_eig_, nb, state, cache);
    } else
        diagonalize_projection<false><<<1, 128, 0, stream_>>>(
            d_hs_, n_sub, d_evd_work_, d_eig_, nb, state);
    ATV_CUDA_CHECK(cudaGetLastError());

    // ritz = V·X ; H·ritz = (HV)·X (H is linear, so no re-apply needed)
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_evd_work_),
                    n_sub, &c_zero,
                    reinterpret_cast<cuDoubleComplex*>(d_trial_), ng),
        "Zgemm ritz");
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_evd_work_),
                    n_sub, &c_zero,
                    reinterpret_cast<cuDoubleComplex*>(d_hritz_), ng),
        "Zgemm Hritz");

    commit_ritz<<<n_blocks(ng * nb), kBlock, 0, stream_>>>(
        state, ng, nb, d_trial_, d_eig_, d_ritz_, d_spectrum_);
    ATV_CUDA_CHECK(cudaGetLastError());
    restart_panel<<<n_blocks(capacity * ng), kBlock, 0, stream_>>>(
        state, ng, nb, capacity, d_ritz_, d_hritz_, d_sub_, d_hsub_);
    prepare_expansion<<<1, kBlock, 0, stream_>>>(state, ng, nb, capacity,
                                                 d_eig_, d_projection_);
    const auto direction_norm = [&](double* norm, double* inverse) {
        check_cublas(cublasDznrm2(blas_dev_, ng, d_work_, 1, norm),
                     "Dznrm2 Davidson direction");
        if (inverse) {
            k_safe_reciprocal<<<1, 1, 0, stream_>>>(norm, inverse);
            ATV_CUDA_CHECK(cudaGetLastError());
            check_cublas(cublasZdscal(blas_dev_, ng, inverse, d_work_, 1),
                         "Zdscal Davidson direction");
        }
    };
    for (int b = 0; b < nb; ++b) {
        const int width = capacity;
        const double* eps = d_eig_ + b;
        const auto offset = size_t(b) * ng;
        if (ng <= 16 * kBlock) {
            precondition_short<<<1, kBlock, 0, stream_>>>(
                d_hritz_ + offset, d_ritz_ + offset, d_tg_, eps, ng, d_work_,
                d_nrm_);
        } else {
            k_residual<<<n_blocks(ng), kBlock, 0, stream_>>>(
                d_hritz_ + offset, d_ritz_ + offset, eps, ng, d_work_);
            direction_norm(d_nrm_, nullptr);
            k_precondition<<<n_blocks(ng), kBlock, 0, stream_>>>(d_work_, d_tg_,
                                                                 eps, ng);
            direction_norm(d_nrm_ + 1, d_inv_);
        }
        ATV_CUDA_CHECK(cudaGetLastError());
        // Two Gram-Schmidt passes preserve orthogonality through restarts.
        for (int pass = 0; pass < 2; ++pass) {
            check_cublas(
                cublasZgemv(
                    blas_, CUBLAS_OP_C, ng, width, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_work_), 1,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_ovlp_), 1),
                "Zgemv ovlp");
            check_cublas(
                cublasZgemv(
                    blas_, CUBLAS_OP_N, ng, width, &c_mone,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_ovlp_), 1,
                    &c_one, reinterpret_cast<cuDoubleComplex*>(d_work_), 1),
                "Zgemv project-out");
        }

        if (ng <= 16 * kBlock) {
            normalize_and_select<<<1, kBlock, 0, stream_>>>(
                d_work_, ng, d_nrm_, state, capacity, tolerance_);
        } else {
            direction_norm(d_nrm_ + 2, d_inv_ + 1);
            accept_direction<<<1, 1, 0, stream_>>>(d_nrm_, state, capacity,
                                                   tolerance_);
        }
        append_direction<<<n_blocks(ng), kBlock, 0, stream_>>>(
            state, ng, d_work_, d_trial_ + size_t(b) * ng, d_destinations_ + b,
            d_sub_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    apply_h(d_trial_, d_hdelta_, nb);
    append_images<<<dim3(n_blocks(ng), nb), kBlock, 0, stream_>>>(
        ng, d_destinations_, d_hdelta_, d_hsub_);
    check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, capacity, nb, ng,
                             &c_one, d_sub_, ng, d_hdelta_, ng, &c_zero, d_hs_,
                             capacity),
                 "incremental V^H Hdelta");
    append_projection<<<dim3(n_blocks(capacity), nb), kBlock, 0, stream_>>>(
        capacity, d_destinations_, d_hs_, d_projection_);
    finish_round<<<1, 1, 0, stream_>>>(state);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::apply_h_host(const std::complex<AccReal>* psi,
                                    std::complex<AccReal>* hpsi) {
    require_bound(rho_accum_, veff_r_);
    ensure_subspace_capacity(ng_, 2);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        d_sub_, psi, static_cast<size_t>(ng_) * sizeof(cufftDoubleComplex),
        cudaMemcpyHostToDevice, stream_));
    apply_h(d_sub_, d_hsub_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        hpsi, d_hsub_, static_cast<size_t>(ng_) * sizeof(cufftDoubleComplex),
        cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          int n_occ, double occ) {
    require_bound(rho_accum_, veff_r_);
    // require_bound covers the borrowed grids only. This method also reads
    // d_ritz_ / d_idx_, which stay null until bind_kpoint() + solve() have
    // run — dereferencing them would be a silent out-of-bounds read rather
    // than a named error.
    if (!d_ritz_ || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint() and solve() must run first (no Ritz vectors "
            "bound)");
    if (n_occ < 0 || n_occ > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_occ must be in [0, n_bands]");
    if (n_occ == 0)
        return;
    double scale =
        static_cast<double>(weight) * occ / static_cast<double>(omega);
    for (int b = 0; b < n_occ; ++b) {
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            d_ritz_ + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          const AccReal* occ, int n_use) {
    accumulate_fractional_density_(weight, omega, occ, n_use, false);
}
void DeviceBandSolver::accumulate_final_density(
    AccReal weight, AccReal omega, std::span<const AccReal> occupations) {
    if (occupations.size() > static_cast<std::size_t>(n_bands_))
        throw std::invalid_argument("final-density occupation shape");
    accumulate_fractional_density_(weight, omega, occupations.data(),
                                   static_cast<int>(occupations.size()), true);
}
void DeviceBandSolver::accumulate_fractional_density_(AccReal weight,
                                                      AccReal omega,
                                                      const AccReal* occ,
                                                      int n_use, bool exact) {
    require_bound(rho_accum_, veff_r_);
    if (!d_ritz_ || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint()/solve() or load_ritz() must run first");
    if (!occ && (!exact || n_use != 0))
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "occ pointer is null");
    if (n_use < 0 || n_use > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_use must be in [0, n_bands]");
    if (n_use == 0)
        return;
    if (exact) {
        if (!std::isfinite(weight) || !std::isfinite(omega) || omega <= 0)
            throw std::invalid_argument("final-density weight/volume");
        for (int b = 0; b < n_use; ++b)
            if (!std::isfinite(occ[b]))
                throw std::invalid_argument(
                    "nonfinite final-density occupation");
    }
    const double inv_omega = 1.0 / static_cast<double>(omega);
    const double w = static_cast<double>(weight);
    for (int b = 0; b < n_use; ++b) {
        const double f = static_cast<double>(occ[b]);
        if (exact ? f == 0. : std::abs(f) < 1e-14)
            continue;
        const double scale = w * f * inv_omega;
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            d_ritz_ + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density, fractional occ)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::ensure_ritz_cache(int channels) {
    if (channels < 1 || channels > 2
        || (d_ritz_cache_ && channels > cache_channels_))
        throw std::invalid_argument("Invalid Ritz cache channel count");
    if (d_ritz_cache_)
        return;
    if (n_kpts_ <= 0 || n_bands_ <= 0 || k_ng_.empty())
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: build_kpoints() must run "
            "first");
    k_ritz_off_.assign(static_cast<std::size_t>(n_kpts_), 0);
    std::size_t total = 0;
    for (int ik = 0; ik < n_kpts_; ++ik) {
        k_ritz_off_[static_cast<std::size_t>(ik)] = total;
        total += static_cast<std::size_t>(k_ng_[static_cast<std::size_t>(ik)])
                 * static_cast<std::size_t>(n_bands_);
    }
    if (total == 0)
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: empty Ritz pack");
    cache_channels_ = channels;
    cache_stride_ = total;
    d_ritz_cache_ = device_alloc<cufftDoubleComplex>(channels * total);
}

void DeviceBandSolver::stash_ritz(int channel) {
    if (bound_k_ < 0 || !d_ritz_ || ng_ <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::stash_ritz: bind_kpoint() and solve() must "
            "run first");
    if (channel < 0 || channel >= cache_channels_ || !d_ritz_cache_)
        throw std::invalid_argument("Ritz channel not allocated at setup");
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_ritz_cache_ + channel * cache_stride_
                            + k_ritz_off_[static_cast<std::size_t>(bound_k_)],
                        d_ritz_, n * sizeof(cufftDoubleComplex),
                        cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::load_ritz(int ik, int channel) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::invalid_argument(
            "DeviceBandSolver::load_ritz: ik out of range");
    if (channel < 0 || channel >= cache_channels_ || !d_ritz_cache_)
        throw std::invalid_argument("Ritz channel not allocated at setup");
    bind_kpoint(ik);
    // solve() allocates d_ritz_ via ensure_subspace_capacity; unit tests that
    // only stash/load still need a live buffer.
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        d_ritz_,
        d_ritz_cache_ + channel * cache_stride_
            + k_ritz_off_[static_cast<std::size_t>(ik)],
        n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, int n_occ,
                                            double occ) {
    const int nb = (n_occ < 0) ? n_bands_ : std::min(n_occ, n_bands_);
    if (nb <= 0)
        return;
    std::vector<double> occ_v(static_cast<std::size_t>(nb), occ);
    accumulate_nl_forces(weight, n_atoms, d_forces, occ_v.data(), nb);
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, const double* occ,
                                            int n_use) {
    if (n_proj_ <= 0 || !d_beta_ || !d_betad_ || !d_cia_all_)
        return; // pure-local potential (e.g. GTH-PBE-q1 H): F_nl = 0
    if (!d_ritz_ || bound_k_ < 0 || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "bind_kpoint() and solve() must run first");
    if (n_atoms <= 0 || !d_forces || !occ)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "n_atoms must be > 0 and d_forces/occ non-null");

    // Ensure d_work_ is live (solve always allocates it via
    // ensure_subspace_capacity; force a capacity if a unit test skips solve).
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));

    const std::size_t go = k_goff_[bound_k_];
    const std::size_t co = k_coff_[bound_k_];
    const double* qx = d_qx_all_ + go;
    const double* qy = d_qy_all_ + go;
    const double* qz = d_qz_all_ + go;
    const int* cia = d_cia_all_ + co;

    cufftDoubleComplex* d_c = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sx = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sy = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sz = device_alloc<cufftDoubleComplex>(n_proj_);

    const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
    const int nb = std::min(std::max(n_use, 0), n_bands_);

    for (int b = 0; b < nb; ++b) {
        const double f_b = occ[static_cast<std::size_t>(b)];
        if (std::abs(f_b) < 1e-14)
            continue;
        // pref = weight * f_b: restricted smear f∈[0,2]; fixed f=2; spin f=1.
        const double pref = weight * f_b;
        const cufftDoubleComplex* psi = d_ritz_ + static_cast<size_t>(b) * ng_;

        // c = βᴴ ψ
        check_cublas(
            cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                        reinterpret_cast<const cuDoubleComplex*>(d_beta_), ng_,
                        reinterpret_cast<const cuDoubleComplex*>(psi), 1, &zero,
                        reinterpret_cast<cuDoubleComplex*>(d_c), 1),
            "Zgemv beta^H psi (nl force c)");

        // s_α = βᴴ (q_α ⊙ ψ)
        auto proj_q = [&](const double* q, cufftDoubleComplex* s) {
            k_mul_real_scale<<<n_blocks(ng_), kBlock, 0, stream_>>>(psi, q, ng_,
                                                                    d_work_);
            ATV_CUDA_CHECK(cudaGetLastError());
            check_cublas(
                cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                            reinterpret_cast<const cuDoubleComplex*>(d_beta_),
                            ng_,
                            reinterpret_cast<const cuDoubleComplex*>(d_work_),
                            1, &zero, reinterpret_cast<cuDoubleComplex*>(s), 1),
                "Zgemv beta^H (q*psi) (nl force s)");
        };
        proj_q(qx, d_sx);
        proj_q(qy, d_sy);
        proj_q(qz, d_sz);

        k_nl_force_from_proj<<<n_blocks(n_proj_), kBlock, 0, stream_>>>(
            d_c, d_sx, d_sy, d_sz, d_betad_, cia, pref, n_proj_, d_forces);
        ATV_CUDA_CHECK(cudaGetLastError());
        (void)n_atoms; // bounds already enforced by column atom indices
    }

    device_free(d_c);
    device_free(d_sx);
    device_free(d_sy);
    device_free(d_sz);
}

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV

namespace ATV::cuda::pw::internal {
namespace {
// Legal in-place update: one read/write H/R range, disjoint from psi.
__global__ void
final_residual_in_place(cufftDoubleComplex* hpsi,
                        const cufftDoubleComplex* __restrict__ psi,
                        const double* eps, int ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const auto h = hpsi[i], c = psi[i];
        hpsi[i] = {h.x - *eps * c.x, h.y - *eps * c.y};
    }
}
__global__ void certify_bands(const DavidsonState* panel, const double* norms,
                              int bands, double tolerance,
                              FinalBandStatus* out) {
    FinalBandStatus result{!panel->failure, 0., 0.};
    for (int band = 0; band < bands; ++band) {
        const double residual = norms[band], norm = norms[bands + band];
        const double error = fabs(norm * norm - 1.);
        result.max_residual_ha = fmax(result.max_residual_ha, residual);
        result.max_normalization_error =
            fmax(result.max_normalization_error, error);
        result.complete &= isfinite(residual) && isfinite(norm)
                           && residual <= tolerance && error <= 1e-8;
    }
    *out = result;
}
} // namespace

void DeviceBandSolver::enqueue_final_bands(FinalBandDestination out,
                                           double* spectrum,
                                           FinalBandStatus* status,
                                           bool reuse_ritz) {
    if (bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms || !spectrum || !status)
        throw std::invalid_argument("invalid device final-band destination");
    enqueue_solve(40, reuse_ritz);
    enqueue_norms(out);
    certify_bands<<<1, 1, 0, stream_>>>(
        reinterpret_cast<DavidsonState*>(d_state_), out.device_norms, n_bands_,
        tolerance_, status);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, d_spectrum_,
                                   n_bands_ * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(out.coefficients, d_ritz_,
                                   static_cast<size_t>(ng_) * n_bands_
                                       * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
}

FinalBandStatus
DeviceBandSolver::solve_final_bands(xt::xarray<AccReal>& eigenvalues,
                                    FinalBandDestination out, int max_iter) {
    if (max_iter < 1 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_))
        throw std::invalid_argument(
            "final-band fresh solve binding/dimensions/budget");
    solve(eigenvalues, max_iter);
    return copy_final_bands(out, {eigenvalues.data(), eigenvalues.size()});
}
FinalBandStatus
DeviceBandSolver::copy_final_bands(FinalBandDestination out,
                                   std::span<const AccReal> eigenvalues) {
    if (!d_ritz_ || bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_
        || eigenvalues.size() != static_cast<std::size_t>(n_bands_)
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_)
        || !out.coefficients || !out.residual_work || !out.device_norms)
        throw std::invalid_argument(
            "final-band destination or bound state mismatch");
    enqueue_norms(out);
    return retrieve_norms(out);
}

void DeviceBandSolver::enqueue_norms(FinalBandDestination out) {
    apply_h(d_ritz_, out.residual_work, n_bands_);
    for (int b = 0; b < n_bands_; ++b) {
        const auto offset = static_cast<std::size_t>(b) * ng_;
        final_residual_in_place<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            out.residual_work + offset, d_ritz_ + offset, d_spectrum_ + b, ng_);
        ATV_CUDA_CHECK(cudaGetLastError());
        check_cublas(cublasDznrm2(blas_dev_, ng_, out.residual_work + offset, 1,
                                  out.device_norms + b),
                     "final residual");
        check_cublas(cublasDznrm2(blas_dev_, ng_, d_ritz_ + offset, 1,
                                  out.device_norms + n_bands_ + b),
                     "final norm");
    }
}

FinalBandStatus DeviceBandSolver::retrieve_norms(FinalBandDestination out) {
    ATV_CUDA_CHECK(cudaMemcpyAsync(out.host_norms.data(), out.device_norms,
                                   2 * n_bands_ * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    FinalBandStatus status;
    status.complete = true;
    for (int b = 0; b < n_bands_; ++b) {
        const double r = out.host_norms[b], n = out.host_norms[n_bands_ + b];
        status.max_residual_ha = std::max(status.max_residual_ha, r);
        status.max_normalization_error =
            std::max(status.max_normalization_error, std::abs(n * n - 1));
        status.complete = status.complete && std::isfinite(r)
                          && std::isfinite(n) && r <= tolerance_
                          && std::abs(n * n - 1) <= 1e-8;
    }
    if (status.complete)
        ATV_CUDA_CHECK(cudaMemcpyAsync(out.coefficients, d_ritz_,
                                       static_cast<std::size_t>(ng_) * n_bands_
                                           * sizeof(cufftDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream_));
    return status;
}
} // namespace ATV::cuda::pw::internal
