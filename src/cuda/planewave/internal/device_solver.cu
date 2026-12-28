/// @file cuda/planewave/internal/device_solver.cu
/// @brief Device-resident plane-wave band solver (block Davidson).
///
/// Shares the CPU independent seed pool and preconditioner. Restricted
/// smeared SCF also retains per-k Ritz vectors and tightens the residual
/// target as the density settles. The per-G hot loops run as CUDA kernels;
/// subspace algebra runs as cuBLAS ZGEMM/ZGEMV on column-major matrices whose
/// column j is subspace vector j; the dense subspace eigenproblem runs as
/// bounded device sweeps following cpu/planewave/internal/pw_subspace.cpp
/// jacobi_eigh_hermitian, restricted to the active leading principal block.

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/projector_harmonics.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/planewave/internal/device_density.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"
#ifdef ATV_GPU_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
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
              "the CPU PW solver which always runs in double)");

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
                           const double* __restrict__ veff, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) {
        double v = veff[i];
        grid += size_t(blockIdx.y) * nr;
        grid[i].x *= v;
        grid[i].y *= v;
    }
}

/// hpsi[i] = grid[idx[i]]·inv_nr + T(G_i)·psi[i]
__global__ void
k_gather_combine(const cufftDoubleComplex* __restrict__ grid,
                 const int* __restrict__ idx, const double* __restrict__ tg,
                 const cufftDoubleComplex* __restrict__ psi, double inv_nr,
                 int ng, cufftDoubleComplex* __restrict__ hpsi, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        grid += size_t(blockIdx.y) * nr;
        psi += size_t(blockIdx.y) * ng;
        hpsi += size_t(blockIdx.y) * ng;
        cufftDoubleComplex g = grid[idx[i]];
        hpsi[i].x = g.x * inv_nr + tg[i] * psi[i].x;
        hpsi[i].y = g.y * inv_nr + tg[i] * psi[i].y;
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

// Keep rejected directions finite. The projection is unconditional.
__global__ void k_normalize(cufftDoubleComplex* delta, const double* norm,
                            int ng, double cutoff = 0.) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const double scale = *norm > cutoff ? 1. / *norm : 0.;
        delta[i].x *= scale;
        delta[i].y *= scale;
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

__global__ void short_direction_norm(cuDoubleComplex* direction, int count,
                                     double* norm, bool normalize) {
    using Reduction = cub::BlockReduce<double, kBlock>;
    __shared__ Reduction::TempStorage storage;
    __shared__ double inverse;
    double squared = 0;
    for (int index = threadIdx.x; index < count; index += kBlock) {
        const auto value = direction[index];
        squared += value.x * value.x + value.y * value.y;
    }
    const double total = Reduction(storage).Sum(squared);
    if (!threadIdx.x) {
        const double length = sqrt(total);
        *norm = length;
        inverse = length > 0 ? 1.0 / length : 0.0;
    }
    if (normalize) {
        __syncthreads();
        for (int index = threadIdx.x; index < count; index += kBlock) {
            direction[index].x *= inverse;
            direction[index].y *= inverse;
        }
    }
}

struct DavidsonState {
    int active, previous, destination, failure, remaining;
    bool frozen;
    // Per-solve residual threshold [Ha] and the warm-start guess block
    // (columns seeds..seeds+guesses) until the first capacity restart.
    double tolerance;
    int seeds, guesses;
    int pending_sweep = 0;
    bool first_sweep = true;
    double seed_bound = 0;
    int invalid_band = 0;
    double max_residual = 0, max_norm_error = 0;
};

// Keep the projected matrix a fixed size without reading rank back to the
// host. A dependent guess is a zero column. Move its decoupled eigenvalue
// above the entire seed spectrum using the seed block's infinity norm.
// By Rayleigh-Ritz at least nb physical roots lie below that bound.
// The seed block is unchanged until restart, which discards the guesses.
// Reduce one contiguous column per block (the projection is Hermitian).
__global__ void seed_bound(DavidsonState* state, const cuDoubleComplex* h,
                           int ld) {
    if (!state->first_sweep || !state->guesses || state->failure)
        return;
    double local = 0;
    for (int i = threadIdx.x; i < state->seeds; i += kBlock) {
        const auto z = h[size_t(blockIdx.x) * ld + i];
        local += fabs(z.x) + fabs(z.y);
    }
    using Reduction = cub::BlockReduce<double, kBlock>;
    __shared__ typename Reduction::TempStorage storage;
    const double sum = Reduction(storage).Sum(local);
    if (!threadIdx.x)
        atomic_max_nonneg(&state->seed_bound, sum);
}

constexpr double kSeedCutoff = 1e-12;
__global__ void exclude_dependent(const DavidsonState* state,
                                  cuDoubleComplex* h, int ld,
                                  const double* norms) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (state->frozen || state->failure || b >= state->guesses
        || norms[b] > kSeedCutoff)
        return;
    const int seeds = state->seeds;
    // Gershgorin: every seed Ritz value is <= bound, so a diagonal of
    // 2·bound + 1 keeps padded columns strictly above the occupied window.
    h[(seeds + b) * (ld + 1)] = {2 * state->seed_bound + 1, 0};
}

__device__ double fermi_fraction(double argument) {
    const double tail = exp(-fabs(argument));
    return (argument > 0 ? tail : 1.) / (1. + tail);
}

// Each band contributes once. Only the scalar bracket update depends on
// the preceding reduction. The SCF convergence and failure fields persist.
using BandReduction = cub::BlockReduce<double, kBlock>;

__global__ void reset_filling(FermiState* state) {
    state->mu = state->charge = state->beta = state->magnetization =
        state->band = state->entropy_energy = state->lower = state->upper = 0;
}

__global__ void spectrum_extent(const double* levels, int count,
                                FermiState* state) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    const double e = i < count ? levels[i] : 0;
    if (!isfinite(e))
        atomicExch(&state->failure, 1);
    __shared__ BandReduction::TempStorage temp;
    const double bound = BandReduction(temp).Sum(fabs(e));
    if (!threadIdx.x)
        atomicAdd(&state->upper, bound);
}

__global__ void start_search(FermiState* state, double width) {
    state->upper += 64 * width;
    state->lower = -state->upper;
}

__device__ void narrow(FermiState* state, double charge, int electrons) {
    if (charge == electrons)
        return;
    if (charge < electrons)
        state->lower = state->mu;
    else
        state->upper = state->mu;
    state->mu = (state->lower + state->upper) * .5;
}

__global__ void update_bracket(FermiState* state, int electrons) {
    narrow(state, state->charge, electrons);
    state->charge = 0;
}

constexpr int kBisections = 80;

// Levels are ordered spin, k-point, band.
__device__ double kpoint_weight(const double* weights, int kpoints, int bands,
                                int level) {
    return weights ? weights[level / bands % kpoints] : 1;
}

__global__ void trial_charge(const double* levels, int count, double scale,
                             double width, int electrons, FermiState* state,
                             int bands, const double* weights, int kpoints) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    const double e = i < count ? levels[i] : 0;
    if (i < count)
        scale *= kpoint_weight(weights, kpoints, bands, i);
    __shared__ BandReduction::TempStorage temp;
    // A panel fitting in one block can update its bracket at a block barrier.
    for (int step = 0; step < kBisections; ++step) {
        const double mu = state->mu;
        const double q =
            i < count ? scale * fermi_fraction((e - mu) / width) : 0;
        const double charge = BandReduction(temp).Sum(q);
        if (gridDim.x > 1) {
            if (!threadIdx.x)
                atomicAdd(&state->charge, charge);
            return;
        }
        __syncthreads();
        if (!threadIdx.x)
            narrow(state, charge, electrons);
        __syncthreads();
    }
}

__global__ void fill_spectrum(const double* levels, double* occupations,
                              FermiState* state, int bands, int channels,
                              int electrons, double width, int alpha,
                              const double* weights, int kpoints) {
    const int i = blockIdx.x * kBlock + threadIdx.x;
    const int spin_levels = bands * kpoints;
    double f = 0, band = 0, entropy = 0;
    if (i < spin_levels * channels) {
        const double e = levels[i];
        const double scale = 2. / channels;
        if (alpha >= 0) {
            f = scale
                * (i % bands < (i < spin_levels ? alpha : electrons - alpha));
        } else {
            const double x = (e - state->mu) / width;
            const double distance = fabs(x);
            f = scale * fermi_fraction(x);
            entropy =
                -width * scale
                * (log1p(exp(-distance)) + distance * fermi_fraction(distance));
        }
        occupations[i] = f;
        const double weight = kpoint_weight(weights, kpoints, bands, i);
        f *= weight;
        entropy *= weight;
        band = f * e;
    }
    __shared__ BandReduction::TempStorage temp;
    auto add = [&](double* total, double value) {
        const double sum = BandReduction(temp).Sum(value);
        if (!threadIdx.x)
            atomicAdd(total, sum);
        __syncthreads();
    };
    add(&state->charge, f);
    add(&state->band, band);
    if (channels == 2) {
        add(&state->magnetization, i < spin_levels ? f : -f);
        // Subtracting magnetization from charge loses small minority tails.
        add(&state->beta, i < spin_levels ? 0. : f);
    }
    if (alpha < 0)
        add(&state->entropy_energy, entropy);
}

__global__ void check_filling(FermiState* state, int electrons) {
    if (!isfinite(state->band) || !isfinite(state->entropy_energy)
        || fabs(state->charge - electrons) > 1e-9)
        state->failure = 1;
}

__global__ void initialize(DavidsonState* state, int initial, int rounds,
                           double tolerance, int seeds, int guesses) {
    *state = {initial, initial,   -1,    0,      rounds,
              false,   tolerance, seeds, guesses};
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
                                  int capacity) {
    if (capacity < ng && state->active + bands > capacity) {
        state->previous = state->active = bands;
        state->guesses = 0;
    }
}

#if CUDART_VERSION >= 12040
__global__ void begin_sweep(cudaGraphConditionalHandle handle,
                            DavidsonState* panel, FermiState* state,
                            bool scheduled, bool guarded, bool guessed,
                            double target) {
    // The Ritz cache holds no orbitals of this run before the first sweep.
    if (guessed && !state->iterations) {
        panel->active = panel->previous = panel->seeds;
        panel->guesses = 0;
    }
    if (scheduled) {
        // Match the CPU BandTolerance schedule without retrieving the norm.
        using Schedule = cpu::pw::internal::BandTolerance;
        const double trial =
            state->iterations == 0
                ? Schedule::kInitialHa
                : fmin(state->band_tolerance,
                       Schedule::kTightening * state->residual);
        const double level = fmax(target, trial);
        state->band_tolerance = panel->tolerance = level;
        if (guarded) // fixed_band_solve_target
            panel->tolerance =
                fmin(level, fmax(cpu::pw::internal::kFixedBandFloor,
                                 level * cpu::pw::internal::kFixedBandGuard));
    }
    cudaGraphSetConditional(handle, 1);
}

__global__ void check_projection(const DavidsonState* panel,
                                 FermiState* state) {
    if (panel->failure)
        state->failure = panel->failure;
}

__global__ void finish_iteration(FermiState* state, const double* terms,
                                 double ewald, double tolerance, int budget,
                                 double band_target, const double* ts,
                                 cudaGraphConditionalHandle handle) {
    state->previous = state->energy;
    state->energy = state->band - 2 * terms[1] - terms[2] + terms[1] + terms[0]
                    + ewald + state->entropy_energy;
    if (ts)
        state->energy += *ts;
    state->residual = terms[4];
    ++state->iterations;
    if (!isfinite(state->energy) || !isfinite(state->residual))
        state->failure = 1;
    state->converged = !state->failure && state->iterations > 2
                       && state->residual < tolerance
                       && state->band_tolerance <= band_target;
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

/// Davidson panel width: the seeds or eight blocks of bands, whichever is
/// larger. A problem at most twice that size keeps its whole space, so a
/// small subspace never restarts and converges like dev's growing panel.
inline int panel_capacity(int ng, int seeds, int bands) {
    const int base = std::max(seeds, 8 * bands);
    return ng <= 2 * base ? ng : base;
}

// Pair two-column panels cyclically. A short or absent panel contributes
// identity rotations for its missing columns.
struct ProjectionTile {
    int col[4];

    __device__ ProjectionTile(int pair, int round, int ring) {
        col[0] = 2 * ((round + pair) % ring);
        col[1] = col[0] + 1;
        col[2] = 2 * (pair ? (round + ring - pair) % ring : ring);
        col[3] = col[2] + 1;
    }

    // Three matchings cover the six pivots of a four-column tile.
    __device__ static int first(int step, int pair) {
        return pair ? (step == 0 ? 2 : 1) : 0;
    }
    __device__ static int second(int step, int pair) {
        return first(step, pair) ^ (step + 1);
    }

    __device__ void apply(cuDoubleComplex* data, int stride, int active,
                          const cuDoubleComplex* angles,
                          const cuDoubleComplex* phases, bool left) const {
        cuDoubleComplex v[4]{};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (col[i] < active)
                v[i] = data[col[i] * stride];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const auto angle = angles[i];
            if (angle.y != 0) {
                auto phase = phases[i];
                if (left)
                    phase.y = -phase.y;
                rotate_pair(v[first(i / 2, i % 2)], v[second(i / 2, i % 2)],
                            phase, angle.x, angle.y);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (col[i] < active)
                data[col[i] * stride] = v[i];
    }
};

__global__ void diagonalize_projection(cuDoubleComplex* matrix, int width,
                                       cuDoubleComplex* vectors,
                                       cuDoubleComplex* angles,
                                       cuDoubleComplex* phases,
                                       DavidsonState* state) {
    auto grid = cooperative_groups::this_grid();
    if (state->frozen || state->failure)
        return;
    const int active = state->active;
    const int lane = threadIdx.x;
    for (int index = grid.thread_rank(); index < width * width;
         index += grid.size()) {
        const int row = index % width, col = index / width;
        vectors[index] = {double(row == col && row < active), 0};
        if (row > col) {
            const auto upper = matrix[row * width + col];
            matrix[index] = {upper.x, -upper.y};
        }
    }
    if (!grid.thread_rank())
        state->pending_sweep = 0;
    grid.sync();
    // A column has at most active - 1 off-diagonal entries. Bound their
    // combined L2 norm by the requested Davidson residual even for tight
    // final solves, keeping the existing absolute ceiling for loose solves.
    const double pivot = fmin(1e-14, state->tolerance / sqrt(double(active)));
    const int pairs = (active + 3) / 4;
    const int ring = 2 * pairs - 1;
    const int tiles = (active + blockDim.x - 1) / blockDim.x;
    __shared__ cuDoubleComplex local[4][4];
    __shared__ cuDoubleComplex angle[2], phase[2];
    for (int sweep = 1; sweep <= 48; ++sweep) {
        for (int round = 0; round < ring; ++round) {
            // Compute each local unitary as six plane rotations. Update the
            // diagonal tile here, annihilating pivots exactly even when the
            // Davidson tolerance approaches machine precision.
            for (int pair = blockIdx.x; pair < pairs; pair += gridDim.x) {
                const ProjectionTile tile(pair, round, ring);
                int r = lane % 4, c = lane / 4;
                if (lane < 16 && tile.col[c] < active && tile.col[r] < active)
                    local[c][r] = matrix[tile.col[c] * width + tile.col[r]];
                __syncthreads();
#pragma unroll
                for (int step = 0; step < 3; ++step) {
                    const int p = lane % 2;
                    const int i = ProjectionTile::first(step, p);
                    const int j = ProjectionTile::second(step, p);
                    if (lane < 2) {
                        angle[p] = {1, 0};
                        if (tile.col[i] < active && tile.col[j] < active) {
                            const auto z = local[j][i];
                            const double magnitude = hypot(z.x, z.y);
                            if (!isfinite(magnitude))
                                atomicExch(&state->failure, -1);
                            else if (magnitude >= pivot) {
                                const double low = local[i][i].x,
                                             high = local[j][j].x;
                                const double gap = .5 * (high - low);
                                const double t =
                                    magnitude
                                    / (gap
                                       + copysign(hypot(gap, magnitude), gap));
                                const double cosine = rsqrt(1 + t * t);
                                angle[p] = {cosine, t * cosine};
                                phase[p] = {z.x / magnitude, -z.y / magnitude};
                                local[i][i] = {low - t * magnitude, 0};
                                local[j][j] = {high + t * magnitude, 0};
                                local[i][j] = local[j][i] = {0, 0};
                                phases[6 * pair + 2 * step + p] = phase[p];
                            }
                        }
                        angles[6 * pair + 2 * step + p] = angle[p];
                    }
                    __syncthreads();
                    const int k = lane / 2;
                    const bool update = lane < 8 && k != i && k != j
                                        && tile.col[k] < active
                                        && angle[p].y != 0;
                    if (update)
                        rotate_pair(local[i][k], local[j][k], phase[p],
                                    angle[p].x, angle[p].y);
                    __syncthreads();
                    if (update)
                        rotate_pair(local[k][i], local[k][j],
                                    {phase[p].x, -phase[p].y}, angle[p].x,
                                    angle[p].y);
                    __syncthreads();
                }
                if (lane < 16 && tile.col[c] < active && tile.col[r] < active)
                    matrix[tile.col[c] * width + tile.col[r]] = local[c][r];
                __syncthreads();
            }
            grid.sync();
            // Each block owns a strip of rows (right multiply) or columns
            // (left multiply). The Ritz vectors only need the right pass.
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                for (int task = blockIdx.x; task < pairs * tiles;
                     task += gridDim.x) {
                    const int pair = task % pairs;
                    const int row = task / pairs * blockDim.x + lane;
                    if (row >= active)
                        continue;
                    const ProjectionTile tile(pair, round, ring);
                    const auto* a = angles + 6 * pair;
                    if (a[0].y == 0 && a[1].y == 0 && a[2].y == 0 && a[3].y == 0
                        && a[4].y == 0 && a[5].y == 0)
                        continue;
                    const auto* ph = phases + 6 * pair;
                    if (!pass)
                        tile.apply(vectors + row, width, active, a, ph, false);
                    if (row / 2 != tile.col[0] / 2
                        && row / 2 != tile.col[2] / 2)
                        tile.apply(matrix + (pass ? row * width : row),
                                   pass ? 1 : width, active, a, ph, pass);
                }
                grid.sync();
            }
        }
        // Certify that the next sweep would be empty without paying three
        // grid barriers per round. Check both triangles since the schedule
        // reads either orientation and roundoff can break exact symmetry.
        bool pending = false;
        for (int index = grid.thread_rank(); index < active * active;
             index += grid.size()) {
            const int row = index % active, col = index / active;
            if (row != col) {
                const auto z = matrix[col * width + row];
                if (!(hypot(z.x, z.y) < pivot)) {
                    pending = true;
                    break;
                }
            }
        }
        if (__syncthreads_or(pending) && !lane)
            atomicExch(&state->pending_sweep, sweep);
        grid.sync();
        if (state->pending_sweep != sweep)
            break;
        if (sweep == 48 && !grid.thread_rank() && !state->failure)
            state->failure = -2;
    }
    for (int i = grid.thread_rank(); i < active; i += grid.size()) {
        angles[i] = matrix[i * width + i];
        if (!isfinite(angles[i].x))
            atomicCAS(&state->failure, 0, -3);
    }
}

// Rank each column independently, breaking ties by its original index.
// Reuse the discarded projection for the sorted Ritz coefficients.
__global__ void select_ritz(const cuDoubleComplex* diagonal, int width,
                            const cuDoubleComplex* vectors, int bands,
                            cuDoubleComplex* sorted, double* roots,
                            DavidsonState* state) {
    const int col = blockIdx.x;
    const int active = state->active;
    if (state->failure || state->frozen || col >= active)
        return;
    const double value = diagonal[col].x;
    int preceding = 0;
    for (int i = threadIdx.x; i < active; i += blockDim.x)
        preceding +=
            diagonal[i].x < value || (diagonal[i].x == value && i < col);
    using Reduction = cub::BlockReduce<int, kBlock>;
    __shared__ Reduction::TempStorage storage;
    __shared__ int rank;
    int total = Reduction(storage).Sum(preceding);
    if (!threadIdx.x)
        rank = total;
    __syncthreads();
    if (rank >= bands)
        return;
    if (!threadIdx.x)
        roots[rank] = value;
    for (int row = threadIdx.x; row < width; row += blockDim.x)
        sorted[rank * width + row] = vectors[col * width + row];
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

__global__ void accept_direction(const double* norms, DavidsonState* state,
                                 int capacity) {
    state->destination = -1;
    if (state->failure || state->frozen || state->active == capacity)
        return;
    if (!isfinite(norms[0]) || !isfinite(norms[1]) || !isfinite(norms[2])) {
        state->failure = -3;
        return;
    }
    // As on the CPU, only the normalized, twice-projected norm decides
    // independence; the raw preconditioned size only has to be nonzero.
    if (norms[0] >= state->tolerance && norms[1] > 0 && norms[2] >= 1e-12)
        state->destination = state->active++;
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

__global__ void finish_round(DavidsonState* state) {
    state->first_sweep = false;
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

/// δ = −R / (T(G) − ε), damped near degeneracy (same policy as CPU).
__global__ void k_precondition(cufftDoubleComplex* __restrict__ r,
                               const double* __restrict__ tg, const double* eps,
                               int ng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        double denom = tg[i] - *eps;
        // Clamp keeps the T(G) ~ eps crossing from amplifying noise.
        if (fabs(denom) < 1e-2)
            denom = (denom >= 0 ? 1e-2 : -1e-2);
        double inv = -1.0 / denom;
        r[i].x *= inv;
        r[i].y *= inv;
    }
}

/// β_{j}(G_i) = (4π/√Ω)·(−i)^l·Y_lm(Ĝ)·f_l(G)·exp(−iG·R_a), column-major
/// (ng × ncol). Zero outside the radial table. Retain every nonzero amplitude.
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
        const int l = col_l[j];
        const double y = cpu::pw::internal::real_spherical_harmonic(
            l, col_m[j], Gx, Gy, Gz, Gr);
        double phase = Gx * col_pos[3 * j] + Gy * col_pos[3 * j + 1]
                       + Gz * col_pos[3 * j + 2];
        double c = cos(phase), s = sin(phase);
        const auto il = cpu::pw::internal::minus_i_power(l);
        const double re_il = il.re, im_il = il.im;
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
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&p, n * sizeof(T)));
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
    // A throwing handle or allocation must not leak the ones created before
    // it: release() tolerates partially constructed state.
    try {
        if (!stream_) {
            ATV_CUDA_CHECK(cudaStreamCreate(&stream_));
            owns_stream_ = true;
        }
        // CPU plans in fft.cpp are (nz, ny, nx) with x fastest; match exactly.
        int shape[]{nz_, ny_, nx_};
        size_t workspace = 0;
        for (auto* plan : {&fft_plan_, &panel_plan_}) {
            size_t bytes = 0;
            check_cufft(cufftCreate(plan), "create band FFT");
            check_cufft(cufftSetAutoAllocation(*plan, 0),
                        "disable FFT allocation");
            check_cufft(cufftMakePlanMany(*plan, 3, shape, nullptr, 1, nr_,
                                          nullptr, 1, nr_, CUFFT_Z2Z,
                                          plan == &fft_plan_ ? 1 : n_bands_,
                                          &bytes),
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
        check_cublas(
            cublasSetPointerMode(blas_dev_, CUBLAS_POINTER_MODE_DEVICE),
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
        d_nrm_ = device_alloc<double>(3 + n_bands_);
        d_inv_ = device_alloc<double>(2);
        d_state_ = device_alloc<unsigned char>(sizeof(DavidsonState));
        d_spectrum_ = device_alloc<double>(n_bands_);
    } catch (...) {
        release();
        throw;
    }
}

void DeviceBandSolver::free_sweeps() noexcept {
    for (auto sweep : sweeps_)
        if (sweep)
            cudaGraphExecDestroy(sweep);
    sweeps_.clear();
    swept_veff_ = nullptr;
}

void DeviceBandSolver::free_tables() {
    free_sweeps();
    table_shape_ = {};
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
    ritz_stride_ = 0;
    ritz_spins_ = 0;
    device_free(d_beta_storage_);
    d_beta_ = nullptr;
    device_free(d_proj_c_);
    // Views into what was just freed.
    d_idx_ = nullptr;
    d_tg_ = nullptr;
    d_betad_ = nullptr;
    d_sub0_ = nullptr;
    ng_ = 0;
    n_proj_ = 0;
    n_sub0_ = 0;
    bound_k_ = -1;
}

DeviceBandSolver::~DeviceBandSolver() { release(); }

void DeviceBandSolver::free_scf_graph() noexcept {
    if (scf_graph_)
        cudaGraphExecDestroy(scf_graph_);
    if (run_)
        cudaGraphDestroy(run_);
    scf_graph_ = nullptr;
    run_ = nullptr;
}

void DeviceBandSolver::free_levels() noexcept {
    device_free(d_levels_);
    d_occupations_ = nullptr;
    if (h_spin_occ_)
        cudaFreeHost(h_spin_occ_);
    h_spin_occ_ = nullptr;
    level_count_ = 0;
}

void DeviceBandSolver::release() noexcept {
    if (stream_)
        cudaStreamSynchronize(stream_);
    free_scf_graph();
    free_levels();
    device_free(d_grid_);
    free_tables();
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_trial_);
    device_free(d_hdelta_);
    device_free(d_hs_);
    device_free(d_eig_);
    device_free(d_evd_work_);
    device_free(d_work_);
    device_free(d_ovlp_);
    device_free(d_nrm_);
    device_free(d_inv_);
    device_free(d_state_);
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

bool DeviceBandSolver::fits(int fft_nx, int fft_ny, int fft_nz, int n_bands,
                            cudaStream_t stream, double tolerance) const {
    return nx_ == fft_nx && ny_ == fft_ny && nz_ == fft_nz
           && n_bands_ == n_bands && stream_ == stream
           && tolerance_ == tolerance;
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

    const auto previous_ng = k_ng_, previous_ncol = k_ncol_,
               previous_nsub = k_nsub_;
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
        // Flatten (atom, projector, m) into β columns. f_G offsets are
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

    // Cache immutable, rotated KB columns for small meshes. Limit extra
    // storage to kBetaCacheBytes so a dense mesh retains the single-sphere
    // footprint (policy: a few % of the smallest supported device).
    constexpr std::size_t kBetaCacheBytes = std::size_t(64) << 20;
    const auto largest = std::size_t(max_ng) * max_ncol;
    constexpr std::size_t extra = kBetaCacheBytes / sizeof(cufftDoubleComplex);
    k_beta_offset_.resize(n_k);
    std::size_t beta_count = 0;
    for (int ik = 0; ik < n_k; ++ik) {
        const auto count = std::size_t(k_ng_[ik]) * k_ncol_[ik];
        if (count > largest + extra - beta_count) {
            k_beta_offset_.clear();
            beta_count = largest;
            break;
        }
        k_beta_offset_[ik] = beta_count;
        beta_count += count;
    }

    // Moving atoms change the values in these tables, not their layout: equal
    // extents keep the buffers and the captured sweeps that point into them.
    const std::array<std::size_t, 6> shape{h_idx.size(), h_cl.size(),
                                           h_fg.size(),  h_sub0.size(),
                                           beta_count,   std::size_t(max_ncol)};
    const bool keep = table_shape_ == shape && previous_ng == k_ng_
                      && previous_ncol == k_ncol_ && previous_nsub == k_nsub_;
    if (!keep) {
        free_tables();
        // Fail with the figure rather than a bare cudaMalloc error. The subspace
        // block dominates; k-batching is the answer if a cell ever exceeds this.
        const std::size_t bytes =
            h_idx.size() * sizeof(int) + h_tg.size() * sizeof(double)
            + (h_qx.size() + h_qy.size() + h_qz.size()) * sizeof(double)
            + (h_cl.size() + h_cm.size() + h_co.size() + h_cn.size()
               + h_cia.size())
                  * sizeof(int)
            + (h_cd.size() + h_cp.size() + h_fg.size()) * sizeof(double)
            + h_sub0.size() * sizeof(cufftDoubleComplex)
            + beta_count * sizeof(cufftDoubleComplex);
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
    }

    auto upload_i = [this, keep](const std::vector<int>& h, int*& d) {
        if (h.empty())
            return;
        if (!keep)
            d = device_alloc<int>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
    };
    auto upload_d = [this, keep](const std::vector<double>& h, double*& d) {
        if (h.empty())
            return;
        if (!keep)
            d = device_alloc<double>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_));
    };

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
        if (!keep)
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
        max_capacity =
            std::max(max_capacity,
                     panel_capacity(k_ng_[point], k_nsub_[point], n_bands_));
    ensure_subspace_capacity(max_ng, std::max(max_capacity, n_bands_ + 2));

    // Packed β per k when it fits the cache budget, else one sphere rebuilt
    // by bind_kpoint; ⟨β|ψ⟩ for at most one n_bands panel.
    if (max_ncol > 0) {
        if (!keep)
            d_beta_storage_ = device_alloc<cufftDoubleComplex>(beta_count);
        if (!k_beta_offset_.empty())
            for (int ik = 0; ik < n_k; ++ik)
                if (k_ncol_[ik])
                    build_beta(ik, d_beta_storage_ + k_beta_offset_[ik]);
        if (!keep)
            d_proj_c_ =
                device_alloc<cufftDoubleComplex>(size_t(max_ncol) * n_bands_);
    }
    // A sweep also points into the subspace buffers, which grow with the
    // layout only, and at the potential grid.
    if (!keep || swept_veff_ != veff_r_)
        free_sweeps();
    sweeps_.resize(n_k);
    if (veff_r_ && !swept_veff_) {
        for (int point = 0; point < n_k; ++point) {
            bind_kpoint(point);
            capture_sweep();
        }
        swept_veff_ = veff_r_;
    }
    table_shape_ = shape;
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

    d_beta_ = nullptr;
    if (n_proj_ > 0) {
        if (k_beta_offset_.empty())
            build_beta(ik, d_beta_storage_);
        d_beta_ =
            d_beta_storage_ + (k_beta_offset_.empty() ? 0 : k_beta_offset_[ik]);
    }
}

void DeviceBandSolver::build_beta(int ik, cufftDoubleComplex* destination) {
    const auto go = k_goff_[ik], co = k_coff_[ik];
    const dim3 grid(n_blocks(k_ng_[ik]), k_ncol_[ik]);
    k_build_beta<<<grid, kBlock, 0, stream_>>>(
        d_qx_all_ + go, d_qy_all_ + go, d_qz_all_ + go, d_cl_all_ + co,
        d_cm_all_ + co, d_cp_all_ + 3 * co, d_co_all_ + co, d_cn_all_ + co,
        d_fg_all_ ? d_fg_all_ + k_fgoff_[ik] : nullptr, pref_, k_ng_[ik],
        k_ncol_[ik], destination);
    ATV_CUDA_CHECK(cudaGetLastError());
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
    d_hs_ = device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
    d_eig_ = device_alloc<double>(cap);
    // Six rotations per pair, reused as Davidson scratch after projection.
    const size_t rotations = 6 * ((cap + 3) / 4);
    d_work_ = device_alloc<cufftDoubleComplex>(std::max(ngs, rotations));
    d_ovlp_ = device_alloc<cufftDoubleComplex>(rotations);
    int device, sms, per_sm;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, diagonalize_projection, 32, 0));
    resident_blocks_ = sms * per_sm;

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
        d_grid_, veff_r_, nr_);
    check_cufft(cufftExecZ2Z(columns == 1 ? fft_plan_ : panel_plan_, d_grid_,
                             d_grid_, CUFFT_FORWARD),
                "Z2Z forward (H·psi)");
    k_gather_combine<<<dim3(n_blocks(ng_), columns), kBlock, 0, stream_>>>(
        d_grid_, d_idx_, d_tg_, psi, 1.0 / static_cast<double>(nr_), ng_, hpsi,
        nr_);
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

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter,
                             double tolerance, bool reuse, int spin) {
    require_bound(rho_accum_, veff_r_);
    if (bound_k_ < 0)
        throw std::runtime_error(
            "DeviceBandSolver::solve: bind_kpoint() must select a k-point "
            "built by build_kpoints() first");
    if (!(tolerance > 0) || !std::isfinite(tolerance))
        throw std::invalid_argument(
            "Davidson requires a finite positive tolerance");
    int nb = n_bands_;

    eigenvalues.resize({static_cast<std::size_t>(nb)});
    enqueue_solve(max_iter, tolerance,
                  reuse ? cached_ritz(bound_k_, spin) : nullptr);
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

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter) {
    solve(eigenvalues, max_iter, tolerance_, false, 0);
}

void DeviceBandSolver::enqueue_solve(int max_iter, double tolerance,
                                     const cufftDoubleComplex* guesses) {
    initialize_panel(max_iter, tolerance, guesses);
    if (sweeps_[bound_k_])
        ATV_CUDA_CHECK(cudaGraphLaunch(sweeps_[bound_k_], stream_));
    else
        for (int round = 0; round < std::min(max_iter, 40); ++round)
            enqueue_sweep();
}

void DeviceBandSolver::initialize_panel(int max_iter, double tolerance,
                                        const cufftDoubleComplex* guesses) {
    const int ng = ng_, nb = n_bands_;

    // ── Initial subspace ──
    // Identical to the CPU solver, but built once per k-point by
    // build_kpoints() rather than per SCF iteration: init_subspace() is a
    // pure function of the geometry, so this copy is device→device and no
    // O(n_G) array crosses PCIe here.
    if (max_iter < 1)
        throw std::invalid_argument(
            "Davidson requires a positive iteration budget");
    const int rounds = n_sub0_ == ng ? 1 : std::min(max_iter, 40);
    const int capacity = panel_capacity(ng, n_sub0_, nb);
    // Warm-start guesses (this k-point's previous orbitals) need one free
    // block beyond the seeds; a full panel solves without them.
    const int guess_count = guesses && n_sub0_ + nb < capacity ? nb : 0;
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    initialize<<<1, 1, 0, stream_>>>(state, n_sub0_ + guess_count, rounds,
                                     tolerance, n_sub0_, guess_count);
    ATV_CUDA_CHECK(cudaMemsetAsync(d_evd_work_, 0,
                                   static_cast<size_t>(capacity) * capacity
                                       * sizeof(cufftDoubleComplex),
                                   stream_));
    const auto bytes = static_cast<size_t>(ng) * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(cudaMemsetAsync(d_ritz_, 0, nb * bytes, stream_));
    ATV_CUDA_CHECK(
        cudaMemsetAsync(d_spectrum_, 0, nb * sizeof(double), stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_sub_, 0, capacity * bytes, stream_));
    ATV_CUDA_CHECK(cudaMemsetAsync(d_hsub_, 0, capacity * bytes, stream_));
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_sub_, d_sub0_, n_sub0_ * bytes,
                                   cudaMemcpyDeviceToDevice, stream_));
    if (guess_count > 0) {
        // Retain the independent pool: project each guess twice against the
        // columns before it and zero the numerically dependent ones, whose
        // projected roots exclude_dependent then lifts above the window.
        const cuDoubleComplex c_one{1.0, 0.0}, c_zero{0.0, 0.0},
            c_mone{-1.0, 0.0};
        ATV_CUDA_CHECK(cudaMemcpyAsync(
            d_sub_ + static_cast<size_t>(n_sub0_) * ng, guesses,
            guess_count * bytes, cudaMemcpyDeviceToDevice, stream_));
        for (int b = 0; b < guess_count; ++b) {
            const int width = n_sub0_ + b;
            auto* column = d_sub_ + static_cast<size_t>(width) * ng;
            for (int pass = 0; pass < 2; ++pass) {
                check_cublas(cublasZgemv(blas_, CUBLAS_OP_C, ng, width, &c_one,
                                         d_sub_, ng, column, 1, &c_zero,
                                         d_ovlp_, 1),
                             "Zgemv guess overlap");
                check_cublas(cublasZgemv(blas_, CUBLAS_OP_N, ng, width, &c_mone,
                                         d_sub_, ng, d_ovlp_, 1, &c_one, column,
                                         1),
                             "Zgemv guess project-out");
            }
            check_cublas(cublasDznrm2(blas_dev_, ng, column, 1, d_nrm_ + 3 + b),
                         "Dznrm2 guess");
            k_normalize<<<n_blocks(ng), kBlock, 0, stream_>>>(
                column, d_nrm_ + 3 + b, ng, kSeedCutoff);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
    }
    const int initial = n_sub0_ + guess_count;
    for (int col = 0; col < initial;) {
        const auto offset = static_cast<size_t>(col) * ng;
        const int columns = initial - col >= nb ? nb : 1;
        apply_h(d_sub_ + offset, d_hsub_ + offset, columns);
        col += columns;
    }
}

void DeviceBandSolver::fill_fermi(const double* spectrum, double* occupations,
                                  FermiState* state, int bands, int channels,
                                  int electrons, double width,
                                  cudaStream_t stream, int fixed_alpha,
                                  const double* weights, int kpoints) {
    if (bands < 1 || (channels != 1 && channels != 2) || electrons <= 0
        || electrons > 2 * bands || fixed_alpha < -1 || kpoints < 1
        || (!weights && kpoints != 1)
        || (fixed_alpha < 0 && (!std::isfinite(width) || width <= 0))
        || (fixed_alpha >= 0
            && (fixed_alpha > bands || electrons < fixed_alpha
                || electrons - fixed_alpha > bands
                || (channels == 1 && electrons != 2 * fixed_alpha))))
        throw std::invalid_argument("invalid PW spectrum or filling");
    const int count = bands * channels * kpoints;
    const int blocks = n_blocks(count);
    reset_filling<<<1, 1, 0, stream>>>(state);
    if (fixed_alpha < 0) {
        spectrum_extent<<<blocks, kBlock, 0, stream>>>(spectrum, count, state);
        start_search<<<1, 1, 0, stream>>>(state, width);
        for (int step = 0; step < kBisections; ++step) {
            trial_charge<<<blocks, kBlock, 0, stream>>>(
                spectrum, count, 2. / channels, width, electrons, state, bands,
                weights, kpoints);
            if (blocks == 1)
                break;
            update_bracket<<<1, 1, 0, stream>>>(state, electrons);
        }
    }
    fill_spectrum<<<blocks, kBlock, 0, stream>>>(
        spectrum, occupations, state, bands, channels, electrons, width,
        fixed_alpha, weights, kpoints);
    check_filling<<<1, 1, 0, stream>>>(state, electrons);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::enqueue_scf(DeviceDensity& density, int channels,
                                   int electrons, double width, double volume,
                                   double ewald, double tolerance, int budget,
                                   std::span<const AccReal> weights,
                                   FermiState* destination, int fixed_alpha) {
#if CUDART_VERSION >= 12040
    if (budget < 1 || n_kpts_ < 1 || std::ssize(weights) != n_kpts_
        || density.stream() != stream_)
        throw std::invalid_argument("invalid PW SCF graph binding");
    // The previous run ended with a host read, so its graph has finished.
    free_scf_graph();
    // Restricted loops follow BandTolerance and add the last orbitals to the
    // independent seeds. Closed shells keep guard digits, because Pulay
    // extrapolates the densities they form (fixed_band_solve_target). Spin
    // smearing reuses the orbitals on a k mesh.
    const bool scheduled = channels == 1;
    const bool guarded = scheduled && fixed_alpha >= 0;
    const bool guessed = scheduled || (fixed_alpha < 0 && n_kpts_ > 1);
    ensure_ritz_cache(channels);
    if (guessed)
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_ritz_cache_, 0, channels * ritz_stride_ * sizeof(*d_ritz_cache_),
            stream_));
    const std::size_t spin_levels = std::size_t(n_kpts_) * n_bands_;
    const std::size_t levels = channels * spin_levels;
    const bool read_spectrum = channels == 2 && fixed_alpha < 0;
    if (level_count_ != levels || read_spectrum != bool(h_spin_occ_)) {
        free_levels();
        d_levels_ = device_alloc<double>(2 * levels + n_kpts_);
        if (read_spectrum)
            ATV_CUDA_CHECK(
                cudaMallocHost(&h_spin_occ_, levels * sizeof(double)));
        level_count_ = levels;
    }
    d_occupations_ = d_levels_ + levels;
    double* const occupations = d_occupations_;
    double* const d_weights = d_levels_ + 2 * levels;
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_weights, weights.data(),
                                   weights.size_bytes(), cudaMemcpyHostToDevice,
                                   stream_));
    if (!destination && !d_fermi_)
        d_fermi_ = device_alloc<FermiState>(1);
    if (!destination && !h_fermi_)
        ATV_CUDA_CHECK(cudaMallocHost(&h_fermi_, sizeof(FermiState)));
    owns_result_ = !destination;
    auto* state = destination ? destination : d_fermi_;
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(FermiState), stream_));
    ATV_CUDA_CHECK(cudaGraphCreate(&run_, 0));
    cudaGraphConditionalHandle outer;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &outer, run_, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = outer;
    cudaGraphNode_t loop;
    ATV_CUDA_CHECK(cudaGraphAddNode(&loop, run_, nullptr, nullptr, 0, &params));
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
            if (density.ts)
                density.update_ts();
            density.assemble_veff();
        }
        for (int spin = 0; spin < channels; ++spin) {
            if (channels == 2)
                density.assemble_veff_spin(spin);
            for (int point = 0; point < n_kpts_; ++point) {
                bind_kpoint(point);
                initialize_panel(40, tolerance_,
                                 guessed ? cached_ritz(point, spin) : nullptr);
                cudaGraphConditionalHandle inner;
                ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(
                    &inner, body, 0, cudaGraphCondAssignDefault));
                auto* panel = reinterpret_cast<DavidsonState*>(d_state_);
                begin_sweep<<<1, 1, 0, stream_>>>(inner, panel, state,
                                                  scheduled, guarded, guessed,
                                                  tolerance_);
                cudaStreamCaptureStatus status;
                const cudaGraphNode_t* tails = nullptr;
                size_t count = 0;
                ATV_CUDA_CHECK(
                    cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr,
                                             &tails, nullptr, &count));
                std::vector<cudaGraphNode_t> dependencies(tails, tails + count);
                end();
                cudaGraphNodeParams sweep{};
                sweep.type = cudaGraphNodeTypeConditional;
                sweep.conditional.type = cudaGraphCondTypeWhile;
                sweep.conditional.size = 1;
                sweep.conditional.handle = inner;
                cudaGraphNode_t node;
                ATV_CUDA_CHECK(cudaGraphAddNode(
                    &node, body, dependencies.data(), nullptr, count, &sweep));
                begin(sweep.conditional.phGraph_out[0]);
                enqueue_sweep();
                repeat_sweep<<<1, 1, 0, stream_>>>(panel, inner);
                end();
                begin(body, &node);
                check_projection<<<1, 1, 0, stream_>>>(panel, state);
                ATV_CUDA_CHECK(cudaMemcpyAsync(
                    d_levels_ + spin * spin_levels + point * n_bands_,
                    d_spectrum_, n_bands_ * sizeof(double),
                    cudaMemcpyDeviceToDevice, stream_));
                stash_ritz(spin);
            }
        }
        fill_fermi(d_levels_, occupations, state, n_bands_, channels, electrons,
                   width, stream_, fixed_alpha, d_weights, n_kpts_);
        for (int spin = 0; spin < channels; ++spin) {
            density.zero_accumulator();
            for (int point = 0; point < n_kpts_; ++point) {
                bind_kpoint(point);
                accumulate_device_density(cached_ritz(point, spin),
                                          occupations + spin * spin_levels
                                              + point * n_bands_,
                                          volume, weights[point]);
            }
            if (channels == 2)
                density.collect_spin_out(spin);
            else
                density.collect();
        }
        // Contract potentials with the density that generated them. collect()
        // saved the restricted input and exposed the unmixed output. Spin
        // mixing itself writes the joint residual into the same scalar packet.
        const double* terms = channels == 2
                                  ? density.reduce_spin_device(volume)
                                  : density.reduce_device(volume, true);
        if (channels == 2)
            density.mix_spin(0, &state->iterations);
        else
            density.mix(0, &state->iterations);
        finish_iteration<<<1, 1, 0, stream_>>>(
            state, terms, ewald, tolerance, budget, tolerance_,
            density.ts ? density.ts->correction() : nullptr, outer);
        end();
    } catch (...) {
        if (capturing) {
            cudaGraph_t captured{};
            cudaStreamEndCapture(stream_, &captured);
        }
        throw;
    }
    ATV_CUDA_CHECK(cudaGraphInstantiate(&scf_graph_, run_, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(scf_graph_, stream_));
    if (h_spin_occ_)
        ATV_CUDA_CHECK(cudaMemcpyAsync(h_spin_occ_, occupations,
                                       levels * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_));
#else
    throw std::runtime_error("the PW SCF graph requires CUDA 12.4");
#endif
}

FermiState DeviceBandSolver::retrieve_fermi() {
    if (!owns_result_)
        throw std::logic_error("no standalone SCF result");
    ATV_CUDA_CHECK(cudaMemcpyAsync(h_fermi_, d_fermi_, sizeof(FermiState),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    if (h_fermi_->failure)
        throw std::runtime_error(
            "PW SCF band projection, filling or reduction failed");
    return *h_fermi_;
}

void DeviceBandSolver::accumulate_device_density(
    const cufftDoubleComplex* panel, const double* occupations, double volume,
    double weight) {
    inverse_panel(panel, n_bands_);
    k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(
        d_grid_, weight / volume, nr_, rho_accum_, occupations, n_bands_);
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
    const int capacity = panel_capacity(ng, n_sub0_, nb);
    const int n_sub = capacity;
    auto* state = reinterpret_cast<DavidsonState*>(d_state_);
    const cuDoubleComplex c_one{1.0, 0.0}, c_zero{0.0, 0.0}, c_mone{-1.0, 0.0};
    // Subspace Hamiltonian Hs = Vᴴ (HV)
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_sub, n_sub, ng, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_hs_), n_sub),
        "Zgemm V^H HV");
    seed_bound<<<n_sub0_, kBlock, 0, stream_>>>(state, d_hs_, n_sub);
    exclude_dependent<<<n_blocks(nb), kBlock, 0, stream_>>>(state, d_hs_, n_sub,
                                                            d_nrm_ + 3);
    ATV_CUDA_CHECK(cudaGetLastError());
    int width = n_sub;
    const int blocks =
        std::min(resident_blocks_, ((width + 3) / 4) * ((width + 31) / 32));
    void* args[] = {&d_hs_, &width, &d_evd_work_, &d_work_, &d_ovlp_, &state};
#ifdef ATV_GPU_HIP
    ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
        reinterpret_cast<const void*>(diagonalize_projection), blocks, 32, args,
        0, stream_));
#else
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(diagonalize_projection, blocks,
                                               32, args, 0, stream_));
#endif
    select_ritz<<<width, kBlock, 0, stream_>>>(d_work_, width, d_evd_work_, nb,
                                               d_hs_, d_eig_, state);
    ATV_CUDA_CHECK(cudaGetLastError());

    // ritz = V·X ; H·ritz = (HV)·X (H is linear, so no re-apply needed)
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_trial_), ng),
        "Zgemm ritz");
    check_cublas(
        cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                    reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                    reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                    &c_zero, reinterpret_cast<cuDoubleComplex*>(d_hritz_), ng),
        "Zgemm Hritz");

    commit_ritz<<<n_blocks(ng * nb), kBlock, 0, stream_>>>(
        state, ng, nb, d_trial_, d_eig_, d_ritz_, d_spectrum_);
    ATV_CUDA_CHECK(cudaGetLastError());
    restart_panel<<<n_blocks(capacity * ng), kBlock, 0, stream_>>>(
        state, ng, nb, capacity, d_ritz_, d_hritz_, d_sub_, d_hsub_);
    prepare_expansion<<<1, 1, 0, stream_>>>(state, ng, nb, capacity);
    const auto direction_norm = [&](double* norm, double* inverse) {
        if (ng <= 16 * kBlock) {
            short_direction_norm<<<1, kBlock, 0, stream_>>>(d_work_, ng, norm,
                                                            inverse != nullptr);
            ATV_CUDA_CHECK(cudaGetLastError());
            return;
        }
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
        k_residual<<<n_blocks(ng), kBlock, 0, stream_>>>(
            d_hritz_ + static_cast<size_t>(b) * ng,
            d_ritz_ + static_cast<size_t>(b) * ng, eps, ng, d_work_);
        ATV_CUDA_CHECK(cudaGetLastError());

        direction_norm(d_nrm_, nullptr);

        k_precondition<<<n_blocks(ng), kBlock, 0, stream_>>>(d_work_, d_tg_,
                                                             eps, ng);
        ATV_CUDA_CHECK(cudaGetLastError());

        // Normalize first (scale-free drop threshold), then TWO
        // Gram-Schmidt passes — same policy as the CPU solver:
        // one pass loses orthogonality at large n_sub and the
        // standard Rayleigh-Ritz drifts below the spectrum.
        direction_norm(d_nrm_ + 1, d_inv_);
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

        direction_norm(d_nrm_ + 2, d_inv_ + 1);

        accept_direction<<<1, 1, 0, stream_>>>(d_nrm_, state, capacity);
        append_direction<<<n_blocks(ng), kBlock, 0, stream_>>>(
            state, ng, d_work_, d_trial_ + size_t(b) * ng, d_destinations_ + b,
            d_sub_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    apply_h(d_trial_, d_hdelta_, nb);
    append_images<<<dim3(n_blocks(ng), nb), kBlock, 0, stream_>>>(
        ng, d_destinations_, d_hdelta_, d_hsub_);
    finish_round<<<1, 1, 0, stream_>>>(state);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::apply_h_host(const std::complex<AccReal>* psi,
                                    std::complex<AccReal>* hpsi, int columns) {
    require_bound(rho_accum_, veff_r_);
    if (columns < 1 || columns > n_bands_)
        throw std::invalid_argument("apply_h_host: invalid band count");
    ensure_subspace_capacity(ng_, columns);
    const auto bytes = std::size_t(ng_) * columns * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_sub_, psi, bytes, cudaMemcpyHostToDevice, stream_));
    apply_h(d_sub_, d_hsub_, columns);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(hpsi, d_hsub_, bytes, cudaMemcpyDeviceToHost, stream_));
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
            d_ritz_ + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_, nr_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          const AccReal* occ, int n_use) {
    accumulate_fractional_density_(weight, omega, occ, n_use, false, d_ritz_);
}
void DeviceBandSolver::accumulate_final_density(
    AccReal weight, AccReal omega, std::span<const AccReal> occupations,
    const cufftDoubleComplex* coefficients) {
    if (occupations.size() > static_cast<std::size_t>(n_bands_))
        throw std::invalid_argument("final-density occupation shape");
    accumulate_fractional_density_(weight, omega, occupations.data(),
                                   static_cast<int>(occupations.size()), true,
                                   coefficients ? coefficients : d_ritz_);
}
void DeviceBandSolver::accumulate_fractional_density_(
    AccReal weight, AccReal omega, const AccReal* occ, int n_use, bool exact,
    const cufftDoubleComplex* coefficients) {
    require_bound(rho_accum_, veff_r_);
    if (!coefficients || !d_idx_ || ng_ <= 0)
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
            coefficients + static_cast<size_t>(b) * ng_, d_idx_, ng_, d_grid_,
            nr_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density, fractional occ)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::ensure_ritz_cache(int spins) {
    if (spins != 1 && spins != 2)
        throw std::invalid_argument(
            "DeviceBandSolver::ensure_ritz_cache: one or two spin channels");
    if (d_ritz_cache_ && ritz_spins_ >= spins)
        return;
    if (n_kpts_ <= 0 || n_bands_ <= 0 || k_ng_.empty())
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: build_kpoints() must run "
            "first");
    const std::size_t total = (k_goff_.back() + k_ng_.back()) * n_bands_;
    if (total == 0)
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: empty Ritz pack");
    // Setup-time growth only: a cache is sized once before the SCF loop.
    device_free(d_ritz_cache_);
    d_ritz_cache_ = device_alloc<cufftDoubleComplex>(total * spins);
    ritz_stride_ = total;
    ritz_spins_ = spins;
}

void DeviceBandSolver::stash_ritz(int spin) {
    if (bound_k_ < 0 || !d_ritz_ || ng_ <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::stash_ritz: bind_kpoint() and solve() must "
            "run first");
    if (!d_ritz_cache_)
        ensure_ritz_cache(spin + 1);
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        const_cast<cufftDoubleComplex*>(cached_ritz(bound_k_, spin)), d_ritz_,
        n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::load_ritz(int ik, int spin) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::invalid_argument(
            "DeviceBandSolver::load_ritz: ik out of range");
    const auto* cached = cached_ritz(ik, spin);
    bind_kpoint(ik);
    // build_kpoints() allocates d_ritz_ via ensure_subspace_capacity; tests that
    // only stash/load still need a live buffer.
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_ritz_, cached,
                                   n * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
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
__global__ void certify_bands(DavidsonState* panel, const double* norms,
                              int bands, double tolerance) {
    const int band = blockIdx.x * blockDim.x + threadIdx.x;
    if (band >= bands)
        return;
    const double residual = norms[band], norm = norms[bands + band];
    const double error = fabs(norm * norm - 1.);
    atomic_max_nonneg(&panel->max_residual, fmax(0., residual));
    atomic_max_nonneg(&panel->max_norm_error, fmax(0., error));
    if (!isfinite(residual) || !isfinite(norm) || residual > tolerance
        || error > 1e-8)
        atomicExch(&panel->invalid_band, 1);
}

__global__ void publish_certificate(const DavidsonState* panel,
                                    FinalBandStatus* out) {
    *out = {!panel->failure && !panel->invalid_band, panel->max_residual,
            panel->max_norm_error};
}
} // namespace

void DeviceBandSolver::enqueue_final_bands(
    FinalBandDestination out, double* spectrum, FinalBandStatus* status,
    double tolerance, const cufftDoubleComplex* trial, bool restricted_fixed) {
    if (bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms || !spectrum || !status || !(tolerance > 0)
        || !std::isfinite(tolerance))
        throw std::invalid_argument("invalid device final-band destination");
    // Certify at `tolerance`; stop the solve with the shared CPU/CUDA margin
    // so the independent Hψ − εψ recheck is not decided by roundoff.
    enqueue_solve(
        cpu::pw::internal::kFinalSolveSweeps,
        cpu::pw::internal::final_band_solve_target(tolerance, restricted_fixed),
        trial);
    enqueue_norms(out);
    auto* panel = reinterpret_cast<DavidsonState*>(d_state_);
    certify_bands<<<n_blocks(n_bands_), kBlock, 0, stream_>>>(
        panel, out.device_norms, n_bands_, tolerance);
    publish_certificate<<<1, 1, 0, stream_>>>(panel, status);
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
                                    FinalBandDestination out, double tolerance,
                                    int max_iter) {
    if (max_iter < 1 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_))
        throw std::invalid_argument(
            "final-band fresh solve binding/dimensions/budget");
    // Certify at `tolerance`; stop the solve with the shared CPU/CUDA margin
    // so the independent Hψ − εψ recheck is not decided by roundoff.
    solve(eigenvalues, max_iter,
          cpu::pw::internal::final_band_solve_target(tolerance), false, 0);
    return copy_final_bands(out, {eigenvalues.data(), eigenvalues.size()},
                            tolerance);
}
FinalBandStatus
DeviceBandSolver::copy_final_bands(FinalBandDestination out,
                                   std::span<const AccReal> eigenvalues,
                                   double tolerance) {
    if (!d_ritz_ || bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_
        || eigenvalues.size() != static_cast<std::size_t>(n_bands_)
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_)
        || !out.coefficients || !out.residual_work || !out.device_norms)
        throw std::invalid_argument(
            "final-band destination or bound state mismatch");
    enqueue_norms(out);
    return retrieve_norms(out, tolerance);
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

FinalBandStatus DeviceBandSolver::retrieve_norms(FinalBandDestination out,
                                                 double tolerance) {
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
                          && std::isfinite(n) && r <= tolerance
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
