/// @file cuda/semiempirical/nddo_workspace.cu
/// @brief Native NDDO physical steps over persistent FP64 device storage.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "nddo_orbitals.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/counting_iterator.h>
#include <atomiverse/cuda/device/compat/thrust/iterator/transform_iterator.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_dipole.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_forces.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_hcore.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_two_electron.cuh"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "nddo_ion_refinement.cuh"

namespace ATV::cuda::semiempirical::internal
{
namespace
{
int matrix_size(int n)
{
    if (n <= 0 || n > std::numeric_limits<int>::max() / n)
        throw std::invalid_argument("NDDO invalid dense matrix extent");
    return n * n;
}
struct DensityDifference
{
    const double *current, *next;
    __host__ __device__ double operator()(int i) const
    {
        const double delta = fabs(next[i] - current[i]);
        return isfinite(delta) ? delta : HUGE_VAL;
    }
};
using DifferenceIterator = thrust::transform_iterator<DensityDifference, thrust::counting_iterator<int>>;

__global__ void inspect_identity(int count, const int* types, const NDDOAtom* atoms, const double* box,
                                 NddoMetrics* metrics)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && types[i] != atoms[i].atomic_number)
        atomicExch(&metrics->identity_changed, 1);
    // A nonzero cell is periodic in the current Frame contract. Molecules only.
    if (i < 9 && (!isfinite(box[i]) || box[i] != 0))
        atomicExch(&metrics->pair_error, 3);
}
__global__ void initial_density(int count, int n, const NDDOAtom* atoms, double* p, int charge, int alpha, int beta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const auto& a = atoms[i];
    // CPU initial_diagonal_density_guess, including the uniform charge shift.
    const double value = a.core_charge / a.n_orbitals - charge / (n + 1.e-10);
    for (int k = 0; k < a.n_orbitals; ++k)
    {
        const int mu = a.first_ao + k;
        const int j = mu * n + mu;
        p[j] = value;
        if (alpha != beta)
        {
            p[n * n + j] = value * (static_cast<double>(alpha) / (alpha + beta));
            p[2 * n * n + j] = value - p[n * n + j];
        }
    }
}

// A kernel boundary makes a bad element visible to both spin planes
// before the next unconditional library call.
__global__ void inspect_planes(int length, const double* src, NddoMetrics* m, bool orbitals)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length || m->converged)
        return;
    // The Fock inspection precedes all spectral bounds and retry votes.
    if (!orbitals && i < 2)
    {
        m->spectral_bound[i] = 0;
        m->spin_info[i] = 0;
    }
    const bool error = (orbitals ? static_cast<int>(m->spin_info[0] != 0 || m->spin_info[1] != 0) : m->pair_error) != 0;
    if (error || !isfinite(src[i]))
        atomicExch(&m->failed, 1);
}
__global__ void safe_planes(int n, const double* src, double* dst, const NddoMetrics* m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * n * n)
        dst[i] = (m->failed || m->converged) ? static_cast<double>(i % n == (i / n) % n) : src[i];
}

constexpr int purification_steps = 40;
constexpr int trace_slots = 2 * (purification_steps + 1);

// Bound both spectra by the maximum absolute column sum. The spectrum
// buffer holds one trace pair per polynomial step.
__global__ void spectral_radius_bound(int n, const double* f, double* bounds, double* traces)
{
    // Clear one pair per polynomial and the seed before any diagonal writes.
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < trace_slots; i += gridDim.x * blockDim.x)
        traces[i] = 0.;
    const int lane = threadIdx.x;
    using Reduce = cub::WarpReduce<double, warp::kSubgroupSize>;
    __shared__ Reduce::TempStorage temp;
    const double sum = Reduce(temp).Sum(lane < n ? fabs(f[blockIdx.x * n + lane]) : 0.);
    if (!lane)
        atomic_max_nonneg(bounds + blockIdx.x / n, sum);
}

__global__ void seed_projectors(int n, const double* f, const double* bounds, double* x, double* traces)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * n * n)
    {
        const double bound = bounds[i / (n * n)];
        x[i] = 0.5 * (static_cast<double>(i % n == (i / n) % n) - (bound > 0 ? f[i] / bound : 0.));
        if (i % n == (i / n) % n)
            atomicAdd(traces + i / (n * n), x[i]);
    }
}

// Niklasson SP2. Each warp forms one entry of the symmetric square.
// Alternate signs near the target trace to avoid amplifying roundoff.
template <bool check>
__global__ void purify(int n, int alpha, int beta, const double* x, double* out, int step, int* retry, double* traces)
{
    const int lane = threadIdx.x;
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col > row)
        return;
    const int spin = blockIdx.z;
    const int offset = spin * n * n;
    const double* plane = x + offset;
    const int i = offset + row * n + col;
    using Reduce = cub::WarpReduce<double, warp::kSubgroupSize>;
    __shared__ Reduce::TempStorage dot[4];
    const double square = Reduce(dot[threadIdx.y]).Sum(lane < n ? plane[col * n + lane] * plane[row * n + lane] : 0.);
    const double count = traces[spin];
    if (!lane)
    {
        const int k = spin ? beta : alpha;
        const double error = count - k;
        if constexpr (check)
        {
            if (!(fabs(square - x[i]) <= 2e-15 && fabs(error) <= 1e-13))
                atomicExch(retry, 1);
        }
        else
        {
            const bool lower = fabs(error) < 1e-12 ? (step & 1) : error > 0;
            const double value = k == 0   ? 0.
                                 : k == n ? static_cast<double>(row == col)
                                 : lower  ? square
                                          : 2 * x[i] - square;
            out[i] = value;
            if (row != col)
            {
                out[offset + col * n + row] = value;
            }
            else
            {
                atomicAdd(traces + 2 + spin, value);
            }
        }
    }
}

__device__ double ion_seed(int n, int occupied, const IonMatrix& x, double element, bool active)
{
    constexpr int width = ion_width;
    const int lane = threadIdx.x % width;
    const int group = threadIdx.x / width;
    __shared__ double lo;
    __shared__ double hi;
    using Reduce = cub::WarpReduce<double, width>;
    __shared__ Reduce::TempStorage tmp;
    // Map the Gershgorin enclosure of F to [1,0]. Include only real AOs.
    if (!group)
    {
        double radius = 0.;
        for (int k = 0; k < n; ++k)
        {
            if (k != lane)
                radius += fabs(x[lane][k]);
        }
        const double lower = Reduce(tmp).Reduce(lane < n ? element - radius : HUGE_VAL, ::cuda::minimum<>{});
        if (!lane)
            lo = lower;
        warp::sync();
        const double upper = Reduce(tmp).Reduce(lane < n ? element + radius : -HUGE_VAL, ::cuda::maximum<>{});
        if (!lane)
            hi = upper;
    }
    __syncthreads();
    const double identity = !group && active ? 1. : 0.;
    return occupied == n ? identity : (hi > lo ? (hi * identity - element) / (hi - lo) : .5 * identity);
}

__device__ double ion_scale(double delta, int step, int n, int occupied)
{
    const bool lower = fabs(delta) < 1.e-12 ? (step & 1) != 0 : delta > 0.;
    // Scale and fold (Rubensson, JCTC 7, 1233, 2011). Excess trace
    // divided by the number of virtuals bounds their largest eigenvalue
    // from below. Likewise for I-X. The sign selects the polynomial.
    const double tail = fmax(0., lower ? delta / max(1, n - occupied) : -delta / occupied);
    const double scale = 2. / (2. - tail);
    return lower ? scale : -scale;
}

// One block holds a complete restricted projector. The first warp
// owns the diagonal. Each remaining lane owns a symmetric pair, so
// each SP2 square needs only the lower triangle and no global scratch.
constexpr int sp2_threads = ion_width * (1 + ion_width / 2);

__global__ void restricted_sp2(int n, int occupied, const double* f, double* saved, double* next, const double* c,
                               NddoMetrics* metrics, cudaGraphConditionalHandle retry)
{
    constexpr int width = ion_width;
    const int lane = threadIdx.x % width;
    const int group = threadIdx.x / width;
    // Fold the strict triangle into pairs of rows of lengths r and 31-r.
    const int r = group - 1;
    const int row = !group ? lane : (lane < r ? r : width - 1 - r);
    const int col = !group ? lane : (lane < r ? lane : width - 2 - lane);
    const bool active = col >= 0 && row < n;
    const int i = row + col * n;
    const int j = col + row * n;
    const double element = active ? f[i] : 0.;
    // The force response needs the same Fock matrix that gave the final
    // projector. Its scratch is otherwise idle throughout the SCF.
    if (active)
    {
        saved[i] = element;
        saved[j] = element;
    }

    __shared__ IonMatrix x;
    __shared__ double trace;
    __shared__ double coefficient;
    __shared__ double offset;
    using Reduce = cub::WarpReduce<double, width>;
    __shared__ Reduce::TempStorage tmp;
    if (col >= 0)
        x[row][col] = x[col][row] = element;
    __syncthreads();
    // Obtain a reference basis once near convergence. Subsequent
    // iterations rotate its occupied space only while the gap is safe.
    if (occupied < n && metrics->iterations > 0 && metrics->density_delta <= 1.e-6)
    {
        const bool refined = metrics->ion_basis && refine_occupied(n, occupied, c, x, next);
        __syncthreads();
        if (!threadIdx.x)
        {
            metrics->ion_basis = true;
            cudaGraphSetConditional(retry, static_cast<unsigned int>(!refined));
        }
        return;
    }
    const double identity = !group && active ? 1. : 0.;
    double value = ion_seed(n, occupied, x, element, active);
    bool accepted = false;
    for (int step = 0; step <= purification_steps; ++step)
    {
        if (col >= 0)
            x[row][col] = x[col][row] = value;
        if (!group)
        {
            const double count = Reduce(tmp).Sum(value);
            if (!lane)
            {
                trace = count;
                const double scale = ion_scale(count - occupied, step, n, occupied);
                coefficient = scale * fabs(scale);
                offset = (1. - fabs(scale)) * (1. - fabs(scale));
            }
        }
        __syncthreads();
        double square = 0.;
        if (active)
        {
            // Four independent FP64 sums, still subject to the same
            // 2e-15 idempotency and 1e-13 trace checks.
            double sums[4]{};
#pragma unroll
            for (int k = 0; k < width; ++k)
                sums[k % 4] += x[row][k] * x[col][k];
            square = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        }
        // The vote also fences all reads of x before the next square.
        const double change = coefficient * (square - value) + offset * (coefficient > 0 ? identity - value : -value);
        const double error = trace - occupied;
        const bool valid = fabs(error) <= 1.e-13 && fabs(square - value) <= 2.e-15;
        if (!__syncthreads_or(static_cast<int>(active && !valid)))
        {
            accepted = true;
            break;
        }
        value += change;
    }
    if (accepted && active)
        next[i] = next[j] = 2 * value;
    if (!threadIdx.x)
        cudaGraphSetConditional(retry, static_cast<unsigned int>(!accepted));
}

cudaGraphNode_t capture_retry(cudaStream_t stream, cudaGraph_t body, cudaGraphConditionalHandle handle)
{
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraphNode_t retry = nullptr;
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    if (count != 1)
        throw std::logic_error("Unexpected NDDO projector capture dependencies");
    auto* const tail = tails[0];
    cudaGraph_t captured = nullptr;
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    ATV_CUDA_CHECK(cudaGraphAddNode(&retry, body, &tail, nullptr, 1, &params));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal));
    return retry;
}

void restricted_projector(cublasHandle_t blas, int n, int occupied, const double* c, double* next)
{
    const double two = 2;
    const double zero = 0;
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occupied, &two, c, n, c, n, &zero, next, n);
}

__global__ void select_retry(cudaGraphConditionalHandle handle, NddoMetrics* m)
{
    cudaGraphSetConditional(handle, static_cast<unsigned int>(m->spin_info[0] != 0 || m->failed != 0));
    m->spin_info[0] = m->spin_info[1] = 0;
}

__global__ void update_projectors(int nn, double* p, const double* next, NddoMetrics* m)
{
    if (m->failed || m->converged)
        return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double delta = 0;
    if (i < nn)
    {
        const double a = next[i];
        const double b = next[nn + i];
        const double total = a + b;
        delta = HUGE_VAL;
        if (isfinite(total) && isfinite(p[i]) && isfinite(p[nn + i]) && isfinite(p[2 * nn + i]))
        {
            delta = fmax(fabs(total - p[i]), fmax(fabs(a - p[nn + i]), fabs(b - p[2 * nn + i])));
            p[i] = total;
            p[nn + i] = a;
            p[2 * nn + i] = b;
        }
    }
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double maximum = Reduce(tmp).Reduce(delta, ::cuda::maximum<>{});
    if (threadIdx.x == 0)
        atomic_max_nonneg(&m->trial_delta, maximum);
}
// Each supported spin diagonal fits a warp. Test its trace directly
// after the full matrix update has published the maximum residual.
constexpr int spin_width = NddoWorkspace::kMaxUhfOrbitals;
__global__ void check_trace(int n, int alpha, int beta, const double* next, NddoMetrics* m)
{
    if (m->converged)
        return;
    const int spin = blockIdx.x;
    const int lane = threadIdx.x;
    using Reduce = cub::WarpReduce<double, spin_width>;
    __shared__ Reduce::TempStorage tmp;
    const double sum = Reduce(tmp).Sum(lane < n ? next[spin * n * n + lane * (n + 1)] : 0.);
    if (!lane && (!isfinite(m->trial_delta) || !(fabs(sum - (spin ? beta : alpha)) <= 1e-10)))
        atomicExch(&m->failed, 1);
}
// One six-vector Pulay subspace for both spins, as in NDDOSolver.
// The order and restart depend on device state. The HF mixer takes a host
// history size and rejects small nonzero pivots at late SCF iterations.
constexpr int depth = 6;
struct SpinHistory
{
    int count, slot, newest;
    bool restart;
    double gram[depth][depth], row[depth], weights[depth];
};
// The spectrum is dead after density construction. Store a partial per
// block there, then finish both spin sums in the metrics warp.
static_assert(2 * ((spin_width * spin_width + kDefaultBlock - 1) / kDefaultBlock) <= spin_width);
__global__ void spin_energy(int nn, const double* p, const double* h, const double* f, double* partial)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = blockIdx.y * nn;
    const NddoEnergyTerm term{p + base, h, f + base};
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double sum = Reduce(tmp).Sum(i < nn ? term(i) : 0.);
    if (!threadIdx.x)
        partial[blockIdx.y * gridDim.x + blockIdx.x] = sum;
}

__global__ void spin_metrics(NddoMetrics* m, double* storage, const double* partial, int count)
{
    const int lane = threadIdx.x;
    using Reduce = cub::WarpReduce<double, spin_width>;
    __shared__ Reduce::TempStorage tmp;
    const double energy = Reduce(tmp).Sum(lane < count ? partial[lane] : 0.);
    if (lane)
        return;
    if (m->failed || m->converged)
        return;
    if (!m->iterations)
        *reinterpret_cast<SpinHistory*>(storage) = {};
    ++m->iterations;
    m->energy = energy + m->nuclear_energy;
    m->energy_delta = fabs(m->energy - m->previous_energy);
    m->previous_energy = m->energy;
    m->density_delta = m->trial_delta;
    m->failed = static_cast<int>(m->pair_error != 0 || !isfinite(m->energy));
}

__global__ void spin_verdict(NddoMetrics* m, double dtol, double etol)
{
    if (!m->failed && !m->converged)
        m->converged = static_cast<int>(m->density_delta <= dtol && m->energy_delta <= etol);
}

// One block per independent residual entry, including its transposed
// history slot. The standalone UHF orbital limit fits the reduction.
__global__ void save_spins(int n, const double* f, const double* p, SpinHistory* state, const NddoMetrics* m)
{
    const int row = blockIdx.x;
    const int col = blockIdx.y;
    if (row < col || m->failed || m->converged)
        return;
    const int k = threadIdx.x;
    const int nn = n * n;
    const int length = static_cast<int>(gridDim.z) * nn;
    const int base = blockIdx.z * nn;
    double term = 0;
    if (k < n && row != col)
        term = f[base + k * n + row] * p[base + col * n + k] - f[base + k * n + col] * p[base + row * n + k];
    using Reduce = cub::BlockReduce<double, spin_width>;
    __shared__ Reduce::TempStorage tmp;
    const double residual = Reduce(tmp).Sum(term);
    if (k == 0)
    {
        auto* history = reinterpret_cast<double*>(state + 1) + state->slot * length;
        auto* errors = history + depth * length;
        const int i = base + col * n + row;
        const int j = base + row * n + col;
        history[i] = f[i];
        errors[i] = residual;
        if (i != j)
        {
            history[j] = f[j];
            errors[j] = 0;
        }
    }
}
__global__ void gram_row(int length, SpinHistory* state, const NddoMetrics* m)
{
    const int k = blockIdx.y;
    if (m->failed || m->converged || k > state->count)
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* errors = reinterpret_cast<double*>(state + 1) + depth * length;
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double dot = Reduce(tmp).Sum(i < length ? errors[state->slot * length + i] * errors[k * length + i] : 0.);
    if (threadIdx.x == 0)
        atomicAdd(state->row + k, dot);
}
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over the retries of a small dense system
__global__ void solve_weights(SpinHistory* storage, const NddoMetrics* m)
{
    if (m->failed || m->converged)
        return;
    auto& state = *storage;
    const int slot = state.slot;
    const int count = min(depth, state.count + 1);
    // One lane per column of the bordered system, including the RHS.
    // Keep pivot selection and the singular-subspace restart common to all lanes.
    const int j = threadIdx.x;
    if (j < count)
    {
        state.gram[j][slot] = state.gram[slot][j] = state.row[j];
        state.row[j] = 0;
    }
    __syncthreads();
    __shared__ double a[depth + 1][depth + 2];
    if (j <= count + 1)
    {
        for (int i = 0; i < count; ++i)
            a[i][j] = j < count ? state.gram[i][j] : (j == count ? -1 : 0);
        a[count][j] = j == count ? 0 : -1;
    }
    __syncthreads();
    bool restart = false;
#pragma unroll
    for (int k = 0; k <= depth; ++k)
    {
        if (k > count)
            break;
        int pivot = k;
#pragma unroll
        for (int i = k + 1; i <= depth; ++i)
        {
            if (i <= count && fabs(a[i][k]) > fabs(a[pivot][k]))
                pivot = i;
        }
        const double d = a[pivot][k];
        if (d == 0 || !isfinite(d))
        {
            restart = true;
            break;
        }
        // Leave the pivot column intact as the elimination multipliers.
        // After swapping rows the old row k supplies the pivot-row multiplier.
        if (j > k && j <= count + 1)
        {
            const double v = a[pivot][j];
            a[pivot][j] = a[k][j];
            a[k][j] = v / d;
#pragma unroll
            for (int i = 0; i <= depth; ++i)
            {
                if (i <= count && i != k)
                    a[i][j] -= a[i == pivot ? k : i][k] * a[k][j];
            }
        }
        __syncthreads();
    }
    if (j == 0)
    {
        state.newest = slot;
        for (int k = 0; k < count; ++k)
        {
            state.weights[k] = a[k][count + 1];
            restart |= !isfinite(state.weights[k]);
        }
        state.restart = restart;
        state.count = restart ? 1 : count;
        state.slot = restart ? 1 : (slot + 1) % depth;
        if (restart)
            state.gram[0][0] = state.gram[slot][slot];
    }
}
__global__ void mix_spins(int length, double* f, double* physical, SpinHistory* state, const NddoMetrics* m)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m->failed || i >= length)
        return;
    // Purification and Pulay extrapolation need no eigenvectors here.
    // Retain both unmixed Fock planes in that storage until the next step.
    // A restricted ion keeps its reference orbitals there.
    if (physical)
        physical[i] = f[i];
    if (m->converged)
        return;
    auto* history = reinterpret_cast<double*>(state + 1);
    if (state->restart)
    {
        history[i] = f[i];
        auto* errors = history + depth * length;
        errors[i] = errors[state->newest * length + i];
    }
    else
    {
        double sum = 0;
        for (int k = 0; k < state->count; ++k)
            sum += state->weights[k] * history[k * length + i];
        f[i] = sum;
    }
}
__global__ void prepare_metrics(NddoMetrics* m, int cap, double dtol, double etol, bool external,
                                const int* invalid_rows, bool basis_ready)
{
    m->cap = cap;
    m->dtol = dtol;
    m->etol = etol;
    m->external = external;
    // The two-center Fock primitive reuses pair_error.
    m->neighbor_error = *invalid_rows != 0;
    m->core_error = m->neighbor_error || (m->pair_error != 0) || !isfinite(m->nuclear_energy);
    m->enabled = 1;
    m->valid = false;
    m->decision = {};
    m->verdict = Verdict::Continue;
    m->iterations = 0;
    m->basis_ready = basis_ready;
    m->full_solves = m->refinement_steps = 0;
    m->rotations = 0;
    m->ion_basis = false;
    m->rotation_error = false;
    m->previous_rotation = 1.e-5;
    m->converged = 0;
    m->failed = static_cast<int>(m->core_error);
    m->energy = 0;
    m->previous_energy = HUGE_VAL;
    m->energy_delta = HUGE_VAL;
    m->density_delta = HUGE_VAL;
    m->eigen_info = 0;
}
__global__ void energy_metrics(NddoMetrics* m)
{
    m->energy += m->nuclear_energy;
    m->energy_delta = fabs(m->energy - m->previous_energy);
    // This update changes no judgement: the first residual is infinity, as CPU.
    m->previous_energy = m->energy;
}
__global__ void publish_result(int count, int n, const NDDOAtom* atoms, const double* density, const double* charges,
                               NddoMetrics* metrics, const double* forces, cuda::Frame frame, bool accumulate,
                               unsigned long long* iterations, bool unrestricted)
{
    if (unrestricted && (!metrics->converged || metrics->failed || metrics->pair_error))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && iterations)
        atomicAdd(iterations, static_cast<unsigned long long>(metrics->iterations));
    if (metrics->pair_error || metrics->rotation_error || (!unrestricted && metrics->verdict != Verdict::Converged))
    {
        if (accumulate && i == 0)
            raise_force_fault(frame.force_fault, ForceFault::kNddoForce, -1);
        return;
    }
    nddo_dipole(count, n, atoms, density, charges, frame.atoms.x, frame.atoms.y, frame.atoms.z, metrics->dipole_debye);
    if (i < count)
    {
        frame.atoms.charge[i] = charges[i];
        if (forces)
        {
            if (accumulate)
            {
                add_force_owned(frame.atoms.fx, i, forces[3 * i], frame.force_fault);
                add_force_owned(frame.atoms.fy, i, forces[3 * i + 1], frame.force_fault);
                add_force_owned(frame.atoms.fz, i, forces[3 * i + 2], frame.force_fault);
            }
            else
            {
                store_force(frame.atoms.fx, i, forces[3 * i], frame.force_fault);
                store_force(frame.atoms.fy, i, forces[3 * i + 1], frame.force_fault);
                store_force(frame.atoms.fz, i, forces[3 * i + 2], frame.force_fault);
            }
        }
    }
    if (i == 0)
    {
        if (accumulate)
        {
            frame.scalars->energy += metrics->energy;
        }
        else
        {
            frame.scalars->energy = metrics->energy;
        }
    }
}
} // namespace

std::size_t density_residual_workspace_bytes(int n)
{
    const int nn = matrix_size(n);
    DifferenceIterator input(thrust::counting_iterator<int>(0), {nullptr, nullptr});
    std::size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bytes, input, static_cast<double*>(nullptr), nn));
    return bytes;
}
void density_residual(int n, const double* current, const double* next, double* result, void* scratch,
                      std::size_t bytes, cudaStream_t stream)
{
    const int nn = matrix_size(n);
    if (!current || !next || !result || !scratch)
        throw std::invalid_argument("NDDO density residual requires device storage");
    DifferenceIterator input(thrust::counting_iterator<int>(0), {current, next});
    ATV_CUDA_CHECK(cub::DeviceReduce::Max(scratch, bytes, input, result, nn, stream));
}

NddoWorkspace::NddoWorkspace(ATV::semiempirical::SemiEmpiricalMethod identity, int q)
    : stages{{{*this, ATV::nddo::Phase::diagonalize},
              {*this, ATV::nddo::Phase::density},
              {*this, ATV::nddo::Phase::fock},
              {*this, ATV::nddo::Phase::check}}},
      criterion(*this), method(identity), charge(q)
{
    switch (method)
    {
    case ATV::semiempirical::SemiEmpiricalMethod::AM1:
    case ATV::semiempirical::SemiEmpiricalMethod::RM1:
    case ATV::semiempirical::SemiEmpiricalMethod::MNDO:
    case ATV::semiempirical::SemiEmpiricalMethod::PM3:
        break;
    default:
        throw std::invalid_argument("CUDA NDDO method identity is invalid");
    }
    result.method = method;
    result.reference = std::string("Native CUDA ") + ATV::semiempirical::nddo_method_name(method) +
                       " NDDO, shared published parameters";
}
NddoWorkspace::~NddoWorkspace() { release(); }
void NddoWorkspace::release(bool keep_observers) noexcept
{
    invalidate_graph();
    if (!keep_observers && checks)
    {
        cudaFreeHost(checks);
        checks = device_checks = nullptr;
        check_capacity = 0;
    }
    if (pivot_params)
        cusolverDnDestroySyevjInfo(pivot_params);
    pivot_params = nullptr;
    batched->destroy();
    host_output = nullptr;
    if (solver)
        cusolverDnDestroy(solver);
    if (blas)
        cublasDestroy(blas);
    cudaFree(eigen_work);
    cudaFree(spin_history);
    spin_history = nullptr;
    rows.release();
    cudaFree(matrices);
    cudaFree(atoms);
    cudaFree(metrics);
    cudaFree(scratch);
    if (host_metrics)
        cudaFreeHost(host_metrics);
    solver = nullptr;
    blas = nullptr;
    eigen_work = nullptr;
    eigen_bytes = 0;
    matrices = pair_tiles = accepted_c = pending_c = nullptr;
    atoms = nullptr;
    eigenvalues = nullptr;
    charges = nullptr;
    forces = nullptr;
    metrics = nullptr;
    scratch = nullptr;
    host_metrics = nullptr;
    h = f = c = p = next = accepted_p = pending_p = force_p = nullptr;
    n = n_atoms = occupied = 0;
    ion = false;
    accepted = false;
    pending = false;
    results_on_host = forces_valid = false;
    clear_result();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): checks, allocation and layout in the order they run
void NddoWorkspace::ensure(const cuda::Frame& frame, cudaStream_t stream, bool trial_evaluation, bool standalone)
{
    if (cuda::kPrecisionMode != cuda::PrecisionMode::Double)
        throw std::invalid_argument("CUDA NDDO requires FP64 Frame storage");
    const int count = frame.n_atoms();
    if (count > 0 && !frame.atoms.atomic_number)
    {
        throw std::invalid_argument(std::string("CUDA NDDO: device frame has no species column; ") +
                                    atom_field_how_to("atomic_number"));
    }
    if (count <= 0 || !frame.box || !frame.scalars || !frame.atoms.charge || !frame.atoms.x || !frame.atoms.y ||
        !frame.atoms.z)
        throw std::invalid_argument("CUDA NDDO requires a nonempty molecular Frame");
    bool changed = count != n_atoms || (matrices == nullptr);
    if (!changed)
    {
        ATV_CUDA_CHECK(cudaMemsetAsync(&metrics->identity_changed, 0, sizeof(int), stream));
        ATV_CUDA_CHECK(cudaMemsetAsync(&metrics->pair_error, 0, sizeof(int), stream));
        inspect_identity<<<grid_size(std::max(count, 9)), kDefaultBlock, 0, stream>>>(count, frame.atoms.atomic_number,
                                                                                      atoms, frame.box, metrics);
        ATV_CUDA_CHECK(cudaGetLastError());
        ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host_metrics->pair_error)
            throw std::invalid_argument("CUDA NDDO supports isolated molecules without a cell");
        changed = host_metrics->identity_changed != 0;
    }
    if (changed)
    {
        if (trial_evaluation && matrices)
        {
            throw std::invalid_argument("CUDA NDDO trial evaluations cannot "
                                        "change molecular identity");
        }
        // Atom identities are build metadata, never electronic scientific arrays.
        std::vector<int> types(count);
        double box[9];
        ATV_CUDA_CHECK(cudaMemcpyAsync(types.data(), frame.atoms.atomic_number, count * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(box, frame.box, sizeof(box), cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (double b : box)
        {
            if (!std::isfinite(b) || b != 0)
                throw std::invalid_argument("CUDA NDDO supports isolated molecules without a cell");
        }
        int nao = 0;
        long long electrons = -static_cast<long long>(charge);
        double eisol = 0;
        double heat = 0;
        std::vector<NDDOAtom> descriptors;
        descriptors.reserve(count);
        for (const int z : types)
        {
            if (z != 1 && z != 6 && z != 7 && z != 8)
                throw std::invalid_argument("CUDA NDDO currently supports CHNO only");
            const auto* a = ATV::semiempirical::nddo_parameter(method, z);
            if (!a)
                throw std::invalid_argument("CUDA NDDO parameter is missing");
            NDDOAtom d{nao,    a->n_orbitals, a->core_charge, a->uss, a->upp, a->gss, a->gsp, a->gpp,
                       a->gp2, a->hsp,        a->dd,          a->qq,  a->am,  a->ad,  a->aq};
            d.atomic_number = z;
            d.zs = a->zs;
            d.zp = a->zp;
            d.betas = a->betas;
            d.betap = a->betap;
            d.alp = a->alp;
            for (int g = 0; g < 4; ++g)
            {
                d.guess1[g] = a->guess1[g];
                d.guess2[g] = a->guess2[g];
                d.guess3[g] = a->guess3[g];
            }
            descriptors.push_back(d);
            if (nao > 46340 - a->n_orbitals)
                throw std::invalid_argument("CUDA NDDO matrix is too large");
            nao += a->n_orbitals;
            electrons += static_cast<int>(a->core_charge);
            eisol += a->eisol;
            heat += ATV::semiempirical::nddo_atomic_heat_kcal_mol(method, z);
        }
        const int alpha = ATV::semiempirical::internal::nddo_alpha_count<std::invalid_argument>(
            electrons, unpaired, nao, "CUDA NDDO multiplicity requires more electrons",
            "CUDA NDDO multiplicity is inconsistent with electron parity",
            "CUDA NDDO multiplicity exceeds the molecule's AO capacity");
        const bool charged = standalone && charge != 0;
        if (charged && nao > kMaxUhfOrbitals)
            throw std::invalid_argument("CUDA AM1 ions support at most 32 orbitals");
        if (unpaired && nao > kMaxUhfOrbitals)
            throw std::invalid_argument("CUDA AM1 UHF supports at most 32 orbitals");
        release(true);
        try
        {
            n = nao;
            n_atoms = count;
            ion = charged && !unpaired;
            rows.reserve(count);
            occupied = alpha;
            beta_occupied = static_cast<int>(electrons - occupied);
            sum_eisol = eisol;
            sum_atomic_heat = heat;
            const std::size_t nn = matrix_size(n);
            const auto plane = nn * (unpaired ? 2 : 1);
            const auto history = nn * (unpaired ? 3 : 1);
            const std::size_t tiles = unpaired || ion || uses_refinement() ? 100ULL * rows.size() : 0;
            const std::size_t basis = uses_refinement() ? 2 * nn : 0;
            // The solver and purification never overlap. Reuse the solver
            // spectrum buffer for the seed and all subsequent spin traces.
            const std::size_t spectrum = unpaired ? std::max(2 * n, trace_slots) : n;
            const std::size_t outputs = 4 * static_cast<std::size_t>(n_atoms);
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(
                &matrices, (nn + 3 * plane + 3 * history + (unpaired ? 0 : nn) + tiles + spectrum + outputs + basis) *
                               sizeof(double)));
            h = matrices;
            f = h + nn;
            c = f + plane;
            next = c + plane;
            p = next + plane;
            accepted_p = p + history;
            pending_p = accepted_p + history;
            pair_tiles = tiles ? pending_p + history : nullptr;
            force_p = unpaired ? nullptr : pending_p + history + tiles;
            eigenvalues = pending_p + history + tiles + (unpaired ? 0 : nn);
            charges = eigenvalues + spectrum;
            forces = charges + n_atoms;
            if (basis)
            {
                accepted_c = charges + outputs;
                pending_c = accepted_c + nn;
            }
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&atoms, n_atoms * sizeof(NDDOAtom)));
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&metrics, sizeof(NddoMetrics)));
            ATV_CUDA_CHECK(
                cudaMallocHost(&host_metrics, sizeof(NddoMetrics) + (unpaired ? outputs * sizeof(double) : 0)));
            if (unpaired)
                host_output = reinterpret_cast<double*>(host_metrics + 1);
            ATV_CUDA_CHECK(cudaMemsetAsync(metrics, 0, sizeof(NddoMetrics), stream));
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(atoms, descriptors.data(), n_atoms * sizeof(NDDOAtom), cudaMemcpyHostToDevice, stream));
            check_blas(cublasCreate(&blas));
            check_blas(cublasSetStream(blas, stream));
            check_solver(cusolverDnCreate(&solver));
            check_solver(cusolverDnSetStream(solver, stream));
            if (unpaired)
            {
                batched->reserve(solver, false, n, 2);
            }
            else
            {
                setup_solver();
            }
            scratch_bytes = std::max(electronic_energy_workspace_bytes(n), density_residual_workspace_bytes(n));
            scratch_bytes = std::max(scratch_bytes, sizeof(double) * spectrum_work_size);
            ATV_CUDA_CHECK(ATV::cuda::device_malloc(&scratch, scratch_bytes));
            if (unpaired || ion)
            {
                ATV_CUDA_CHECK(
                    ATV::cuda::device_malloc(&spin_history, sizeof(SpinHistory) + 2 * depth * plane * sizeof(double)));
            }
            if (unpaired)
            {
                // Warm both library paths before entering the schedule.
                ATV_CUDA_CHECK(cudaMemsetAsync(f, 0, 2 * nn * sizeof(double), stream));
                ATV_CUDA_CHECK(cudaMemsetAsync(p, 0, 3 * nn * sizeof(double), stream));
                diagonalize(stream);
                density(stream);
            }
            result.mulliken_charges.reserve(n_atoms);
            result.forces_ev_a.reserve(3 * static_cast<std::size_t>(n_atoms));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        catch (...)
        {
            release(true);
            throw;
        }
    }
    check_blas(cublasSetStream(blas, stream));
    check_solver(cusolverDnSetStream(solver, stream));
}

void NddoWorkspace::prepare(const cuda::Frame& frame, const cuda::Context& ctx, int cap)
{
    if (!matrices)
        throw std::logic_error("NDDO workspace was not built");
    clear_result();
    result.iterations = 0;
    results_on_host = forces_valid = false;
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    rows.pack(ctx.md.pair_list, stream);
    hcore(rows, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
          reinterpret_cast<const double*>(frame.atoms.y), reinterpret_cast<const double*>(frame.atoms.z), h,
          &metrics->nuclear_energy, &metrics->pair_error, stream);
    const std::size_t bytes = static_cast<std::size_t>(n) * n * (unpaired ? 3 : 1) * sizeof(double);
    if (pending || accepted)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, pending ? pending_p : accepted_p, bytes, cudaMemcpyDeviceToDevice, stream));
        if (accepted_c)
        {
            ATV_CUDA_CHECK(
                cudaMemcpyAsync(c, pending ? pending_c : accepted_c, bytes, cudaMemcpyDeviceToDevice, stream));
        }
    }
    else
    {
        ATV_CUDA_CHECK(cudaMemsetAsync(p, 0, bytes, stream));
        initial_density<<<grid_size(n_atoms), kDefaultBlock, 0, stream>>>(n_atoms, n, atoms, p, charge, occupied,
                                                                          beta_occupied);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    bool external = false;
    external = !policies.empty();
    prepare_metrics<<<1, 1, 0, stream>>>(metrics, cap, criterion.density_tol(), criterion.energy_tol(), external,
                                         rows.view().invalid, pending || accepted);
    ATV_CUDA_CHECK(cudaGetLastError());
    // UHF resets the subspace in spin_metrics. A restricted ion needs
    // a fresh subspace even when starting from an accepted density.
    if (spin_history && !unpaired)
        ATV_CUDA_CHECK(cudaMemsetAsync(spin_history, 0, sizeof(SpinHistory), stream));
    // Positions stay fixed across SCF iterations, including warm starts
    // at a new geometry. Rebuild the pair table once for this geometry.
    if (pair_tiles)
    {
        two_center_integrals(rows, atoms, reinterpret_cast<const double*>(frame.atoms.x),
                             reinterpret_cast<const double*>(frame.atoms.y),
                             reinterpret_cast<const double*>(frame.atoms.z), pair_tiles, &metrics->pair_error, stream);
    }
    fock(frame, stream);
}
void NddoWorkspace::diagonalize(cudaStream_t stream)
{
    if (unpaired)
    {
        inspect_planes<<<grid_size(2 * n * n), kDefaultBlock, 0, stream>>>(2 * n * n, f, metrics, false);
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cudaGraph_t spin_body = nullptr;
        cudaGraphNode_t fallback = nullptr;
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &spin_body, nullptr, nullptr, nullptr));
        projectors_ready = status == cudaStreamCaptureStatusActive;
        if (projectors_ready)
        {
            const int nn = n * n;
            spectral_radius_bound<<<2 * n, 32, 0, stream>>>(n, f, metrics->spectral_bound, eigenvalues);
            seed_projectors<<<grid_size(2 * nn), kDefaultBlock, 0, stream>>>(n, f, metrics->spectral_bound, next,
                                                                             eigenvalues);
            const dim3 threads(32, 4);
            const dim3 grid((n + 3) / 4, n, 2);
            // Even group lengths leave both projectors in next. Reuse the
            // same check for the last polynomial group and the solver.
            auto advance = [&](int first, int end) {
                for (int step = first; step < end; ++step)
                {
                    purify<false><<<grid, threads, 0, stream>>>(n, occupied, beta_occupied, step % 2 ? c : next,
                                                                step % 2 ? next : c, step, nullptr,
                                                                eigenvalues + 2 * step);
                }
                purify<true><<<grid, threads, 0, stream>>>(n, occupied, beta_occupied, next, nullptr, 0,
                                                           metrics->spin_info, eigenvalues + 2 * end);
            };
            auto begin_retry = [&] {
                cudaGraphConditionalHandle handle = 0;
                ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, spin_body, 0, cudaGraphCondAssignDefault));
                select_retry<<<1, 1, 0, stream>>>(handle, metrics);
                ATV_CUDA_CHECK(cudaGetLastError());
                return capture_retry(stream, spin_body, handle);
            };
            constexpr int first_check = 28;
            advance(0, first_check);
            auto* const remaining = begin_retry();
            advance(first_check, purification_steps);
            cudaGraph_t captured = nullptr;
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, spin_body, &remaining, nullptr, 1,
                                                         cudaStreamCaptureModeThreadLocal));
            fallback = begin_retry();
        }
        safe_planes<<<grid_size(2 * n * n), kDefaultBlock, 0, stream>>>(n, f, c, metrics);
        ATV_CUDA_CHECK(cudaGetLastError());
        batched->launch(solver, n, c, eigenvalues, metrics->spin_info, stream);
        if (projectors_ready)
        {
            form_spin_projectors(stream);
            cudaGraph_t captured = nullptr;
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, spin_body, &fallback, nullptr, 1,
                                                         cudaStreamCaptureModeThreadLocal));
        }
        return;
    }
    // Restricted standalone ions share the small-matrix Pulay workspace.
    // Outside capture, the direct diagonalization API still returns orbitals.
    if (spin_history)
    {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        cudaGraph_t body = nullptr;
        ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &body));
        if (status == cudaStreamCaptureStatusActive)
        {
            cudaGraphConditionalHandle handle = 0;
            ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, body, 0, cudaGraphCondAssignDefault));
            restricted_sp2<<<1, sp2_threads, 0, stream>>>(n, occupied, f, force_p, next, c, metrics, handle);
            ATV_CUDA_CHECK(cudaGetLastError());
            auto* const retry = capture_retry(stream, body, handle);
            diagonalize_restricted(stream);
            restricted_projector(blas, n, occupied, c, next);
            cudaGraph_t captured = nullptr;
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            ATV_CUDA_CHECK(
                cudaStreamBeginCaptureToGraph(stream, body, &retry, nullptr, 1, cudaStreamCaptureModeThreadLocal));
            projectors_ready = true;
            return;
        }
    }
    diagonalize_restricted(stream);
}
void NddoWorkspace::form_spin_projectors(cudaStream_t stream)
{
    const double zero = 0;
    inspect_planes<<<grid_size(2 * n * n), kDefaultBlock, 0, stream>>>(2 * n * n, c, metrics, true);
    safe_planes<<<grid_size(2 * n * n), kDefaultBlock, 0, stream>>>(n, c, c, metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
    const double one = 1;
    for (int spin = 0; spin < 2; ++spin)
    {
        const int k = spin ? beta_occupied : occupied;
        const int offset = spin * n * n;
        if (k)
        {
            check_blas(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, k, &one, c + offset, n, c + offset, n, &zero,
                                   next + offset, n));
        }
        else
        {
            ATV_CUDA_CHECK(cudaMemsetAsync(next + offset, 0, n * n * sizeof(double), stream));
        }
    }
}

void NddoWorkspace::density(cudaStream_t stream)
{
    if (unpaired)
    {
        if (!projectors_ready)
            form_spin_projectors(stream);
        projectors_ready = false;
        ATV_CUDA_CHECK(cudaMemsetAsync(&metrics->trial_delta, 0, sizeof(double), stream));
        update_projectors<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n * n, p, next, metrics);
        check_trace<<<2, spin_width, 0, stream>>>(n, occupied, beta_occupied, next, metrics);
        ATV_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!projectors_ready)
        restricted_projector(blas, n, occupied, c, next);
    projectors_ready = false;
    density_residual(n, p, next, &metrics->density_delta, scratch, scratch_bytes, stream);
    // Graph nodes bind both addresses once, including the next residual.
    ATV_CUDA_CHECK(cudaMemcpyAsync(p, next, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
}
namespace
{
// The nuclear attraction is exactly the ss column of the two-center
// Coulomb operator times -Z. Sum J[P-Z] before adding the local terms.
template <bool Initialize>
__global__ void response_blocks(int n, const NDDOAtom* atoms, double* charge, double* fock)
{
    const auto& a = atoms[blockIdx.x];
    const int k = threadIdx.x;
    if (k >= a.n_orbitals * a.n_orbitals)
        return;
    const int i = k % a.n_orbitals;
    const int j = k / a.n_orbitals;
    const int index = (a.first_ao + j) * n + a.first_ao + i;
    if constexpr (Initialize)
    {
        fock[index] = 0.;
        if (k == 0)
            charge[index] -= a.core_charge;
    }
    else if (i == j)
    {
        fock[index] += i == 0 ? a.uss : a.upp;
    }
}

} // namespace
void NddoWorkspace::fock(const cuda::Frame& frame, cudaStream_t stream, const double* projector)
{
    const double* spin = unpaired ? p + n * n : p;
    const double scale = unpaired ? 1.0 : 0.5;
    // The projector argument is chosen at capture, independently of device data.
    if (projector)
    {
        const auto bytes = sizeof(double) * n * n;
        ATV_CUDA_CHECK(cudaMemcpyAsync(f, h, bytes, cudaMemcpyDeviceToDevice, stream));
        ATV_CUDA_CHECK(cudaMemcpyAsync(next, projector, bytes, cudaMemcpyDeviceToDevice, stream));
        response_blocks<true><<<n_atoms, 32, 0, stream>>>(n, atoms, next, f);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    else
    {
        one_center_fock(n_atoms, n, atoms, h, p, spin, f, stream, scale, unpaired != 0);
    }
    two_center_fock(rows, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
                    reinterpret_cast<const double*>(frame.atoms.y), reinterpret_cast<const double*>(frame.atoms.z),
                    projector ? next : p, projector ? projector : spin, f, &metrics->pair_error, stream, scale,
                    unpaired != 0, pair_tiles);
    if (projector)
    {
        response_blocks<false><<<n_atoms, 32, 0, stream>>>(n, atoms, next, f);
        ATV_CUDA_CHECK(cudaGetLastError());
        one_center_fock(n_atoms, n, atoms, f, projector, projector, f, stream, 0.5);
    }
}
void NddoWorkspace::check(cudaStream_t stream) const
{
    if (unpaired)
    {
        const int nn = n * n;
        const int tiles = grid_size(nn);
        spin_energy<<<dim3(tiles, 2), kDefaultBlock, 0, stream>>>(nn, p + nn, h, f, eigenvalues);
        spin_metrics<<<1, spin_width, 0, stream>>>(metrics, spin_history, eigenvalues, 2 * tiles);
    }
    else
    {
        electronic_energy(n, p, h, f, &metrics->energy, scratch, scratch_bytes, stream);
        energy_metrics<<<1, 1, 0, stream>>>(metrics);
    }
    // Mix only after measuring the physical Fock matrix. A restricted ion
    // has one commutator FP-PF, an unrestricted molecule has two.
    if (spin_history)
    {
        auto* state = reinterpret_cast<SpinHistory*>(spin_history);
        const int planes = unpaired ? 2 : 1;
        const int length = planes * n * n;
        const int blocks = grid_size(length);
        save_spins<<<dim3(n, n, planes), spin_width, 0, stream>>>(n, f, unpaired ? p + n * n : p, state, metrics);
        gram_row<<<dim3(blocks, depth), kDefaultBlock, 0, stream>>>(length, state, metrics);
        solve_weights<<<1, depth + 2, 0, stream>>>(state, metrics);
        mix_spins<<<blocks, kDefaultBlock, 0, stream>>>(length, f, unpaired ? c : nullptr, state, metrics);
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}
void NddoWorkspace::record_energy(double energy)
{
    result.total_energy_ev = energy;
    result.energy_ha = energy * units::kEvInHartree;
    result.heat_of_formation_kcal_mol = (energy - sum_eisol) * ATV::semiempirical::kAm1EvToKcalMol + sum_atomic_heat;
}
void NddoWorkspace::stage(cudaStream_t stream)
{
    // Keep the captured addresses fixed. A rejected trial must restore the
    // same occupied subspace as the density, even after a solver restart.
    if (pending_c)
        ATV_CUDA_CHECK(cudaMemcpyAsync(pending_c, c, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(pending_p, p, sizeof(double) * n * n * (unpaired ? 3 : 1), cudaMemcpyDeviceToDevice, stream));
    pending = true;
}
void NddoWorkspace::commit() noexcept
{
    if (pending)
    {
        std::swap(accepted_p, pending_p);
        std::swap(accepted_c, pending_c);
        accepted = true;
        pending = false;
    }
}
namespace
{
__global__ void orbital_response(int occupied, int virtuals, const double* energies, double* mixing)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= occupied * virtuals)
        return;
    // Same minimum gap in eV as CPU pseudo-diagonalization.
    const double gap = energies[occupied + k % virtuals] - energies[k / virtuals];
    mixing[k] = energies[occupied] - energies[occupied - 1] >= 0.5 ? -mixing[k] / gap : 0.;
}

__global__ void finish_rotation(NddoMetrics* m, cudaGraphConditionalHandle loop)
{
    ++m->rotations;
    const double delta = m->rotation_delta;
    m->rotation_error = (m->pair_error != 0) || m->eigen_info != 0 || !isfinite(delta);
    const bool contracting = !m->rotation_error && delta <= m->previous_rotation;
    const bool more = contracting && delta > 1.e-14 && m->rotations < 24;
    m->use_rotation = more || (contracting && delta <= 1.e-14);
    cudaGraphSetConditional(loop, static_cast<unsigned int>(more));
    m->previous_rotation = delta;
}

__global__ void select_projector(int size, double* force_p, const double* candidate, const double* accepted,
                                 const NddoMetrics* m)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < size)
        force_p[k] = m->use_rotation ? candidate[k] : accepted[k];
}
} // namespace

void NddoWorkspace::rotate(const cuda::Frame& frame, cudaStream_t stream, cudaGraphConditionalHandle loop)
{
    // Fixed reference orbitals. Reuse the SCF scratch for F Cocc, the
    // virtual-occupied amplitudes and the response-corrected projector.
    fock(frame, stream, force_p);
    const int nv = n - occupied;
    const double* virt = c + n * occupied;
    const double one = 1;
    const double zero = 0;
    const double two = 2;
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occupied, n, &one, f, n, c, n, &zero, next, n);
    transform_orbitals(blas, CUBLAS_OP_T, CUBLAS_OP_N, nv, occupied, n, &one, virt, n, next, n, &zero, f, nv);
    orbital_response<<<grid_size(occupied * nv), kDefaultBlock, 0, stream>>>(occupied, nv, eigenvalues, f);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaMemcpyAsync(next, c, sizeof(double) * n * occupied, cudaMemcpyDeviceToDevice, stream));
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, occupied, nv, &one, virt, n, f, nv, &one, next, n);
    transform_orbitals(blas, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occupied, &two, next, n, next, n, &zero, f, n);
    density_residual(n, force_p, f, &metrics->rotation_delta, scratch, scratch_bytes, stream);
    finish_rotation<<<1, 1, 0, stream>>>(metrics, loop);
    ATV_CUDA_CHECK(cudaGetLastError());
    select_projector<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n * n, force_p, f, p, metrics);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void NddoWorkspace::compute_forces(const cuda::Frame& frame, cudaStream_t stream)
{
    forces_valid = false;
    if (!frame.atoms.fx || !frame.atoms.fy || !frame.atoms.fz || !frame.force_fault)
        throw std::invalid_argument("CUDA NDDO forces require Frame force storage");
    if (!unpaired)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(eigen_work, f, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        if (occupied < n)
        {
            if (spin_history)
            {
                // SP2 does not construct the virtual orbitals. Diagonalize the
                // final Fock matrix once for the orbital response and the spectrum.
                ATV_CUDA_CHECK(cudaMemcpyAsync(c, f, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
                batched->launch(solver, n, c, eigenvalues, &metrics->eigen_info, stream);
            }
            ATV_CUDA_CHECK(cudaMemcpyAsync(force_p, p, sizeof(double) * n * n, cudaMemcpyDeviceToDevice, stream));
        }
        ATV_CUDA_CHECK(cudaGraphLaunch(response_graph, stream));
        forces_valid = true;
        return;
    }
    pair_forces(rows, n, atoms, reinterpret_cast<const double*>(frame.atoms.x),
                reinterpret_cast<const double*>(frame.atoms.y), reinterpret_cast<const double*>(frame.atoms.z), p,
                forces, &metrics->pair_error, stream, unpaired ? p + n * n : nullptr);
    if (!unpaired)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(&host_metrics->pair_error, &metrics->pair_error, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host_metrics->pair_error)
            throw std::runtime_error("CUDA NDDO analytic force assembly failed");
    }
    forces_valid = true;
}
void NddoWorkspace::publish(cuda::Frame& frame, cudaStream_t stream, bool accumulate, unsigned long long* iterations)
{
    atomic_charges(n_atoms, n, atoms, p, charges, stream, metrics->dipole_debye);
    publish_result<<<grid_size(n_atoms, warp::kSubgroupSize), warp::kSubgroupSize, 0, stream>>>(
        n_atoms, n, atoms, p, charges, metrics, forces_valid ? forces : nullptr, frame, accumulate, iterations,
        unpaired != 0);
    ATV_CUDA_CHECK(cudaGetLastError());
    // Queue the pinned outputs ahead of the final criterion read. The
    // host only consumes these buffers after a successful verdict.
    if (unpaired)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(host_output, charges, (forces_valid ? 4 : 1) * n_atoms * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
    }
    results_on_host = false;
    if (unpaired)
        return; // The spin criterion retrieves metrics after the output copy.
    // Nested evaluations share the parent's sticky fault and retrieval.
    if (accumulate)
        return;
    // The restricted standalone verdict preceded publication. Retrieve the
    // molecular moment with any force faults at the existing result boundary.
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (forces_valid && (host_metrics->pair_error || host_metrics->rotation_error))
    {
        forces_valid = false;
        throw std::runtime_error("CUDA NDDO analytic force assembly failed");
    }
}
void NddoWorkspace::download(cudaStream_t stream)
{
    if (!result.converged || results_on_host)
        return;
    std::copy_n(host_metrics->dipole_debye, 3, result.dipole_debye.emplace().begin());
    result.mulliken_charges.resize(n_atoms);
    if (forces_valid)
        result.forces_ev_a.resize(3 * static_cast<std::size_t>(n_atoms));
    if (unpaired)
    {
        std::copy_n(host_output, n_atoms, result.mulliken_charges.data());
        if (forces_valid)
            std::copy_n(host_output + n_atoms, 3 * n_atoms, result.forces_ev_a.data());
        results_on_host = true;
        return;
    }
    if (!stream)
    {
        ATV_CUDA_CHECK(
            cudaMemcpy(result.mulliken_charges.data(), charges, n_atoms * sizeof(double), cudaMemcpyDeviceToHost));
        if (forces_valid)
        {
            ATV_CUDA_CHECK(cudaMemcpy(result.forces_ev_a.data(), forces, result.forces_ev_a.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost));
        }
        results_on_host = true;
        return;
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(result.mulliken_charges.data(), charges, n_atoms * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    if (forces_valid)
    {
        ATV_CUDA_CHECK(cudaMemcpyAsync(result.forces_ev_a.data(), forces, result.forces_ev_a.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    results_on_host = true;
}
std::string NddoStep::name() const
{
    static const char* names[] = {"nddo_diagonalize", "nddo_density", "nddo_fock", "nddo_check"};
    return names[static_cast<int>(phase_)];
}
void NddoStep::launch(const cuda::LaunchContext& ctx)
{
    // The graph already ran the physical stages. Expose the corresponding
    // check to later components in this slot without recomputing the SCF.
    if (work_.checks)
    {
        if (phase_ == ATV::nddo::Phase::check && ctx.runtime.loop.metrics)
            work_.checks[ctx.step].publish(*ctx.runtime.loop.metrics);
        return;
    }
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    switch (phase_)
    {
    case ATV::nddo::Phase::diagonalize:
        work_.diagonalize(stream);
        break;
    case ATV::nddo::Phase::density:
        work_.density(stream);
        break;
    case ATV::nddo::Phase::fock:
        work_.fock(ctx.frame, stream);
        break;
    case ATV::nddo::Phase::check:
        work_.check(stream);
        break;
    default:
        throw std::logic_error("Invalid NDDO physical stage");
    }
}
void NddoConverged::judge_spins(cudaStream_t stream) const
{
    spin_verdict<<<1, 1, 0, stream>>>(
        work_.metrics, ATV::semiempirical::internal::nddo_density_tolerance(density_tol_, true), energy_tol_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void NddoWorkspace::retrieve_metrics(const cuda::Context& ctx) const
{
    auto* const stream = static_cast<cudaStream_t>(ctx.stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_metrics, metrics, sizeof(NddoMetrics), cudaMemcpyDeviceToHost, stream));
    if (cuda::EventRing* ring = ctx.profile)
        ring->count(Metric::bytes_d2h, sizeof(NddoMetrics));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
}
Verdict NddoConverged::verdict(const cuda::LoopState& state)
{
    // The step graph already published the metrics of a closed-shell solve.
    if (work_.unpaired)
        work_.retrieve_metrics(state.runtime);
    const auto& m = *work_.host_metrics;
    work_.result.iterations = m.iterations;
    if (state.runtime.loop.metrics)
        m.publish(*state.runtime.loop.metrics);
    if (work_.unpaired && (!m.converged || m.failed))
        return Verdict::Stop;
    if (m.pair_error || m.eigen_info || !std::isfinite(m.energy) || !std::isfinite(m.density_delta) ||
        std::isnan(m.energy_delta))
        return Verdict::Stop;
    work_.record_energy(m.energy);
    if (work_.unpaired)
        return Verdict::Converged;
    return judge(m.density_delta, m.energy_delta, density_tol_, energy_tol_);
}
} // namespace ATV::cuda::semiempirical::internal
