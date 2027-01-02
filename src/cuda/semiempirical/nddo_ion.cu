/// @file cuda/semiempirical/nddo_ion.cu
/// @brief SCF and orbital response of one small closed-shell ion, each in a single kernel.
///
/// A processor of the device has few FP64 units, and a launch costs more than
/// a product of two matrices with 32 orbitals. The blocks of one cooperative
/// kernel therefore share each step and stay until the SCF ends. A block owns
/// one column of every matrix, and a lane one element of it.
#include "nddo_ion.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "nddo_pair.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
constexpr int width = ion_width;
static_assert(width == warp::kSubgroupSize);
// Eight heavy atoms: 7 x 10 partners in the Coulomb sum and 4 on the atom.
constexpr int max_terms = 74;
// The smallest gap of the CPU pseudo-diagonalization [eV].
constexpr double minimum_gap = 0.5;
constexpr int coarse_steps = 3;
constexpr float coarse_rotation = 0.1F;
// Below the roundoff of the couplings, a rotation only adds noise.
constexpr float negligible_rotation = 1.e-15F;
constexpr double orthonormal = 4.e-15;
constexpr double inner_coupling = 1.e-12; // [eV]
constexpr float inner_rotation = 0.1F;
using Matrix = double[width][width]; // By columns.
using Reduce = cub::BlockReduce<double, width>;

// Both elements of a symmetric pair run the same arithmetic.
struct Element
{
    int row, col;
    bool active;
};

__device__ Element own_element(int n)
{
    const int i = threadIdx.x;
    const int j = blockIdx.x;
    return {max(i, j), min(i, j), i < n};
}

// Shared buffers of the functions. Both kernels declare one: the linker charges
// a kernel for every shared variable of a function that two kernels call.
union Scratch {
    unsigned short slot[width * (width - 1) / 2]; // Of the pair of two atoms.
    double vector[width];
};

// The Fock matrix is linear in the density. Each lane keeps the coefficients
// of its own element in shared memory, for the whole SCF.
struct FockTerms
{
    double weight[max_terms][width];
    unsigned short index[max_terms][width];
};

__device__ int pack_index(int i, int j) { return i > j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; }

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one element is on an atom or between two
__device__ int collect_terms(const IonSystem& s, const Element& e, FockTerms& terms, Scratch& scratch)
{
    auto& slot = scratch.slot;
    const int lane = threadIdx.x;
    for (int k = lane; k < s.n_atoms * (s.n_atoms - 1) / 2; k += width)
    {
        const auto [i, j] = s.pairs.entries[k];
        slot[i * (i - 1) / 2 + j] = static_cast<unsigned short>(k);
    }
    __syncthreads();
    if (!e.active)
        return 0;
    int count = 0;
    // The kernel works with half the density, the projector.
    const auto add = [&](double weight, int i, int j) {
        terms.weight[count][lane] = 2. * weight;
        terms.index[count][lane] = static_cast<unsigned short>(i * width + j);
        ++count;
    };
    const auto find = [&](int orbital) {
        int atom = 0;
        while (s.atoms[atom].first_ao + s.atoms[atom].n_orbitals <= orbital)
            ++atom;
        return atom;
    };
    const auto tile = [&](int i, int j) { return s.tiles + 100 * slot[i * (i - 1) / 2 + j]; };
    const int ia = find(e.row);
    const int ib = find(e.col);
    const auto& a = s.atoms[ia];
    const auto& b = s.atoms[ib];
    const int mu = e.row - a.first_ao;
    const int nu = e.col - b.first_ao;
    if (ia != ib)
    {
        // Exchange: -1/2 sum P(k,l) (mu k|nu l).
        const auto* eri = tile(ia, ib);
        for (int k = 0; k < a.n_orbitals; ++k)
        {
            for (int l = 0; l < b.n_orbitals; ++l)
                add(-.5 * eri[pack_index(mu, k) * 10 + pack_index(nu, l)], a.first_ao + k, b.first_ao + l);
        }
        return count;
    }
    for (int other = 0; other < s.n_atoms; ++other)
    {
        if (other == ia)
            continue;
        const auto& partner = s.atoms[other];
        const auto* eri = other < ia ? tile(ia, other) : tile(other, ia);
        const int own = pack_index(mu, nu);
        for (int k = 0; k < partner.n_orbitals; ++k)
        {
            for (int l = 0; l <= k; ++l)
            {
                const int pair = pack_index(k, l);
                add((k == l ? 1. : 2.) * eri[other < ia ? own * 10 + pair : pair * 10 + own], partner.first_ao + k,
                    partner.first_ao + l);
            }
        }
    }
    if (mu != nu)
    {
        const double exchange = detail::one_center_integral(a, mu, nu, mu, nu);
        add(1.5 * exchange - .5 * detail::one_center_integral(a, mu, mu, nu, nu), e.row, e.col);
        return count;
    }
    for (int k = 0; k < a.n_orbitals; ++k)
    {
        add(detail::one_center_integral(a, mu, mu, k, k) - .5 * detail::one_center_integral(a, mu, k, mu, k),
            a.first_ao + k, a.first_ao + k);
    }
    return count;
}

__device__ double contract(const FockTerms& terms, int count, const Matrix& x)
{
    const auto* const p = &x[0][0];
    double sum = 0.;
    for (int k = 0; k < count; ++k)
        sum += terms.weight[k][threadIdx.x] * p[terms.index[k][threadIdx.x]];
    return sum;
}

__device__ void load(int n, const double* plane, Matrix& x)
{
    const int lane = threadIdx.x;
    for (int k = 0; lane < n && k < n; ++k)
        x[k][lane] = plane[k * n + lane];
    __syncthreads();
}

__device__ void store(int n, double value, double* plane)
{
    if (threadIdx.x < n)
        plane[blockIdx.x * n + threadIdx.x] = value;
}

// The element histories live in shared memory. They go to the device memory
// only when the kernel has to leave before the SCF ends.
using ElementHistory = double[2 * pulay_depth][width];

template <bool Save>
__device__ void move_history(const IonSystem& s, const Element& e, PulayHistory& state, ElementHistory& own)
{
    auto* const planes = reinterpret_cast<double*>(s.history + 1);
    for (int k = 0; k < 2 * pulay_depth; ++k)
    {
        if (!e.active)
        {
            own[k][threadIdx.x] = 0.;
            continue;
        }
        auto& saved = planes[(k * s.n + e.col) * s.n + e.row];
        if constexpr (Save)
        {
            saved = own[k][threadIdx.x];
        }
        else
        {
            own[k][threadIdx.x] = saved;
        }
    }
    if (!threadIdx.x)
    {
        if constexpr (!Save)
        {
            state = *s.history;
        }
        else if (!blockIdx.x)
        {
            *s.history = state;
        }
    }
    __syncthreads();
}

// Store the physical Fock matrix and the commutator FP-PF, and add up the
// products of the new residual with the kept ones over this block.
__device__ void record_residual(const IonSystem& s, const Element& e, const PulayHistory& state, const Matrix& x,
                                const Matrix& f, double fock, ElementHistory& own)
{
    __shared__ double part[pulay_depth][4];
    const int lane = threadIdx.x;
    double residual = 0.;
    if (e.active)
    {
        for (int k = 0; k < s.n; ++k)
            residual += f[e.row][k] * x[e.col][k] - x[e.row][k] * f[e.col][k];
    }
    own[state.slot][lane] = fock;
    own[pulay_depth + state.slot][lane] = residual;
    __syncthreads();
    const int vectors = min(pulay_depth, state.count + 1);
    const int i = lane / 4;
    if (i < vectors)
    {
        double sum = 0.;
        for (int k = lane % 4; k < width; k += 4)
            sum += own[pulay_depth + state.slot][k] * own[pulay_depth + i][k];
        part[i][lane % 4] = sum;
    }
    __syncthreads();
    if (lane < vectors)
        s.exchange->gram[blockIdx.x][lane] = (part[lane][0] + part[lane][1]) + (part[lane][2] + part[lane][3]);
}

// Every block solves the same small system and mixes its own elements.
__device__ double extrapolate(const IonSystem& s, PulayHistory& state, double fock, ElementHistory& own)
{
    const int lane = threadIdx.x;
    if (lane < min(pulay_depth, state.count + 1))
    {
        double sum = 0.;
        for (int k = 0; k < gridDim.x; ++k)
            sum += s.exchange->gram[k][lane];
        state.row[lane] = sum;
    }
    __syncthreads();
    solve_pulay(state);
    __syncthreads();
    if (state.restart)
    {
        own[0][lane] = fock;
        own[pulay_depth][lane] = own[pulay_depth + state.newest][lane];
        return fock;
    }
    double sum = 0.;
    for (int k = 0; k < state.count; ++k)
        sum += state.weights[k] * own[k][lane];
    return sum;
}

enum class Basis
{
    Stationary, // No rotation above roundoff.
    Rotated,
    Coarse, // A large rotation. The same Fock matrix needs another one.
    Unresolved
};

// One step towards the occupied space of the Fock matrix in plane, from the
// orbitals of the last step. First order in the coupling, as the CPU
// pseudo-diagonalization, but the exponential keeps the basis orthonormal.
// The remaining error of the overlap goes into the same update.
template <class Grid>
__device__ Basis rotate_orbitals(Grid& grid, const IonSystem& s, const double* plane, Matrix& x, Matrix& f,
                                 Scratch& scratch)
{
    auto& vector = scratch.vector;
    const int n = s.n;
    const int lane = threadIdx.x;
    const int own = blockIdx.x;
    load(n, s.orbitals, x);
    load(n, plane, f);
    double value = 0.;
    for (int k = 0; lane < n && k < n; ++k)
        value += f[k][lane] * x[own][k];
    vector[lane] = value;
    __syncthreads();
    if (lane < n)
    {
        double coupling = 0.;
        double overlap = 0.;
        for (int k = 0; k < n; ++k)
        {
            coupling += x[lane][k] * vector[k];
            overlap += x[lane][k] * x[own][k];
        }
        store(n, coupling, s.coupling);
        store(n, (lane == own ? 1. : 0.) - overlap, s.defect);
    }
    grid.sync();

    load(n, s.coupling, f);
    double highest = -HUGE_VAL;
    double lowest = HUGE_VAL;
    for (int k = 0; k < n; ++k)
    {
        if (k < s.occupied)
        {
            highest = fmax(highest, f[k][k]);
        }
        else
        {
            lowest = fmin(lowest, f[k][k]);
        }
    }
    if (!(lowest - highest >= minimum_gap))
        return Basis::Unresolved;
    // Column lane of the antisymmetric generator. A rounded angle changes the
    // step, but never its fixed point.
    double generator[width];
    double defect[width];
    float largest = 0.F; // Between the occupied and virtual orbitals.
    float inner = 0.F;
    bool deformed = false;
#pragma unroll
    for (int k = 0; k < width; ++k)
    {
        generator[k] = 0.;
        defect[k] = 0.;
        if (lane >= n || k >= n)
            continue;
        defect[k] = s.defect[lane * n + k];
        deformed = deformed || fabs(defect[k]) > orthonormal;
        if (k == lane)
            continue;
        const double coupling = f[min(k, lane)][max(k, lane)];
        const double gap = f[lane][lane] - f[k][k];
        if ((k < s.occupied) != (lane < s.occupied))
        {
            generator[k] = coupling * (1.F / static_cast<float>(gap));
            largest = fmaxf(largest, fabsf(static_cast<float>(generator[k])));
        }
        else if (fabs(coupling) > inner_coupling)
        {
            // Keep the orbitals canonical. The density does not depend on
            // these rotations, so a limited angle is enough at small gaps.
            const float angle = fminf(fabsf(static_cast<float>(coupling) / static_cast<float>(gap)), inner_rotation);
            generator[k] = (coupling > 0.) == (gap > 0. || (gap == 0. && lane > k)) ? angle : -angle;
            inner = fmaxf(inner, angle);
        }
    }
    const bool coarse = __syncthreads_or(static_cast<int>(largest > coarse_rotation)) != 0;
    const bool moving =
        __syncthreads_or(static_cast<int>(largest > negligible_rotation || inner > 0.F || deformed)) != 0;
    if (!moving)
        return Basis::Stationary;
    // The fourth power enters the overlap of the second-order exponential.
    const int order = __syncthreads_or(static_cast<int>(fmaxf(largest, inner) > 1.e-4F)) != 0 ? 6 : 2;
    // Row own of the orbitals times the exponential.
    double sum = 0.;
#pragma unroll
    for (int k = 0; k < width; ++k)
        sum += k < n ? x[k][own] * defect[k] : 0.;
    sum = .5 * sum + x[lane][own];
    vector[lane] = lane < n ? x[lane][own] : 0.;
    __syncthreads();
    for (int power = 1; power <= order; ++power)
    {
        double term = 0.;
#pragma unroll
        for (int k = 0; k < width; ++k)
            term += vector[k] * generator[k];
        term /= power;
        sum += term;
        __syncthreads();
        vector[lane] = term;
        __syncthreads();
    }
    if (lane < n)
        s.orbitals[lane * n + own] = sum;
    grid.sync();
    return coarse ? Basis::Coarse : Basis::Rotated;
}

// Leaves the projector of the occupied orbitals in x.
template <class Grid>
__device__ double project(Grid& grid, const IonSystem& s, Matrix& x)
{
    const int lane = threadIdx.x;
    const int own = blockIdx.x;
    load(s.n, s.orbitals, x);
    double value = 0.;
    if (s.occupied == s.n)
    {
        value = lane == own ? 1. : 0.;
    }
    else
    {
        for (int k = 0; k < s.occupied; ++k)
            value += x[k][lane] * x[k][own];
    }
    store(s.n, value, s.projector);
    grid.sync();
    load(s.n, s.projector, x);
    return lane < s.n ? value : 0.;
}

__device__ double largest_change(double change, typename Reduce::TempStorage& temp)
{
    return Reduce(temp).Reduce(isfinite(change) ? change : HUGE_VAL, ::cuda::maximum<>{});
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the stages of one SCF between its barriers
__global__ void ion_scf(IonSystem s, cudaGraphConditionalHandle loop, cudaGraphConditionalHandle retry)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = threadIdx.x;
    const bool root = !blockIdx.x && !lane;
    const Element e = own_element(s.n);
    const int own_index = blockIdx.x * s.n + lane;
    auto& m = *s.metrics;
    __shared__ FockTerms terms;
    __shared__ Matrix x;
    __shared__ Matrix f;
    __shared__ Scratch scratch;
    __shared__ ElementHistory own;
    __shared__ PulayHistory state;
    __shared__ typename Reduce::TempStorage temp;
    const int count = collect_terms(s, e, terms, scratch);
    const double core = e.active ? s.hcore[own_index] : 0.;
    double density = e.active ? s.density[own_index] : 0.;
    bool resolved = m.ion_retry;
    const double* target = s.mixed;
    if (m.iterations > 0)
    {
        move_history<false>(s, e, state, own);
    }
    else
    {
        if (!lane)
            state = {};
        if (!resolved)
            target = s.fock; // Of the initial density.
    }
    // A barrier separates these reads from the first writes of any block.
    grid.sync();
    if (root)
    {
        m.ion_retry = false;
        cudaGraphSetConditional(loop, 0);
        cudaGraphSetConditional(retry, 0);
    }
    for (;;)
    {
        for (int step = 0; !resolved && s.occupied < s.n && step < coarse_steps; ++step)
        {
            const Basis basis = rotate_orbitals(grid, s, target, x, f, scratch);
            if (basis == Basis::Unresolved)
            {
                move_history<true>(s, e, state, own);
                if (target != s.mixed)
                    store(s.n, lane < s.n ? target[own_index] : 0., s.mixed);
                if (root)
                {
                    m.ion_retry = true;
                    ++m.full_solves;
                    cudaGraphSetConditional(loop, 1);
                    cudaGraphSetConditional(retry, 1);
                }
                return;
            }
            if (basis != Basis::Coarse)
                break;
        }
        resolved = false;
        target = s.mixed;
        const double value = project(grid, s, x);
        // The whole projector is at hand, so the Fock matrix needs no barrier.
        const double change = fabs(2. * value - density);
        density = 2. * value;
        const double fock = e.active ? core + contract(terms, count, x) : 0.;
        store(s.n, density, s.density);
        store(s.n, fock, s.fock);
        const double energy = Reduce(temp).Sum(.5 * density * (core + fock));
        __syncthreads();
        const double delta = largest_change(change, temp);
        if (!lane)
        {
            s.exchange->energy[blockIdx.x] = energy;
            s.exchange->delta[blockIdx.x] = delta;
        }
        grid.sync();
        // Judge in one block while all of them prepare the next iteration.
        if (root)
        {
            m.energy = m.density_delta = 0.;
            for (int k = 0; k < gridDim.x; ++k)
            {
                m.energy += s.exchange->energy[k];
                m.density_delta = fmax(m.density_delta, s.exchange->delta[k]);
            }
            measure_energy(m);
            vote_iteration(m, s.checks);
        }
        load(s.n, s.fock, f);
        record_residual(s, e, state, x, f, fock, own);
        grid.sync();
        const auto verdict = m.verdict;
        if (verdict == Verdict::Stop || (verdict == Verdict::Converged && !m.external))
            return;
        store(s.n, extrapolate(s, state, fock, own), s.mixed);
        if (m.external)
        {
            move_history<true>(s, e, state, own);
            return;
        }
        grid.sync();
    }
}

// The diagonal of the Fock matrix in the basis of the orbitals. A coupling
// shifts a level by at most its size, and by its square over the gap. Publish
// the levels when this bound is below the roundoff that matters.
__device__ void publish_levels(const IonSystem& s, const Matrix& f, double* levels)
{
    const int lane = threadIdx.x;
    double shift = 0.;
    for (int k = 0; lane < s.n && k < s.n; ++k)
    {
        const double deformed = fabs(s.defect[lane * s.n + k] * f[lane][lane]);
        if (k == lane)
        {
            shift += deformed;
            continue;
        }
        const double coupling = fabs(f[min(k, lane)][max(k, lane)]) + deformed;
        const double gap = fabs(f[lane][lane] - f[k][k]);
        shift += 4. * coupling < gap ? 2. * coupling * coupling / gap : 2. * coupling;
    }
    s.metrics->levels_ready = __syncthreads_and(static_cast<int>(shift <= 1.e-11)) != 0;
    if (lane < s.n)
        levels[lane] = f[lane][lane];
}

// The gradient is first order in the remaining occupied-virtual residual.
// Relax the orbitals for its contraction only, as the CPU relaxed_projector_.
__global__ void ion_response(IonSystem s, double* relaxed, double* levels)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = threadIdx.x;
    const bool root = !blockIdx.x && !lane;
    const Element e = own_element(s.n);
    const int own_index = blockIdx.x * s.n + lane;
    auto& m = *s.metrics;
    if (m.verdict != Verdict::Converged)
        return;
    __shared__ FockTerms terms;
    __shared__ Matrix x;
    __shared__ Matrix f;
    __shared__ Scratch scratch;
    __shared__ typename Reduce::TempStorage temp;
    const int count = collect_terms(s, e, terms, scratch);
    const double core = e.active ? s.hcore[own_index] : 0.;
    const double accepted = e.active ? s.density[own_index] : 0.;
    double density = accepted;
    double previous = 1.e-5;
    const double* target = s.fock;
    int steps = 0;
    bool contracted = s.occupied == s.n;
    while (!contracted && steps < 24)
    {
        const Basis basis = rotate_orbitals(grid, s, target, x, f, scratch);
        if (!steps && !blockIdx.x)
            publish_levels(s, f, levels);
        if (basis == Basis::Unresolved)
            break;
        ++steps;
        const double value = project(grid, s, x);
        const double delta = largest_change(fabs(2. * value - density), temp);
        density = 2. * value;
        store(s.n, e.active ? core + contract(terms, count, x) : 0., s.mixed);
        if (!lane)
            s.exchange->delta[blockIdx.x] = delta;
        grid.sync();
        target = s.mixed;
        double largest = 0.;
        for (int k = 0; k < gridDim.x; ++k)
            largest = fmax(largest, s.exchange->delta[k]);
        if (!(largest <= previous))
            break;
        contracted = largest <= 1.e-14;
        previous = largest;
    }
    store(s.n, contracted ? density : accepted, relaxed);
    if (root)
    {
        m.rotations = steps;
        m.rotation_delta = previous;
    }
}
} // namespace

void launch_ion_scf(const IonSystem& system, cudaStream_t stream, cudaGraphConditionalHandle loop,
                    cudaGraphConditionalHandle retry)
{
    auto argument = system;
    void* arguments[] = {&argument, &loop, &retry};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(ion_scf, system.n, width, arguments, 0, stream));
}

void launch_ion_response(const IonSystem& system, double* relaxed, double* levels, cudaStream_t stream)
{
    auto argument = system;
    void* arguments[] = {&argument, &relaxed, &levels};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(ion_response, system.n, width, arguments, 0, stream));
}
} // namespace ATV::cuda::semiempirical::internal
