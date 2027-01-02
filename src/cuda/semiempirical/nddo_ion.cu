/// @file cuda/semiempirical/nddo_ion.cu
/// @brief SCF and orbital response of one small closed-shell ion, each in a single kernel.
///
/// A launch costs more than a product of two matrices with 32 orbitals. The
/// blocks of one cooperative kernel therefore share each step and stay until
/// the SCF ends. A block owns one column of every matrix and each of its lanes
/// one element. A warp reaches only the FP64 units of its own quarter of the
/// processor, so four warps, the teams, split the sum over the orbitals.
#include "nddo_ion.cuh"

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "nddo_pair.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <atomiverse/cuda/device/compat/cub/warp/warp_reduce.cuh>
#include <atomiverse/cuda/device/compat/cuda/functional.h>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
constexpr int width = ion_width;
static_assert(width == warp::kSubgroupSize);
constexpr int teams = 4;
// Eight heavy atoms: 7 x 10 partners in the Coulomb sum and 4 on the atom.
constexpr int max_terms = 76;
static_assert(max_terms % teams == 0);
// The smallest gap of the CPU pseudo-diagonalization [eV].
constexpr float minimum_gap = 0.5F;
constexpr int coarse_steps = 3;
constexpr float coarse_rotation = 0.1F;
// Below the roundoff of the couplings, a rotation only adds noise.
constexpr float negligible_rotation = 1.e-14F;
constexpr float orthonormal = 4.e-15F;
constexpr float inner_coupling = 1.e-12F; // [eV]
constexpr float inner_rotation = 0.1F;
using Matrix = double[width][width]; // By columns.
using Reduce = cub::WarpReduce<double, width>;

__device__ int team() { return threadIdx.x / width; }

// Shared buffers of the functions. The kernels declare them: the linker charges
// a kernel for every shared variable of a function that two kernels call.
struct Scratch
{
    double part[2][teams][width];
    union {
        struct
        {
            unsigned short slot[width * (width - 1) / 2]; // Of the pair of two atoms.
            unsigned char first[width], orbitals[width];  // Of an atom.
            unsigned char owner[width];                   // Atom of an orbital.
        } layout;
        double vector[width];
    };
    float levels[width]; // Diagonal of the last couplings [eV].
};

// The part of one team in the sum over all orbitals.
template <class Term>
__device__ double partial(const Term& term)
{
    double value = 0.;
#pragma unroll
    for (int k = 0; k < width; k += teams)
        value += term(k + team());
    return value;
}

// Wait for the block between both functions.
__device__ void contribute(Scratch& scratch, int buffer, double value)
{
    scratch.part[buffer][team()][warp::lane()] = value;
}
__device__ double total(const Scratch& scratch, int buffer)
{
    const auto& part = scratch.part[buffer];
    const int lane = warp::lane();
    return (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
}

// Both elements of a symmetric pair run the same arithmetic.
struct Element
{
    int row, col;
    bool active;
};

__device__ Element own_element(int n)
{
    const int i = warp::lane();
    const int j = blockIdx.x;
    return {max(i, j), min(i, j), i < n && j < n};
}

// The Fock matrix is linear in the density. Each lane keeps the coefficients
// of its own element in shared memory, for the whole SCF.
struct FockTerms
{
    union {
        double weight;
        struct
        {
            float factor;
            int integral;
        } source; // Until the integral has been read.
    } terms[max_terms][width];
    unsigned short index[max_terms][width];
};

__device__ int pack_index(int i, int j) { return i > j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; }

__device__ void read_layout(const IonSystem& s, Scratch& scratch)
{
    auto& layout = scratch.layout;
    const int k = threadIdx.x;
    for (int p = k; p < s.n_atoms * (s.n_atoms - 1) / 2; p += blockDim.x)
    {
        const auto [i, j] = s.pairs.entries[p];
        layout.slot[i * (i - 1) / 2 + j] = static_cast<unsigned short>(p);
    }
    if (k < s.n_atoms)
    {
        const int first = s.atoms[k].first_ao;
        const int orbitals = s.atoms[k].n_orbitals;
        layout.first[k] = static_cast<unsigned char>(first);
        layout.orbitals[k] = static_cast<unsigned char>(orbitals);
        for (int mu = 0; mu < orbitals; ++mu)
            layout.owner[first + mu] = static_cast<unsigned char>(k);
    }
    __syncthreads();
}

// Returns a multiple of the number of teams.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one element is on an atom or between two
__device__ int collect_terms(const IonSystem& s, const Element& e, FockTerms& terms, Scratch& scratch)
{
    read_layout(s, scratch);
    const auto& layout = scratch.layout;
    const int lane = warp::lane();
    if (!e.active)
        return 0;
    // The kernel works with half the density, the projector.
    int count = 0;
    const auto add = [&](float factor, int integral, int i, int j) {
        if (count % teams == team())
        {
            terms.terms[count][lane].source = {2.F * factor, integral};
            terms.index[count][lane] = static_cast<unsigned short>(i * width + j);
        }
        ++count;
    };
    const auto tile = [&](int i, int j) { return 100 * layout.slot[i * (i - 1) / 2 + j]; };
    const int ia = layout.owner[e.row];
    const int ib = layout.owner[e.col];
    const int mu = e.row - layout.first[ia];
    const int nu = e.col - layout.first[ib];
    if (ia != ib)
    {
        // Exchange: -1/2 sum P(k,l) (mu k|nu l).
        const int eri = tile(ia, ib);
        for (int k = 0; k < layout.orbitals[ia]; ++k)
        {
            for (int l = 0; l < layout.orbitals[ib]; ++l)
            {
                add(-.5F, eri + pack_index(mu, k) * 10 + pack_index(nu, l), layout.first[ia] + k, layout.first[ib] + l);
            }
        }
    }
    else
    {
        const int own = pack_index(mu, nu);
        for (int other = 0; other < s.n_atoms; ++other)
        {
            if (other == ia)
                continue;
            const int eri = other < ia ? tile(ia, other) + own * 10 : tile(other, ia) + own;
            const int stride = other < ia ? 1 : 10;
            for (int k = 0; k < layout.orbitals[other]; ++k)
            {
                for (int l = 0; l <= k; ++l)
                {
                    add(k == l ? 1.F : 2.F, eri + pack_index(k, l) * stride, layout.first[other] + k,
                        layout.first[other] + l);
                }
            }
        }
    }
    // Issue several reads before the first use.
    constexpr int reads = 4;
    for (int first = team(); first < count; first += reads * teams)
    {
        double value[reads];
#pragma unroll
        for (int i = 0; i < reads; ++i)
        {
            const int k = first + i * teams;
            value[i] = k < count ? s.tiles[terms.terms[k][lane].source.integral] : 0.;
        }
#pragma unroll
        for (int i = 0; i < reads; ++i)
        {
            const int k = first + i * teams;
            if (k < count)
                terms.terms[k][lane].weight = terms.terms[k][lane].source.factor * value[i];
        }
    }
    const auto finish = [&](double weight, int i, int j) {
        if (count % teams == team())
        {
            terms.terms[count][lane].weight = 2. * weight;
            terms.index[count][lane] = static_cast<unsigned short>(i * width + j);
        }
        ++count;
    };
    if (ia == ib)
    {
        const auto& a = s.atoms[ia];
        if (mu != nu)
        {
            const double exchange = detail::one_center_integral(a, mu, nu, mu, nu);
            finish(1.5 * exchange - .5 * detail::one_center_integral(a, mu, mu, nu, nu), e.row, e.col);
        }
        for (int k = 0; mu == nu && k < layout.orbitals[ia]; ++k)
        {
            finish(detail::one_center_integral(a, mu, mu, k, k) - .5 * detail::one_center_integral(a, mu, k, mu, k),
                   layout.first[ia] + k, layout.first[ia] + k);
        }
    }
    while (count % teams)
        finish(0., 0, 0);
    return count;
}

// The two-electron part of the element, from the projector.
__device__ double contract(const FockTerms& terms, int count, const Matrix& x, Scratch& scratch)
{
    const auto* const p = &x[0][0];
    const int lane = warp::lane();
    double value = 0.;
    for (int k = team(); k < count; k += teams)
        value += terms.terms[k][lane].weight * p[terms.index[k][lane]];
    contribute(scratch, 0, value);
    __syncthreads();
    return total(scratch, 0);
}

// The first columns of a plane, and zeros up to the full width. Wait for the
// block before the first use.
__device__ void load(int n, int columns, const double* plane, Matrix& x)
{
    const int lane = warp::lane();
#pragma unroll
    for (int i = 0; i < width; i += teams)
    {
        const int k = i + team();
        x[k][lane] = lane < n && k < columns ? plane[k * n + lane] : 0.;
    }
}

// One team calls.
__device__ void store(int n, double value, double* plane)
{
    if (warp::lane() < n && blockIdx.x < n)
        plane[blockIdx.x * n + warp::lane()] = value;
}

// The element histories live in shared memory. They go to the device memory
// only when the kernel has to leave before the SCF ends.
using ElementHistory = double[2 * pulay_depth][width];

template <bool Save>
__device__ void move_history(const IonSystem& s, const Element& e, PulayHistory& state, ElementHistory& own)
{
    const int lane = warp::lane();
    auto* const planes = reinterpret_cast<double*>(s.history + 1);
    for (int k = team(); k < 2 * pulay_depth; k += teams)
    {
        if (!e.active)
        {
            own[k][lane] = 0.;
            continue;
        }
        auto& saved = planes[(k * s.n + e.col) * s.n + e.row];
        if constexpr (Save)
        {
            saved = own[k][lane];
        }
        else
        {
            own[k][lane] = saved;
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
                                const Matrix& f, double fock, ElementHistory& own, Scratch& scratch)
{
    const int lane = warp::lane();
    contribute(scratch, 0, partial([&](int k) { return e.active ? f[e.row][k] * x[e.col][k] : 0.; }));
    contribute(scratch, 1, partial([&](int k) { return e.active ? x[e.row][k] * f[e.col][k] : 0.; }));
    __syncthreads();
    if (team() == 0)
        own[state.slot][lane] = fock;
    if (team() == 1)
        own[pulay_depth + state.slot][lane] = total(scratch, 0) - total(scratch, 1);
    __syncthreads();
    const auto& residual = own[pulay_depth + state.slot];
    for (int i = team(); i < min(pulay_depth, state.count + 1); i += teams)
    {
        typename Reduce::TempStorage unused; // A full warp reduces by shuffles.
        const double dot = Reduce(unused).Sum(residual[lane] * own[pulay_depth + i][lane]);
        if (!lane)
            s.exchange->gram[blockIdx.x][i] = dot;
    }
}

// Every block solves the same small system and mixes its own elements. The
// result is valid in the first team.
__device__ double extrapolate(const IonSystem& s, PulayHistory& state, double fock, ElementHistory& own,
                              Scratch& scratch)
{
    const int lane = warp::lane();
    if (lane < min(pulay_depth, state.count + 1))
        contribute(scratch, 0, partial([&](int k) { return k < s.n ? s.exchange->gram[k][lane] : 0.; }));
    __syncthreads();
    if (threadIdx.x < min(pulay_depth, state.count + 1))
        state.row[lane] = total(scratch, 0);
    __syncthreads();
    solve_pulay(state);
    __syncthreads();
    if (team())
        return 0.;
    if (state.restart)
    {
        own[0][lane] = fock;
        own[pulay_depth][lane] = own[pulay_depth + state.newest][lane];
        return fock;
    }
    double mixed = 0.;
    for (int k = 0; k < state.count; ++k)
        mixed += state.weights[k] * own[k][lane];
    return mixed;
}

enum class Basis
{
    Stationary, // No rotation above roundoff.
    Rotated,
    Coarse, // A large rotation. The same Fock matrix needs another one.
    Unresolved
};

// The couplings of the orbitals in the Fock matrix of plane, and the error of
// their overlap. Both planes are ready after the next barrier.
__device__ void couple_orbitals(const IonSystem& s, const double* plane, Matrix& x, Matrix& f, Scratch& scratch)
{
    const int lane = warp::lane();
    const int own = min(blockIdx.x, s.n - 1);
    load(s.n, s.n, s.orbitals, x);
    load(s.n, s.n, plane, f);
    __syncthreads();
    contribute(scratch, 0, partial([&](int k) { return f[k][lane] * x[own][k]; }));
    __syncthreads();
    if (team() == 0)
        scratch.vector[lane] = total(scratch, 0);
    __syncthreads();
    contribute(scratch, 0, partial([&](int k) { return x[lane][k] * scratch.vector[k]; }));
    contribute(scratch, 1, partial([&](int k) { return x[lane][k] * x[own][k]; }));
    __syncthreads();
    if (team() == 0)
        store(s.n, total(scratch, 0), s.coupling);
    if (team() == 1)
        store(s.n, (lane == own ? 1. : 0.) - total(scratch, 1), s.defect);
}

// One step towards the occupied space of the Fock matrix in plane, from the
// orbitals of the last step. First order in the coupling, as the CPU
// pseudo-diagonalization, but the exponential keeps the basis orthonormal.
// The remaining error of the overlap goes into the same update. The angles
// only have to contract, so FP32 is enough for them, but not for the rotation:
// its roundoff would mix both spaces.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the votes of one block between two barriers
template <class Grid>
__device__ Basis rotate_orbitals(Grid& grid, const IonSystem& s, const double* plane, Matrix& x, Matrix& f,
                                 Scratch& scratch)
{
    const int n = s.n;
    const int lane = warp::lane();
    const int own = min(blockIdx.x, n - 1);
    couple_orbitals(s, plane, x, f, scratch);
    grid.sync();

    load(n, n, s.coupling, f);
    __syncthreads();
    auto& levels = scratch.levels;
    auto& vector = scratch.vector;
    if (team() == 0)
        levels[lane] = static_cast<float>(f[lane][lane]);
    if (team() == 1)
        vector[lane] = x[lane][own];
    __syncthreads();
    float highest = -HUGE_VALF;
    float lowest = HUGE_VALF;
#pragma unroll
    for (int k = 0; k < width; ++k)
    {
        highest = fmaxf(highest, k < s.occupied ? levels[k] : -HUGE_VALF);
        lowest = fminf(lowest, k >= s.occupied && k < n ? levels[k] : HUGE_VALF);
    }
    if (!(lowest - highest >= minimum_gap))
        return Basis::Unresolved;
    // Column lane of the antisymmetric generator, and of the overlap error.
    constexpr int share = width / teams;
    double generator[share];
    double defect[share];
#pragma unroll
    for (int i = 0; i < share; ++i)
    {
        const int k = i * teams + team();
        defect[i] = lane < n && k < n ? s.defect[lane * n + k] : 0.;
    }
    float largest = 0.F; // Between the occupied and virtual orbitals.
    float inner = 0.F;
    bool deformed = false;
#pragma unroll
    for (int i = 0; i < share; ++i)
    {
        const int k = i * teams + team();
        const bool active = lane < n && k < n && k != lane;
        const bool outer = (k < s.occupied) != (lane < s.occupied);
        deformed = deformed || fabs(defect[i]) > orthonormal;
        const auto coupling = static_cast<float>(f[min(k, lane)][max(k, lane)]);
        const float gap = levels[lane] - levels[k];
        const float ratio = coupling * (1.F / (gap == 0.F ? 1.e-30F : gap));
        // Keep the orbitals canonical inside both spaces. The density does not
        // depend on these rotations, so a limited angle is enough at small gaps.
        const float limited = active && fabsf(coupling) > inner_coupling ? fminf(fabsf(ratio), inner_rotation) : 0.F;
        const bool positive = (coupling > 0.F) == (gap > 0.F || (gap == 0.F && lane > k));
        const float angle = outer ? ratio : (positive ? limited : -limited);
        generator[i] = active ? angle : 0.F;
        largest = fmaxf(largest, active && outer ? fabsf(angle) : 0.F);
        inner = fmaxf(inner, outer ? 0.F : limited);
    }
    const bool coarse = __syncthreads_or(static_cast<int>(largest > coarse_rotation)) != 0;
    if (!__syncthreads_or(static_cast<int>(largest > negligible_rotation || inner > 0.F || deformed)))
        return Basis::Stationary;
    // The error of the overlap has two orders more than the exponential.
    const float angle = fmaxf(largest, inner);
    const int order = __syncthreads_or(static_cast<int>(angle > 1.e-4F)) == 0   ? 2
                      : __syncthreads_or(static_cast<int>(angle > 1.e-2F)) == 0 ? 4
                                                                                : 6;
    // Row own of the orbitals times the exponential, in the first team.
    constexpr double inverse[] = {0., 1., 1. / 2., 1. / 3., 1. / 4., 1. / 5., 1. / 6.};
    contribute(scratch, 1, partial([&](int k) { return vector[k] * defect[k / teams]; }));
    double rotated = team() ? 0. : x[lane][own];
    for (int power = 1; power <= order; ++power)
    {
        contribute(scratch, 0, partial([&](int k) { return vector[k] * generator[k / teams]; }));
        __syncthreads();
        if (!team())
        {
            vector[lane] = total(scratch, 0) * inverse[power];
            rotated += vector[lane];
        }
        __syncthreads();
    }
    if (threadIdx.x < n && blockIdx.x < n)
        s.orbitals[lane * n + own] = rotated + .5 * total(scratch, 1);
    grid.sync();
    return coarse ? Basis::Coarse : Basis::Rotated;
}

// Leaves the projector of the occupied orbitals in x.
template <class Grid>
__device__ double project(Grid& grid, const IonSystem& s, Matrix& x, Scratch& scratch)
{
    const int lane = warp::lane();
    const int own = min(blockIdx.x, s.n - 1);
    load(s.n, s.occupied, s.orbitals, x);
    __syncthreads();
    contribute(scratch, 0, partial([&](int k) { return x[k][lane] * x[k][own]; }));
    __syncthreads();
    // A full shell needs no orbitals.
    const double value = s.occupied == s.n ? static_cast<double>(lane == own && lane < s.n) : total(scratch, 0);
    if (team() == 0)
        store(s.n, value, s.projector);
    grid.sync();
    load(s.n, s.n, s.projector, x);
    __syncthreads();
    return value;
}

// One team of every block calls.
__device__ void publish_change(const IonSystem& s, double change)
{
    typename Reduce::TempStorage unused;
    const double delta = Reduce(unused).Reduce(isfinite(change) ? change : HUGE_VAL, ::cuda::maximum<>{});
    if (!warp::lane() && blockIdx.x < s.n)
        s.exchange->delta[blockIdx.x] = delta;
}

__device__ double largest_change(const IonSystem& s)
{
    double largest = 0.;
#pragma unroll
    for (int k = 0; k < width; ++k)
        largest = fmax(largest, k < s.n ? s.exchange->delta[k] : 0.);
    return largest;
}

// Blocks 0 to n-1 own the columns. Block n repeats their control flow and
// judges the iteration while they prepare the next one.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the stages of one SCF between its barriers
__global__ void ion_scf(IonSystem s, cudaGraphConditionalHandle loop, cudaGraphConditionalHandle retry)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = warp::lane();
    const bool judge = blockIdx.x == s.n && !threadIdx.x;
    const Element e = own_element(s.n);
    const int own_index = blockIdx.x * s.n + lane;
    __shared__ FockTerms terms;
    __shared__ Matrix x;
    __shared__ Matrix f;
    __shared__ Scratch scratch;
    __shared__ ElementHistory own;
    __shared__ PulayHistory state;
    const int count = collect_terms(s, e, terms, scratch);
    const double core = e.active ? s.hcore[own_index] : 0.;
    double density = e.active ? s.density[own_index] : 0.;
    const bool external = s.metrics->external;
    const bool started = s.metrics->iterations > 0;
    bool resolved = s.metrics->ion_retry;
    NddoMetrics m;
    if (judge)
        m = *s.metrics;
    if (started)
    {
        move_history<false>(s, e, state, own);
    }
    else if (!threadIdx.x)
    {
        state = {};
    }
    // The first Fock matrix is that of the initial density.
    const double* target = started || resolved ? s.mixed : s.fock;
    // A barrier separates these reads from the first writes of any block.
    grid.sync();
    if (judge)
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
                if (target != s.mixed && team() == 0)
                    store(s.n, e.active ? target[own_index] : 0., s.mixed);
                if (judge)
                {
                    m.ion_retry = true;
                    ++m.full_solves;
                    *s.metrics = m;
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
        const double value = project(grid, s, x, scratch);
        // The whole projector is at hand, so the Fock matrix needs no barrier.
        const double change = fabs(2. * value - density);
        density = 2. * value;
        const double fock = core + contract(terms, count, x, scratch);
        switch (team())
        {
        case 0:
            store(s.n, density, s.density);
            break;
        case 1:
            store(s.n, fock, s.fock);
            break;
        case 2:
            publish_change(s, e.active ? change : 0.);
            break;
        default:
            typename Reduce::TempStorage unused;
            const double energy = Reduce(unused).Sum(e.active ? .5 * density * (core + fock) : 0.);
            if (!lane && blockIdx.x < s.n)
                s.exchange->energy[blockIdx.x] = energy;
        }
        grid.sync();
        if (blockIdx.x < s.n)
        {
            load(s.n, s.n, s.fock, f);
            __syncthreads();
            record_residual(s, e, state, x, f, fock, own, scratch);
        }
        else
        {
            contribute(scratch, 0, partial([&](int k) { return k < s.n ? s.exchange->energy[k] : 0.; }));
            __syncthreads();
            if (judge)
            {
                m.energy = total(scratch, 0);
                m.density_delta = largest_change(s);
                measure_energy(m);
                vote_iteration(m, s.checks);
                s.exchange->verdict = m.verdict;
            }
        }
        grid.sync();
        const double mixed = extrapolate(s, state, fock, own, scratch);
        if (team() == 0)
            store(s.n, mixed, s.mixed);
        grid.sync();
        if (external || s.exchange->verdict != Verdict::Continue)
        {
            if (external)
                move_history<true>(s, e, state, own);
            if (judge)
                *s.metrics = m;
            return;
        }
    }
}

// The diagonal of the Fock matrix in the basis of the orbitals. A coupling
// shifts a level by at most its size, and by its square over the gap. Publish
// the levels when this bound is below the roundoff that matters.
__device__ void publish_levels(const IonSystem& s, double* levels, Scratch& scratch)
{
    const int lane = warp::lane();
    float shift = 0.F;
    for (int k = team(); lane < s.n && k < s.n; k += teams)
    {
        const float level = fabsf(scratch.levels[lane]);
        const float deformed = fabsf(static_cast<float>(s.defect[lane * s.n + k])) * level;
        if (k == lane)
        {
            shift += deformed;
            continue;
        }
        const float coupling = fabsf(static_cast<float>(s.coupling[lane * s.n + k])) + deformed;
        const float gap = fabsf(scratch.levels[lane] - scratch.levels[k]);
        shift += 4.F * coupling < gap ? 2.F * coupling * coupling / gap : 2.F * coupling;
    }
    const bool ready = __syncthreads_and(static_cast<int>(shift <= 1.e-11F / teams)) != 0;
    if (!threadIdx.x)
        s.metrics->levels_ready = ready;
    if (threadIdx.x < s.n)
        levels[lane] = s.coupling[lane * s.n + lane];
}

// The gradient is first order in the remaining occupied-virtual residual.
// Relax the orbitals for its contraction only, as the CPU relaxed_projector_.
__global__ void ion_response(IonSystem s, double* relaxed, double* levels)
{
    auto grid = cooperative_groups::this_grid();
    const int lane = warp::lane();
    const Element e = own_element(s.n);
    const int own_index = blockIdx.x * s.n + lane;
    if (s.metrics->verdict != Verdict::Converged)
        return;
    __shared__ FockTerms terms;
    __shared__ Matrix x;
    __shared__ Matrix f;
    __shared__ Scratch scratch;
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
            publish_levels(s, levels, scratch);
        if (basis == Basis::Unresolved)
            break;
        ++steps;
        const double value = project(grid, s, x, scratch);
        const double change = fabs(2. * value - density);
        density = 2. * value;
        const double fock = core + contract(terms, count, x, scratch);
        if (team() == 0)
            store(s.n, fock, s.mixed);
        if (team() == 1)
            publish_change(s, e.active ? change : 0.);
        grid.sync();
        target = s.mixed;
        const double largest = largest_change(s);
        if (!(largest <= previous))
            break;
        contracted = largest <= 1.e-14;
        previous = largest;
    }
    if (team() == 0)
        store(s.n, contracted ? density : accepted, relaxed);
    if (!blockIdx.x && !threadIdx.x)
    {
        s.metrics->rotations = steps;
        s.metrics->rotation_delta = previous;
    }
}
} // namespace

void launch_ion_scf(const IonSystem& system, cudaStream_t stream, cudaGraphConditionalHandle loop,
                    cudaGraphConditionalHandle retry)
{
    auto argument = system;
    void* arguments[] = {&argument, &loop, &retry};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(ion_scf, system.n + 1, teams * width, arguments, 0, stream));
}

void launch_ion_response(const IonSystem& system, double* relaxed, double* levels, cudaStream_t stream)
{
    auto argument = system;
    void* arguments[] = {&argument, &relaxed, &levels};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(ion_response, system.n, teams * width, arguments, 0, stream));
}
} // namespace ATV::cuda::semiempirical::internal
