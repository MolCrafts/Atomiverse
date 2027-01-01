/// @file cpu/scf/internal/exact_jk.cpp
#include "atomiverse/cpu/scf/internal/exact_jk.h"

#include "exact_jk_contraction.h"
#include "rys_pair.h"

#include "ao_transform.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/rys_eri.h"

#include <omp.h>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif
#ifdef __linux__
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace ATV::cpu::scf::internal
{
namespace
{
using exact_jk_detail::contract_j_n;
using exact_jk_detail::contract_k_n;
using exact_jk_detail::pair_index;

double resident_mb()
{
#ifdef __linux__
    std::ifstream status("/proc/self/statm");
    std::size_t total = 0;
    std::size_t resident = 0;
    if (status >> total >> resident)
        return static_cast<double>(resident) * sysconf(_SC_PAGESIZE) / 1e6;
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
        return static_cast<double>(info.resident_size) / 1e6;
#endif
    return 0;
}

// Visit each symmetry-unique AO quartet once. Block-pair order is not AO-pair
// order, so only a diagonal block quartet needs the ab >= cd filter.
// The cache and its complement use opposite selections on the same bounds.
template <typename Consume, typename Select>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the quartet loops of the integral engine
void visit_quartets(const ShellBlockPairList& pairs, int left, Consume&& consume, Select&& select, double omega,
                    const std::vector<RealMatrix>* transforms = nullptr, const std::vector<int>* starts = nullptr,
                    const double* central = nullptr, std::span<const char> stationary = {},
                    std::span<const RysPair> products = {})
{
    const auto& bra = pairs.pairs[left];
    const auto& A = pairs.blocks[bra.si];
    const auto& B = pairs.blocks[bra.sj];
    static thread_local std::vector<double> values;
    static thread_local std::vector<double> transformed;
    for (int right = 0; right <= left; ++right)
    {
        const auto& ket = pairs.pairs[right];
        // erf(ω r)/r ≤ 1/r in Fourier space, so Coulomb Schwarz bounds the
        // attenuated quartets too.
        if (!select(bra, ket))
            continue;
        const auto& C = pairs.blocks[ket.si];
        const auto& D = pairs.blocks[ket.sj];
        std::array<int, 4> dims{A.n_cart, B.n_cart, C.n_cart, D.n_cart};
        std::array<int, 4> offsets{A.ao_start, B.ao_start, C.ao_start, D.ao_start};
        const bool reuse =
            central && stationary[bra.si] && stationary[bra.sj] && stationary[ket.si] && stationary[ket.sj];
        double* block = nullptr;
        if (!reuse)
        {
            values.assign(static_cast<std::size_t>(A.n_cart) * B.n_cart * C.n_cart * D.n_cart, 0.0);
            block = values.data();
            if (!products.empty())
            {
                products[left].accumulate(products[right], block, omega);
            }
            else if (omega > 0)
            {
                native::rys_eri_erf_block(A, B, C, D, omega, block);
            }
            else
            {
                native::eri_block(A, B, C, D, block);
            }
        }
        if (transforms)
        {
            // Transform one shell quartet, never a dense n^4 intermediate.
            // Each axis is a small contraction with the existing basis map.
            if (!reuse && transformed.size() < values.size())
                transformed.resize(values.size());
            double* scratch = transformed.data();
            const int shells[] = {bra.si, bra.sj, ket.si, ket.sj};
            for (int axis = 0; axis < 4; ++axis)
            {
                const auto& T = (*transforms)[shells[axis]];
                offsets[axis] = (*starts)[shells[axis]];
                if (!T.size())
                    continue;
                const int old_dim = dims[axis];
                const int new_dim = static_cast<int>(T.shape()[1]);
                if (reuse)
                {
                    dims[axis] = new_dim;
                    continue;
                }
                int before = 1;
                std::ptrdiff_t after = 1;
                for (int i = 0; i < axis; ++i)
                    before *= dims[i];
                for (int i = axis + 1; i < 4; ++i)
                    after *= dims[i];
                for (int i = 0; i < before; ++i)
                {
                    for (int s = 0; s < new_dim; ++s)
                    {
                        double* row = scratch + (i * new_dim + s) * after;
                        std::fill_n(row, after, 0.0);
                        for (int c = 0; c < old_dim; ++c)
                        {
                            const double weight = T(c, s);
                            if (weight == 0.0)
                                continue;
                            const double* source = block + (i * old_dim + c) * after;
                            for (std::ptrdiff_t j = 0; j < after; ++j)
                                row[j] += weight * source[j];
                        }
                    }
                }
                std::swap(scratch, block);
                dims[axis] = new_dim;
            }
        }
        for (int ia = 0; ia < dims[0]; ++ia)
        {
            const int a = offsets[0] + ia;
            for (int ib = 0; ib < dims[1]; ++ib)
            {
                const int b = offsets[1] + ib;
                if (a < b)
                    continue;
                const auto ab = pair_index(a, b);
                for (int ic = 0; ic < dims[2]; ++ic)
                {
                    const int c = offsets[2] + ic;
                    for (int id = 0; id < dims[3]; ++id)
                    {
                        const int d = offsets[3] + id;
                        if (c < d || (left == right && ab < pair_index(c, d)))
                            continue;
                        const double v = reuse ? central[pair_index(ab, pair_index(c, d))]
                                               : block[((ia * dims[1] + ib) * dims[2] + ic) * dims[3] + id];
                        consume(a, b, c, d, v);
                    }
                }
            }
        }
    }
}

// Inversion about the bounding-box midpoint sends a Gaussian of degree l
// to (-1)^l times its partner. Require an exact involution of the actual
// contracted basis, including any local spherical transformations. The
// O(shells^2) map lets one integral evaluation serve two distinct quartets
// without assuming a symmetry of the density or changing the packed layout.
struct ShellInversion
{
    std::vector<int> ao;
    std::vector<int> pair;

    ShellInversion(const ShellBlockPairList& list, const std::vector<RealMatrix>& transforms,
                   const std::vector<int>& starts)
    {
        const auto& blocks = list.blocks;
        std::array<double, 3> sum{};
        for (int k = 0; k < 3; ++k)
        {
            const auto [lo, hi] = std::ranges::minmax_element(blocks, {}, [k](const auto& b) { return b.center[k]; });
            sum[k] = lo->center[k] + hi->center[k];
        }
        const int count = static_cast<int>(blocks.size());
        std::vector<int> image(count, -1);
        bool moved = false;
        for (int i = 0; i < count; ++i)
        {
            if (image[i] >= 0)
                continue;
            const auto& a = blocks[i];
            for (int j = i; j < count; ++j)
            {
                const auto& b = blocks[j];
                if (image[j] >= 0 || a.l != b.l || list.block_data[i] != list.block_data[j])
                    continue;
                // Check both differences so rounding cannot hide a displacement.
                bool match = true;
                for (int k = 0; k < 3; ++k)
                    match &= sum[k] - a.center[k] == b.center[k] && sum[k] - b.center[k] == a.center[k];
                if (!match || (!transforms.empty() && transforms[i] != transforms[j]))
                    continue;
                image[i] = j;
                image[j] = i;
                moved |= i != j;
                break;
            }
            if (image[i] < 0)
                return;
        }
        if (!moved)
            return;

        ao.resize(list.n_basis);
        for (int i = 0; i < count; ++i)
        {
            const auto start = [&](int j) { return starts.empty() ? blocks[j].ao_start : starts[j]; };
            const int size = starts.empty() ? blocks[i].n_cart : 2 * blocks[i].l + 1;
            std::iota(ao.data() + start(i), ao.data() + start(i) + size, start(image[i]));
        }
        std::vector<int> index(blocks.size() * (blocks.size() + 1) / 2, -1);
        for (int i = 0; i < static_cast<int>(list.pairs.size()); ++i)
        {
            const auto& p = list.pairs[i];
            index[pair_index(p.si, p.sj)] = i;
        }
        pair.reserve(list.pairs.size());
        for (const auto& p : list.pairs)
            pair.push_back(index[pair_index(image[p.si], image[p.sj])]);
    }

    void fill_row(const ShellBlockPairList& list, int left, const auto& missing, double omega,
                  const std::vector<RealMatrix>& transforms, const std::vector<int>& starts,
                  const RysProducts& workspace, double* values) const
    {
        // The lower packed shell quartet owns both writes. A missing
        // image or a different screening decision leaves a singleton.
        int sign = 0;
        const auto select = [&](const ShellBlockPair& bra, const ShellBlockPair& ket) {
            if (!missing(bra, ket))
                return false;
            sign = 0;
            const int right = static_cast<int>(&ket - list.pairs.data());
            const int x = pair[left];
            const int y = pair[right];
            if (x < 0 || y < 0 || !missing(list.pairs[x], list.pairs[y]))
                return true;
            const auto here = pair_index(left, right);
            const auto there = pair_index(x, y);
            if (here < there)
            {
                const auto& b = list.blocks;
                const int degree = b[bra.si].l + b[bra.sj].l + b[ket.si].l + b[ket.sj].l;
                sign = degree % 2 ? -1 : 1;
            }
            return here <= there;
        };
        const auto store = [&](int a, int b, int c, int d, double v) {
            values[pair_index(pair_index(a, b), pair_index(c, d))] = v;
            if (sign)
            {
                values[pair_index(pair_index(ao[a], ao[b]), pair_index(ao[c], ao[d]))] = sign * v;
            }
        };
        visit_quartets(list, left, store, select, omega, transforms.empty() ? nullptr : &transforms,
                       starts.empty() ? nullptr : &starts, nullptr, {}, workspace.pairs);
    }
};

// Compile-time density counts for the common cases (RHF/KS: 1, UHF: 2,
// GHF: 4 exchange blocks), runtime loop otherwise.
inline void contract_j(int n, int m, const double* p, double* j, int a, int b, int c, int d, double v)
{
    switch (m)
    {
    case 1: {
        contract_j_n<1>(n, m, p, j, a, b, c, d, v);
        return;
    }
    case 2: {
        contract_j_n<2>(n, m, p, j, a, b, c, d, v);
        return;
    }
    default: {
        contract_j_n<0>(n, m, p, j, a, b, c, d, v);
        return;
    }
    }
}

inline void contract_k(int n, int m, const double* p, double* k, const double* scale, int a, int b, int c, int d,
                       double v)
{
    switch (m)
    {
    case 1: {
        contract_k_n<1>(n, m, p, k, scale, a, b, c, d, v);
        return;
    }
    case 2: {
        contract_k_n<2>(n, m, p, k, scale, a, b, c, d, v);
        return;
    }
    case 4: {
        contract_k_n<4>(n, m, p, k, scale, a, b, c, d, v);
        return;
    }
    default: {
        contract_k_n<0>(n, m, p, k, scale, a, b, c, d, v);
        return;
    }
    }
}

/// Unique elements of a dense (ab|cd) into the packed eightfold layout.
void compress_eri(const xt::xtensor<double, 4>& eri, int n, double* values)
{
#pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < n; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            const auto ab = pair_index(a, b);
            for (int c = 0; c <= a; ++c)
            {
                for (int d = 0; d <= c; ++d)
                {
                    const auto cd = pair_index(c, d);
                    if (cd <= ab)
                        values[pair_index(ab, cd)] = eri(a, b, c, d);
                }
            }
        }
    }
}

#ifdef ATV_HAS_MPI
void sum_over_ranks(double* values, std::size_t size)
{
    // Only the calling thread enters MPI; OpenMP regions have
    // completed. Chunk counts to stay within the portable MPI
    // int-count interface.
    for (std::size_t offset = 0; offset < size;)
    {
        const int count =
            static_cast<int>(std::min(size - offset, static_cast<std::size_t>(std::numeric_limits<int>::max())));
        MPI_Allreduce(MPI_IN_PLACE, values + offset, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        offset += count;
    }
}
#endif

/// Contract every stored integral, one canonical AO-pair row at a time.
void contract_packed_rows(int n, int rank, int ranks, const double* eri, int mj, int mk, const double* pj,
                          const double* pk, const double* sk, std::vector<std::vector<double>>& js,
                          std::vector<std::vector<double>>& ks)
{
    const std::size_t nn = static_cast<std::size_t>(n) * n;
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        js[tid].assign(nn * mj, 0.0);
        ks[tid].assign(nn * mk, 0.0);
        double* jt = js[tid].data();
        double* kt = ks[tid].data();
        const auto consume = [=](int a, int b, int c, int d, double v) {
            if (v == 0.0)
                return;
            if (mj)
                contract_j(n, mj, pj, jt, a, b, c, d, v);
            if (mk)
                contract_k(n, mk, pk, kt, sk, a, b, c, d, v);
        };

        // Schedule canonical AO-pair rows in small dynamic chunks, keeping
        // heavy rows balanced across threads.
#pragma omp for schedule(dynamic, 4)
        for (std::int64_t ab = rank; ab < static_cast<std::int64_t>(n) * (n + 1) / 2; ab += ranks)
        {
            const int a = static_cast<int>((std::sqrt(8.0 * ab + 1) - 1) / 2);
            const int b = static_cast<int>(ab - static_cast<std::int64_t>(a) * (a + 1) / 2);
            const double* row = eri + ab * (ab + 1) / 2;
            std::size_t cd = 0;
            for (int c = 0; c <= a; ++c)
            {
                for (int d = 0; d <= (c == a ? b : c); ++d, ++cd)
                    consume(a, b, c, d, row[cd]);
            }
        }
    }
}

} // namespace

void ExactJK::prepare(const IntegralView& ints, double memory_mb, bool mpi, double omega, double threshold,
                      bool reserve_lr_cache, Budget budget)
{
    if (!std::isfinite(threshold) || threshold < 0)
        throw std::invalid_argument("Schwarz cutoff must be finite and nonnegative");
    if (!std::isfinite(memory_mb) || memory_mb < 0)
        throw std::invalid_argument("max_memory_mb must be finite and nonnegative");
    if (!std::isfinite(omega) || omega < 0)
        throw std::invalid_argument("ExactJK: range-separation omega must be finite and >= 0");
    const auto start = LogClock::now();
    history_.clear();
    step_requests_.clear();
    omega_ = omega;
    rank_ = 0;
    ranks_ = 1;
    if (mpi)
    {
#ifdef ATV_HAS_MPI
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        if (initialized)
            MPI_Finalized(&finalized);
        if (!initialized || finalized)
            throw std::runtime_error("HF mpi=true requires an active MPI runtime on every rank");
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &ranks_);
#else
        throw std::runtime_error("HF mpi=true requires ATV_USE_MPI=ON");
#endif
    }
    // Scratch belongs to this geometry; release it on a cached/direct switch.
    block_ao_.clear();
    shell_block_.clear();
    density_offsets_.clear();
    pair_buckets_.clear();
    workers_.clear();
    partial_j_.clear();
    partial_k_.clear();
    cartesian_.clear();
    transform_work_ = {};
    cartesian_output_ = {};
    std::vector<double>().swap(packed_j_);
    std::vector<double>().swap(packed_k_);
    std::vector<double>().swap(direct_j_);
    std::vector<double>().swap(direct_k_);
    shell_dj_.clear();
    shell_dk_.clear();
    block_dj_.clear();
    block_dk_.clear();
    direct_tasks_.clear();
    direct_cache_bytes_ = 0;
    std::vector<QuartetRow>().swap(quartet_rows_);
    std::vector<unsigned char>().swap(quartet_ready_);
    // Release the previous geometry before deciding/allocating the next cache.
    eri_.reset();
    eri_count_ = 0;
    direct_products_.reset();
    screened_ = {};
    pairs_ = {};
    c2s_ = {};
    // Explicit dense inputs come from periodic/post-HF callers and synthetic unit fixtures.
    // Compress them.
    const bool dense = ints.ERI.size() != 0 && ints.shells.empty();
    n_ = ints.n_basis;
    if (n_ <= 0)
        throw std::invalid_argument("ExactJK requires a nonempty AO basis");
    if (dense && omega_ > 0)
        throw std::invalid_argument("ExactJK: erf-attenuated exchange needs shells, not dense ERIs");
    if (budget == Budget::direct_rows && ints.ERI.size())
        throw std::invalid_argument("Direct row storage requires shells without stored ERIs");
    const bool from_dense = ints.ERI.size() != 0 && omega_ == 0;
    const auto n = static_cast<std::size_t>(n_);
    const auto np = n * (n + 1) / 2;
    if (np > std::numeric_limits<std::size_t>::max() / (np + 1))
        throw std::overflow_error("ExactJK s8 size overflow");
    const auto count = np * (np + 1) / 2;
    if (!from_dense)
    {
        if (ints.shells.empty())
            throw std::invalid_argument("ExactJK requires shells or ERIs");
        pairs_ = ShellBlockPairList(ints, threshold, omega_);
    }
    // Admission: nbf**4 / 1e6 + current memory < 0.95 * budget, in MB. Use
    // actual s8 bytes as well, since n**4 underestimates tiny s8 arrays.
    const double estimate = std::max(std::pow(static_cast<double>(n), 4), static_cast<double>(count) * sizeof(double));
    int cache =
        static_cast<int>(budget == Budget::process && (from_dense || estimate / 1e6 + resident_mb() < .95 * memory_mb));
#ifdef ATV_HAS_MPI
    if (ranks_ > 1)
        MPI_Allreduce(MPI_IN_PLACE, &cache, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (cache)
    {
        // Screened quartets must read as zero. Let calloc supply zero
        // pages lazily instead of touching the entire S8 cache serially.
        static_assert(std::numeric_limits<double>::is_iec559);
        // NOLINTNEXTLINE(cppcoreguidelines-no-malloc,cppcoreguidelines-owning-memory): lazy zero pages, see above
        std::unique_ptr<double[], decltype(&std::free)> values(static_cast<double*>(std::calloc(count, sizeof(double))),
                                                               &std::free);
        if (!values)
            throw std::bad_alloc{};
        if (from_dense)
        {
            compress_eri(ints.ERI, n_, values.get());
            screened_.prepare(pairs_, n_);
        }
        else
        {
            fill_cache(ints, 0., values.get());
        }
        eri_ = std::move(values);
        eri_count_ = count;
    }
    else
    {
        n_ = ints.n_ao_cart();
        if (ints.spherical())
            c2s_ = ints.c2s;
        const double available = (budget == Budget::direct_rows ? memory_mb : .95 * memory_mb - resident_mb()) * 1e6;
        prepare_direct(reserve_lr_cache ? .5 * available : available);
    }
    ATV_INFO("[exact_jk] cache_bytes={} build_ms={:.3f} mpi_ranks={} omega={}", cache_bytes(), elapsed_ms(start),
             ranks_, omega_);
}

ExactJK::ExactJK(const IntegralView& ints, const ExactJK& source, double threshold)
{
    if (!source.coulomb_cache_screening_bound() || source.pairs_.blocks.empty() || source.n_ != ints.n_basis ||
        ints.shells.empty() || !(threshold >= 0 && threshold < source.pairs_.threshold))
    {
        throw std::invalid_argument("ExactJK: expected a screened Coulomb "
                                    "cache and a smaller nonnegative threshold");
    }
    n_ = source.n_;
    pairs_ = ShellBlockPairList(ints, threshold);
    eri_count_ = source.eri_count_;
    auto values = std::make_shared_for_overwrite<double[]>(eri_count_);
    std::copy_n(source.eri_.get(), eri_count_, values.get());
    fill_cache(ints, source.pairs_.threshold, values.get());
    eri_ = std::move(values);
}

void ExactJK::fill_cache(const IntegralView& ints, double previous_threshold, double* values)
{
    std::vector<RealMatrix> transforms;
    std::vector<int> starts;
    if (ints.spherical())
    {
        int offset = 0;
        for (const auto& block : pairs_.blocks)
        {
            const int ns = 2 * block.l + 1;
            RealMatrix T = xt::zeros<double>({block.n_cart, ns});
            for (int i = 0; i < block.n_cart; ++i)
            {
                for (int j = 0; j < ns; ++j)
                    T(i, j) = ints.c2s(block.ao_start + i, offset + j);
            }
            // The normalized s and p maps are identities. Check the actual
            // map once so custom rotations still take the full transform.
            bool identity = block.n_cart == ns;
            for (int i = 0; identity && i < ns; ++i)
            {
                for (int j = 0; j < ns; ++j)
                    identity &= T(i, j) == static_cast<double>(i == j);
            }
            if (identity)
            {
                transforms.emplace_back();
            }
            else
            {
                transforms.push_back(std::move(T));
            }
            starts.push_back(offset);
            offset += ns;
        }
    }
    // A fixed-basis displacement leaves quartets of four stationary
    // shells unchanged. Reuse them in working AO order after screening.
    const auto* ref = ints.central_jk;
    std::vector<char> stationary;
    if (ref && ref->cached() && ref->omega_ == omega_ && ref->n_ == n_ && ref->pairs_.threshold == pairs_.threshold &&
        ref->pairs_.blocks.size() == pairs_.blocks.size())
    {
        for (std::size_t i = 0; i < pairs_.blocks.size(); ++i)
        {
            const auto& block = pairs_.blocks[i];
            const auto& old = ref->pairs_.blocks[i];
            stationary.push_back(static_cast<char>(std::equal(block.center, block.center + 3, old.center)));
        }
    }
    // The previous list retained a pair only above its cutoff. A quartet
    // of retained pairs was computed at or above the product cutoff.
    const auto missing = [this, previous_threshold](const ShellBlockPair& bra, const ShellBlockPair& ket) {
        if (bra.schwarz * ket.schwarz < pairs_.threshold)
            return false;
        if (previous_threshold > 0 && bra.schwarz > previous_threshold && ket.schwarz > previous_threshold &&
            bra.schwarz * ket.schwarz >= previous_threshold)
            return false;
        return true;
    };
    const RysProducts workspace(pairs_, omega_);
    const ShellInversion inversion(pairs_, transforms, starts);
#pragma omp parallel for schedule(dynamic)
    for (int left = 0; left < static_cast<int>(pairs_.pairs.size()); ++left)
    {
        if (!inversion.pair.empty() && stationary.empty())
        {
            inversion.fill_row(pairs_, left, missing, omega_, transforms, starts, workspace, values);
            continue;
        }
        visit_quartets(
            pairs_, left,
            [&](int a, int b, int c, int d, double v) { values[pair_index(pair_index(a, b), pair_index(c, d))] = v; },
            missing, omega_, transforms.empty() ? nullptr : &transforms, transforms.empty() ? nullptr : &starts,
            stationary.empty() ? nullptr : ref->eri_.get(), stationary, workspace.pairs);
    }
    screened_.prepare(pairs_, n_);
}

std::optional<double> ExactJK::coulomb_cache_screening_bound() const
{
    if (!cached() || omega_ != 0.0)
        return std::nullopt;
    if (pairs_.blocks.empty())
        return 0.0; // Cache filled from a supplied dense tensor.
    // Whole pairs are discarded at Q <= threshold. For retained pairs the
    // quartet test drops Q_bra * Q_ket < threshold.
    double max_schwarz = std::max(1.0, pairs_.threshold);
    for (const auto& pair : pairs_.pairs)
        max_schwarz = std::max(max_schwarz, pair.schwarz);
    return pairs_.threshold * max_schwarz;
}

bool ExactJK::expand_unscreened_coulomb(xt::xtensor<double, 3>& eri, bool spherical) const
{
    if (!cached() || omega_ != 0)
        return false;
    const auto blocks = pairs_.blocks.size();
    const bool complete =
        pairs_.pairs.size() == blocks * (blocks + 1) / 2 && std::ranges::all_of(pairs_.pairs, [&](const auto& pair) {
            return pair.schwarz * pair.schwarz >= pairs_.threshold;
        });
    // Omitted spherical quartets need the original shell transforms.
    if (!complete && spherical)
        return false;
    const auto n = static_cast<std::size_t>(n_);
    const auto pairs = n * (n + 1) / 2;
    eri.resize({n, n, pairs});
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n_; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            auto* row = &eri(i, j, 0);
            const auto ab = pair_index(i, j);
            std::copy_n(eri_.get() + pair_index(ab, 0), ab + 1, row);
            for (auto cd = ab + 1; cd < pairs; ++cd)
                row[cd] = eri_.get()[pair_index(cd, ab)];
            if (i != j)
                std::copy_n(row, pairs, &eri(j, i, 0));
        }
    }
    if (complete)
        return true;

    // Reconstruct the canonical list, marking absent pairs with zero. The
    // cache owns the primitive data referenced by these shell descriptors.
    ShellBlockPairList all;
    all.blocks = pairs_.blocks;
    all.pairs.resize(blocks * (blocks + 1) / 2);
    for (int i = 0; i < static_cast<int>(blocks); ++i)
    {
        for (int j = 0; j <= i; ++j)
            all.pairs[pair_index(i, j)] = {i, j, 0};
    }
    for (const auto& pair : pairs_.pairs)
        all.pairs[pair_index(pair.si, pair.sj)] = pair;
    // The cache already supplied zeros for absent pairs. The Gaussian
    // product exponent ab/(a+b) increases in both arguments. If even the
    // most diffuse product underflows, every quartet with this pair is
    // zero. Test once per missing pair before the quadratic quartet walk.
    std::erase_if(all.pairs, [&](const ShellBlockPair& pair) {
        if (pair.schwarz != 0.)
            return false;
        const auto& a = all.blocks[pair.si];
        const auto& b = all.blocks[pair.sj];
        const double alpha = *std::min_element(a.alpha, a.alpha + a.n_prim);
        const double beta = *std::min_element(b.alpha, b.alpha + b.n_prim);
        double r2 = 0.;
        for (int d = 0; d < 3; ++d)
        {
            const double dx = a.center[d] - b.center[d];
            r2 += dx * dx;
        }
        return std::exp(-alpha * beta / (alpha + beta) * r2) == 0.;
    });
    const auto omitted = [&](const ShellBlockPair& a, const ShellBlockPair& b) {
        return a.schwarz == 0 || b.schwarz == 0 || a.schwarz * b.schwarz < pairs_.threshold;
    };
#pragma omp parallel for schedule(dynamic)
    for (int left = 0; left < static_cast<int>(all.pairs.size()); ++left)
    {
        visit_quartets(
            all, left,
            [&](int a, int b, int c, int d, double value) {
                const auto ab = pair_index(a, b);
                const auto cd = pair_index(c, d);
                eri(a, b, cd) = eri(b, a, cd) = value;
                eri(c, d, ab) = eri(d, c, ab) = value;
            },
            omitted, 0);
    }
    return true;
}

std::optional<double> ExactJK::coulomb_cache_frobenius_bound() const
{
    if (!cached() || omega_ != 0.0)
        return std::nullopt;
    if (pairs_.blocks.empty())
        return 0.0;

    // Count ordered Cartesian pairs. A missing pair has Q <= threshold.
    // For retained pairs only products below threshold were discarded.
    const double threshold = pairs_.threshold;
    double missing = static_cast<double>(pairs_.n_basis) * pairs_.n_basis;
    double retained_norm2 = 0;
    std::vector<std::pair<double, double>> weights;
    weights.reserve(pairs_.pairs.size());
    for (const auto& p : pairs_.pairs)
    {
        const double count = pairs_.blocks[p.si].n_cart * pairs_.blocks[p.sj].n_cart * (p.si == p.sj ? 1 : 2);
        missing -= count;
        const double weight = count * p.schwarz * p.schwarz;
        retained_norm2 += weight;
        weights.emplace_back(p.schwarz, weight);
    }
    const double dropped = missing * threshold * threshold;
    double sum = dropped * (2 * retained_norm2 + dropped);
    // Descending bra bounds make the discarded ket prefix grow monotonically.
    std::ranges::sort(weights);
    std::size_t end = 0;
    double prefix = 0;
    for (auto bra = weights.rbegin(); bra != weights.rend(); ++bra)
    {
        while (end < weights.size() && bra->first * weights[end].first < threshold)
            prefix += weights[end++].second;
        sum += bra->second * prefix;
    }
    return std::sqrt(sum);
}

void ExactJK::unpack_coulomb_cache_row(std::size_t pair, double* ao) const
{
    const auto n = static_cast<std::size_t>(n_);
    // A screened-out bra has no stored quartets. Clear the reused AO
    // buffer without gathering zeros from the packed pair triangle.
    if (!screened_.bounds.empty() && screened_.bounds[pair] == 0.)
    {
        std::fill_n(ao, n * n, 0.);
        return;
    }
    const double* const eri = eri_.get();
    std::size_t other = 0;
    for (std::size_t a = 0; a < n; ++a)
    {
        for (std::size_t b = 0; b <= a; ++b, ++other)
        {
            const double value = eri[pair_index(pair, other)];
            ao[a * n + b] = value;
            ao[b * n + a] = value;
        }
    }
}

ExactJK::CoulombStep::CoulombStep(const IntegralView& ints, double memory_mb, double threshold)
{
    engine_.prepare(ints, memory_mb, false, 0., threshold);
    engine_.reserve_contraction(1, 0);
    const auto nao = static_cast<std::size_t>(ints.n_basis);
    j_.resize({nao, nao});
    if (engine_.cached())
        return;

    j_.fill(0.);
    previous_.resize(j_.shape());
    previous_.fill(0.);
    delta_.resize(j_.shape());
    increment_.resize(j_.shape());
    RysProducts::reserve_scratch(engine_.pairs_);
}

const RealMatrix& ExactJK::CoulombStep::step(const RealMatrix& density)
{
    if (density.shape() != j_.shape())
        throw std::invalid_argument("Coulomb density dimension mismatch");
    if (engine_.cached())
    {
        const JKRequest request{&density, &j_, nullptr};
        engine_.compute({&request, 1});
        return j_;
    }

    for (std::size_t i = 0; i < density.size(); ++i)
        delta_.data()[i] = density.data()[i] - previous_.data()[i];
    const JKRequest request{&delta_, &increment_, nullptr};
    engine_.compute({&request, 1});
    std::copy_n(density.data(), density.size(), previous_.data());
    for (std::size_t i = 0; i < j_.size(); ++i)
        j_.data()[i] += increment_.data()[i];
    return j_;
}

void ExactJK::reserve_contraction(std::size_t nj, std::size_t nk)
{
    if (!prepared())
        throw std::logic_error("ExactJK::reserve_contraction before prepare");
    const auto n = static_cast<std::size_t>(n_);
    pj_.reserve(nj);
    pk_.reserve(nk);
    scales_.reserve(nk);
    packed_j_.reserve(n * n * nj);
    packed_k_.reserve(n * n * nk);
    if (cached())
    {
        const auto reserve = [](auto& parts, std::size_t size) {
            parts.resize(omp_get_max_threads());
            for (auto& part : parts)
                part.reserve(size);
        };
        reserve(partial_j_, n * n * nj);
        reserve(partial_k_, n * n * nk);
        return;
    }
    const auto ns = pairs_.blocks.size();
    const auto nb = block_ao_.size() - 1;
    shell_dj_.reserve(ns * ns);
    shell_dk_.reserve(ns * ns);
    block_dj_.reserve(nb * nb);
    block_dk_.reserve(nb * nb);
    direct_j_.reserve(n * n * nj);
    direct_k_.reserve(n * n * nk);
    configure_workers(static_cast<int>(nj), static_cast<int>(nk));
    if (c2s_.size())
    {
        cartesian_.resize(nj + nk);
        for (auto& matrix : cartesian_)
            matrix.resize({n, n});
        transform_work_.resize({c2s_.shape()[1], n});
        cartesian_output_.resize({n, n});
    }
}

void ExactJK::compute(std::span<const JKRequest> requests, Profile* profile) const
{
    if (profile)
        *profile = {};
    const auto start = LogClock::now();
    if (n_ <= 0)
        throw std::logic_error("ExactJK::compute before prepare");
    const std::size_t nao = c2s_.size() ? c2s_.shape()[1] : n_;
    pj_.clear();
    pk_.clear();
    scales_.clear();
    if (c2s_.size() && cartesian_.size() < requests.size())
        cartesian_.resize(requests.size());
    for (std::size_t r = 0; r < requests.size(); ++r)
    {
        const JKRequest& q = requests[r];
        if (!q.P)
            throw std::invalid_argument("ExactJK request without density");
        if (q.P->shape()[0] != nao || q.P->shape()[1] != nao)
            throw std::invalid_argument("ExactJK density dimension mismatch");
        if (c2s_.size())
            transform_ao_matrix(*q.P, c2s_, transform_work_, cartesian_[r]);
        const auto* p = c2s_.size() ? cartesian_[r].data() : q.P->data();
        if (q.J)
            pj_.push_back(p);
        if (q.K)
        {
            pk_.push_back(p);
            scales_.push_back(q.k_scale);
        }
    }
    if (profile)
        profile->density_s = elapsed_ms(start) * .001;
    if (!cached())
    {
        compute_direct(requests, profile);
        return;
    }
    const int nt = omp_get_max_threads();
    const std::size_t nn = static_cast<std::size_t>(n_) * n_;
    const auto pack = [nn, nt](const auto& densities, auto& packed, auto& parts) {
        const auto m = densities.size();
        packed.resize(nn * m);
        for (std::size_t t = 0; t < m; ++t)
        {
            for (std::size_t i = 0; i < nn; ++i)
                packed[i * m + t] = densities[t][i];
        }
        // Only participating workers fill a partial. A smaller team must
        // never reduce a previous call's contributions.
        parts.resize(nt);
        for (auto& part : parts)
            part.clear();
    };
    pack(pj_, packed_j_, partial_j_);
    pack(pk_, packed_k_, partial_k_);
    const int mj = static_cast<int>(pj_.size());
    const int mk = static_cast<int>(pk_.size());
    const auto* dj = packed_j_.data();
    const auto* dk = packed_k_.data();
    const auto* scale = scales_.data();
    const std::span<const double> eri{eri_.get(), eri_count_};
    // Both cached workers and all exchange panels share one folded Coulomb density.
    if (mj == 1 && mk > 0)
    {
        auto& p = screened_.p;
        std::size_t index = 0;
        for (int a = 0; a < n_; ++a)
        {
            for (int b = 0; b < a; ++b, ++index)
                p[index] = dj[a + b * n_] + dj[b + a * n_];
            p[index++] = dj[a + a * n_];
        }
    }
    if (!screened_.contract(n_, rank_, ranks_, eri, mj, mk, dj, dk, scale, partial_j_, partial_k_) &&
        !exact_jk_detail::try_contract_dense_cache(n_, rank_, ranks_, eri, screened_.bounds, mj, mk, screened_.p, dk,
                                                   scale, partial_j_, partial_k_))
    {
        contract_packed_rows(n_, rank_, ranks_, eri.data(), mj, mk, dj, dk, scale, partial_j_, partial_k_);
    }
    // Cached integrals are already in the working AO basis.
    const auto emit = [&](const auto& parts, int m, int t, RealMatrix& out) {
        out.resize({nao, nao});
        out.fill(0.);
        for (const auto& part : parts)
        {
            if (part.empty())
                continue;
            for (std::size_t i = 0; i < nn; ++i)
                out.data()[i] += part[i * m + t];
        }
#ifdef ATV_HAS_MPI
        if (ranks_ > 1)
            sum_over_ranks(out.data(), nn);
#endif
    };
    int j = 0;
    int k = 0;
    for (const auto& q : requests)
    {
        if (q.J)
            emit(partial_j_, mj, j++, *q.J);
        if (q.K)
            emit(partial_k_, mk, k++, *q.K);
    }
    ATV_DEBUG("[exact_jk] jk_ms={:.3f} densities={}", elapsed_ms(start), requests.size());
}

void ExactJK::compute(const RealMatrix& P, RealMatrix& J, RealMatrix& K) const
{
    const JKRequest request{&P, &J, &K};
    compute(std::span<const JKRequest>(&request, 1));
}

void ExactJK::step(std::span<const JKRequest> requests) const
{
    for (std::size_t r = 0; r < requests.size(); ++r)
    {
        if (!requests[r].P)
            throw std::invalid_argument("ExactJK request without density");
        if (requests[r].channel < 0)
            throw std::invalid_argument("ExactJK channel must be nonnegative");
        for (std::size_t q = 0; q < r; ++q)
        {
            if (requests[q].channel == requests[r].channel)
                throw std::invalid_argument("ExactJK requests of one step need distinct channels");
        }
    }
    if (cached())
    {
        compute(requests);
        return;
    }
    // A channel's history is reusable only for the same J/K/scale shape.
    const auto usable = [&](const JKRequest& q) {
        if (static_cast<std::size_t>(q.channel) >= history_.size())
            return false;
        const History& h = history_[q.channel];
        return h.valid && (h.J.size() > 0) == (q.J != nullptr) && (h.K.size() > 0) == (q.K != nullptr) &&
               (!q.K || h.k_scale == q.k_scale) && h.P.shape() == q.P->shape();
    };
    auto& work = step_requests_;
    work.assign(requests.begin(), requests.end());
    for (std::size_t r = 0; r < requests.size(); ++r)
    {
        if (usable(requests[r]))
        {
            auto& h = history_[requests[r].channel];
            h.delta.assign(*requests[r].P - h.P);
            work[r].P = &h.delta;
        }
    }
    compute(work);
    for (const auto& q : requests)
    {
        if (static_cast<std::size_t>(q.channel) >= history_.size())
            history_.resize(q.channel + 1);
        History& h = history_[q.channel];
        if (usable(q))
        {
            if (q.J)
                q.J->plus_assign(h.J);
            if (q.K)
                q.K->plus_assign(h.K);
        }
        h.P.assign(*q.P);
        const RealMatrix empty;
        h.J.assign(q.J ? *q.J : empty);
        h.K.assign(q.K ? *q.K : empty);
        h.k_scale = q.k_scale;
        h.valid = true;
    }
}

void ExactJK::step(const RealMatrix& P, RealMatrix& J, RealMatrix& K, int channel) const
{
    const JKRequest request{&P, &J, &K, 1.0, channel};
    step(std::span<const JKRequest>(&request, 1));
}
} // namespace ATV::cpu::scf::internal
