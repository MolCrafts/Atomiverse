// Screened block scheduling, reordered shell densities and bounded output
// accumulation and write-back. Outputs are column-major; the bounds are
// conservative maxima at both block and shell level; channels are interleaved
// in 16 bounded 32-AO tiles. Value integrals, Rys roots and attenuation remain
// in the existing evaluator.
#include "ao_transform.h"
#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "exact_jk_contraction.h"
#include "rys_pair.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <type_traits>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::scf::internal
{
namespace
{
// Keep a bounded queue of screened bucket pairs even for dense geometries.
constexpr std::size_t panel_size = 256;
constexpr int ao_block_size = 32, tile_limit = 16;
template <class T>
struct MatrixView
{
    T* data;
    int stride;
    [[nodiscard]] T* at(int i, int j, int m) const { return data + (i * stride + j) * m; }
};
using TileView = MatrixView<double>;
using DensityView = MatrixView<const double>;
constexpr std::array<std::array<int, 2>, 2> j_orientations{{{0, 1}, {2, 3}}};
constexpr std::array<std::array<int, 2>, 8> k_orientations{
    {{0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 0}, {2, 1}, {3, 0}, {3, 1}}};

// The source digests a whole shell block, with symmetry decisions outside
// the AO loops. Equal shells already contain both AO orientations; equal
// shell pairs already contain their pair exchange. No density symmetry is
// assumed, and every K transpose has its own density orientation.
template <int MJ, int MK, bool AB, bool CD, bool Mirror, bool Symmetric, int Width = 0>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a kernel over one shell quartet
void digest(const double* eri, const std::array<int, 4>& dim, const TileView (&j)[4][4], const TileView (&k)[4][4],
            const DensityView (&pj)[4][4], const DensityView (&pk)[4][4], int mj, int mk, double* coulomb)
{
    const int width = Width ? Width : dim[3];
    if constexpr (MJ >= 0)
        mj = MJ;
    if constexpr (MK >= 0)
        mk = MK;
    // Finish a J shell tile before touching its output. The common single-J
    // request keeps the bra sum in a register and the ket sums in reusable,
    // shell-sized owner scratch.
    if constexpr (MJ == 1 && Mirror)
        std::fill_n(coulomb, dim[2] * width, 0.);
    std::size_t index = 0;
    for (int a = 0; a < dim[0]; ++a)
    {
        for (int b = 0; b < dim[1]; ++b)
        {
            double sum_ab = 0.;
            double density_ab = 0.;
            if constexpr (MJ == 1 && Mirror)
                density_ab = *pj[0][1].at(a, b, 1);
            for (int c = 0; c < dim[2]; ++c)
            {
                // nrs8_li_s1kj keeps four exchange contractions in registers
                // across the contiguous integral index. Preserve the source's
                // separate density orientations for nonsymmetric requests.
                constexpr bool reduce_k = MK > 0 && AB && CD && Mirror;
                double sum_k[4][MK > 0 ? MK : 1]{};
                double* fixed_k[4];
                const double* fixed_p[4];
                if constexpr (reduce_k)
                {
                    fixed_k[0] = k[0][2].at(a, c, MK);
                    fixed_k[1] = k[1][2].at(b, c, MK);
                    if constexpr (!Symmetric)
                    {
                        fixed_k[2] = k[2][0].at(c, a, MK);
                        fixed_k[3] = k[2][1].at(c, b, MK);
                    }
                    fixed_p[0] = pk[1][2].at(b, c, MK);
                    fixed_p[1] = pk[0][2].at(a, c, MK);
                    if constexpr (!Symmetric)
                    {
                        fixed_p[2] = pk[2][1].at(c, b, MK);
                        fixed_p[3] = pk[2][0].at(c, a, MK);
                    }
                }
                for (int d = 0; d < width; ++d)
                {
                    const double v = eri[index++];
                    if constexpr (MJ == 1)
                    {
                        sum_ab += v * *pj[2][3].at(c, d, 1);
                        if constexpr (Mirror)
                            coulomb[c * width + d] += v * density_ab;
                    }
                    else if (mj)
                    {
                        const auto* pcd = pj[2][3].at(c, d, mj);
                        auto* jab = j[0][1].at(a, b, mj);
                        for (int t = 0; t < mj; ++t)
                            jab[t] += v * pcd[t];
                        if constexpr (Mirror)
                        {
                            const auto* pab = pj[0][1].at(a, b, mj);
                            auto* jcd = j[2][3].at(c, d, mj);
                            for (int t = 0; t < mj; ++t)
                                jcd[t] += v * pab[t];
                        }
                    }
                    if constexpr (reduce_k)
                    {
                        const double* dynamic_p[] = {pk[1][3].at(b, d, MK), pk[0][3].at(a, d, MK),
                                                     Symmetric ? nullptr : pk[3][1].at(d, b, MK),
                                                     Symmetric ? nullptr : pk[3][0].at(d, a, MK)};
                        double* dynamic_k[] = {k[0][3].at(a, d, MK), k[1][3].at(b, d, MK),
                                               Symmetric ? nullptr : k[3][0].at(d, a, MK),
                                               Symmetric ? nullptr : k[3][1].at(d, b, MK)};
                        for (int t = 0; t < MK; ++t)
                        {
                            for (int x = 0; x < (Symmetric ? 2 : 4); ++x)
                            {
                                sum_k[x][t] += v * dynamic_p[x][t];
                                dynamic_k[x][t] += v * fixed_p[x][t];
                            }
                        }
                    }
                    else if (mk)
                    {
                        const auto add = [&](int x, int y, int r, int s, int i, int q, int h, int l) {
                            auto* output = k[x][r].at(i, h, mk);
                            const auto* input = pk[y][s].at(q, l, mk);
                            for (int t = 0; t < mk; ++t)
                                output[t] += (Symmetric && !Mirror ? .5 : 1.) * v * input[t];
                        };
                        add(0, 1, 2, 3, a, b, c, d);
                        if constexpr (AB)
                            add(1, 0, 2, 3, b, a, c, d);
                        if constexpr (CD)
                            add(0, 1, 3, 2, a, b, d, c);
                        if constexpr (AB && CD)
                            add(1, 0, 3, 2, b, a, d, c);
                        if constexpr (Mirror && !Symmetric)
                        {
                            add(2, 3, 0, 1, c, d, a, b);
                            if constexpr (CD)
                                add(3, 2, 0, 1, d, c, a, b);
                            if constexpr (AB)
                                add(2, 3, 1, 0, c, d, b, a);
                            if constexpr (AB && CD)
                                add(3, 2, 1, 0, d, c, b, a);
                        }
                    }
                }
                if constexpr (reduce_k)
                {
                    for (int x = 0; x < (Symmetric ? 2 : 4); ++x)
                    {
                        for (int t = 0; t < MK; ++t)
                            fixed_k[x][t] += sum_k[x][t];
                    }
                }
            }
            if constexpr (MJ == 1)
            {
                *j[0][1].at(a, b, 1) += sum_ab;
            }
        }
    }
    if constexpr (MJ == 1 && Mirror)
    {
        for (int c = 0; c < dim[2]; ++c)
        {
            for (int d = 0; d < width; ++d)
            {
                *j[2][3].at(c, d, 1) += coulomb[c * width + d];
            }
        }
    }
}
template <int MJ, int MK, bool Symmetric = false>
void digest_shell(const double* eri, const std::array<int, 4>& dim, const std::array<int, 4>& sh,
                  const TileView (&j)[4][4], const TileView (&k)[4][4], const DensityView (&pj)[4][4],
                  const DensityView (&pk)[4][4], int mj, int mk, double* coulomb)
{
    const int symmetry = (sh[0] != sh[1]) | ((sh[2] != sh[3]) << 1) | ((sh[0] != sh[2] || sh[1] != sh[3]) << 2);
    // Expose the contiguous AO extent to the compiler for s through f
    // shells in the fully distinct, symmetric single-density contraction.
    if constexpr (Symmetric && MK == 1 && (MJ == 0 || MJ == 1))
    {
        if (symmetry == 7)
        {
            switch (dim[3])
            {
            case 1:
                return digest<MJ, MK, true, true, true, true, 1>(eri, dim, j, k, pj, pk, mj, mk, coulomb);
            case 3:
                return digest<MJ, MK, true, true, true, true, 3>(eri, dim, j, k, pj, pk, mj, mk, coulomb);
            case 6:
                return digest<MJ, MK, true, true, true, true, 6>(eri, dim, j, k, pj, pk, mj, mk, coulomb);
            case 10:
                return digest<MJ, MK, true, true, true, true, 10>(eri, dim, j, k, pj, pk, mj, mk, coulomb);
            default:
                break;
            }
        }
    }
#define DIGEST(S)                                                                                                      \
    case S:                                                                                                            \
        return digest<MJ, MK, (S & 1) != 0, (S & 2) != 0, (S & 4) != 0, Symmetric>(eri, dim, j, k, pj, pk, mj, mk,     \
                                                                                   coulomb)
    switch (symmetry)
    {
        DIGEST(0);
        DIGEST(1);
        DIGEST(2);
        DIGEST(3);
        DIGEST(4);
        DIGEST(5);
        DIGEST(6);
        DIGEST(7);
    default:
        return; // three bits have no other value
    }
#undef DIGEST
}

bool exactly_symmetric(const RealMatrix& p)
{
    const std::size_t n = p.shape()[0];
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            if (p(i, j) != p(j, i))
                return false;
        }
    }
    return true;
}

/// Copy the accumulated orientation of every pair of distinct shells to its transpose.
void mirror_coulomb(const ShellBlockPairList& shells, std::size_t n, int channels, std::vector<double>& coulomb)
{
    for (const auto& pair : shells.pairs)
    {
        if (pair.si == pair.sj)
            continue;
        const auto& a = shells.blocks[pair.si];
        const auto& b = shells.blocks[pair.sj];
        for (int row = 0; row < a.n_cart; ++row)
        {
            const std::size_t i = a.ao_start + row;
            for (int column = 0; column < b.n_cart; ++column)
            {
                const std::size_t j = b.ao_start + column;
                std::copy_n(&coulomb[(i + j * n) * channels], channels, &coulomb[(j + i * n) * channels]);
            }
        }
    }
}

/// Replace a matrix by M + M^T, which also doubles the diagonal.
void add_transpose(std::size_t n, std::vector<double>& matrix)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j <= i; ++j)
        {
            const double sum = matrix[i * n + j] + matrix[j * n + i];
            matrix[i * n + j] = sum;
            matrix[j * n + i] = sum;
        }
    }
}
} // namespace

void ExactJK::Tiles::configure(int blocks, int m, std::size_t max_area)
{
    channels = m;
    offsets.assign(static_cast<std::size_t>(blocks) * blocks, -1);
    keys.clear();
    keys.reserve(tile_limit);
    used = 0;
    data.resize(tile_limit * max_area * m);
}
void ExactJK::Tiles::flush(std::vector<double>& output, const std::vector<int>& ao, int n, Profile* profile)
{
    if (keys.empty())
        return;
    const auto start = profile ? LogClock::now() : LogClock::time_point{};
    const int nb = static_cast<int>(ao.size() - 1);
#pragma omp critical(atv_exact_jk_write_back)
    {
        for (int key : keys)
        {
            const int x = key / nb;
            const int y = key % nb;
            const int width = ao[y + 1] - ao[y];
            const auto* tile = data.data() + offsets[key];
            for (int i = ao[x]; i < ao[x + 1]; ++i)
            {
                for (int j = ao[y]; j < ao[y + 1]; ++j)
                {
                    for (int t = 0; t < channels; ++t)
                    {
                        output[(static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n) * channels + t] +=
                            tile[((i - ao[x]) * width + j - ao[y]) * channels + t];
                    }
                }
            }
            offsets[key] = -1;
        }
    }
    if (profile)
    {
        ++profile->flushes;
        profile->flush_worker_s += elapsed_ms(start) * .001;
    }
    keys.clear();
    used = 0;
}
void ExactJK::Tiles::locate(std::span<const int> needed, std::vector<double>& output, const std::vector<int>& ao, int n,
                            Profile* profile)
{
    if (!channels)
        return;
    int missing = 0;
    for (auto it = needed.begin(); it != needed.end(); ++it)
    {
        if (offsets[*it] < 0 && std::find(needed.begin(), it, *it) == it)
            ++missing;
    }
    if (keys.size() + missing > tile_limit)
        flush(output, ao, n, profile);
    const int nb = static_cast<int>(ao.size() - 1);
    for (int key : needed)
    {
        if (offsets[key] < 0)
        {
            const int x = key / nb;
            const int y = key % nb;
            const auto size = static_cast<std::size_t>(ao[x + 1] - ao[x]) * (ao[y + 1] - ao[y]) * channels;
            offsets[key] = static_cast<int>(used);
            std::fill_n(data.data() + used, size, 0.);
            used += size;
            keys.push_back(key);
        }
    }
}

void ExactJK::prepare_direct(double available_bytes)
{
    const int ns = static_cast<int>(pairs_.blocks.size());
    direct_tasks_.reserve(panel_size);
    // do not cut a shell, smaller tiles spread heavy buckets across workers.
    std::vector<int> block_shells{0};
    block_ao_.push_back(0);
    for (int s = 1; s < ns; ++s)
    {
        const auto& shell = pairs_.blocks[s];
        if (shell.ao_start + shell.n_cart - block_ao_.back() > ao_block_size)
        {
            block_shells.push_back(s);
            block_ao_.push_back(shell.ao_start);
        }
    }
    block_shells.push_back(ns);
    block_ao_.push_back(n_);
    const int nb = static_cast<int>(block_ao_.size() - 1);
    shell_block_.resize(ns);
    for (int b = 0; b < nb; ++b)
        std::fill(shell_block_.begin() + block_shells[b], shell_block_.begin() + block_shells[b + 1], b);
    density_offsets_.resize(static_cast<std::size_t>(ns) * ns);
    std::size_t offset = 0;
    for (int a = 0; a < ns; ++a)
    {
        for (int b = 0; b < ns; ++b)
        {
            density_offsets_[a * ns + b] = offset;
            offset += static_cast<std::size_t>(pairs_.blocks[a].n_cart) * pairs_.blocks[b].n_cart;
        }
    }
    const auto width_of = [&](const ShellBlockPair& p) -> std::size_t {
        return static_cast<std::size_t>(pairs_.blocks[p.si].n_cart) * pairs_.blocks[p.sj].n_cart;
    };
    // Rank cache candidates by primitive products per stored Cartesian
    // value. Logarithmic headroom over the screening threshold discounts
    // weak pairs that drop out as the incremental density shrinks.
    const auto priority = [&](const ShellBlockPair& p) {
        if (available_bytes <= 0)
            return p.schwarz;
        const auto& a = pairs_.blocks[p.si];
        const auto& b = pairs_.blocks[p.sj];
        const double weight = pairs_.threshold > 0 ? std::log1p(p.schwarz / pairs_.threshold) : 1.;
        return weight * a.n_prim * b.n_prim / static_cast<double>(width_of(p));
    };
    std::ranges::stable_sort(pairs_.pairs, [&](const auto& a, const auto& b) { return priority(a) > priority(b); });
    // Admit only whole rows, including ready flags and row descriptors.
    std::size_t prefix = 0;
    std::size_t flags = 0;
    std::size_t rows = 0;
    for (const auto& pair : pairs_.pairs)
    {
        const auto width = width_of(pair);
        const auto count = width * (prefix + width);
        const auto bytes = count * sizeof(double) + rows + 1 + sizeof(QuartetRow);
        if (direct_cache_bytes_ + bytes > available_bytes)
            break;
        direct_cache_bytes_ += bytes;
        flags += ++rows;
        prefix += width;
    }
    // Group the admitted prefix by tile, retaining cache priority
    // order within each tile. The triangle size is permutation invariant.
    const auto tile = [&](const ShellBlockPair& p) { return shell_block_[p.si] * nb + shell_block_[p.sj]; };
    std::stable_sort(pairs_.pairs.begin(), pairs_.pairs.begin() + static_cast<std::ptrdiff_t>(rows),
                     [&](const auto& a, const auto& b) { return tile(a) < tile(b); });
    quartet_rows_.reserve(rows);
    prefix = 0;
    for (std::size_t i = 0; i < rows; ++i)
    {
        const auto width = width_of(pairs_.pairs[i]);
        quartet_rows_.push_back({prefix, width, {}});
        prefix += width;
    }
    quartet_ready_.resize(flags);
#pragma omp parallel for schedule(dynamic) if (!quartet_rows_.empty())
    for (auto& row : quartet_rows_)
    {
        row.values.resize(row.width * (row.prefix + row.width));
    }
    std::vector<int> bucket_ids(static_cast<std::size_t>(nb) * nb, -1);
    for (int i = 0; i < static_cast<int>(pairs_.pairs.size()); ++i)
    {
        const auto& p = pairs_.pairs[i];
        const int a = shell_block_[p.si];
        const int b = shell_block_[p.sj];
        const int key = tile(p);
        if (bucket_ids[key] < 0)
        {
            bucket_ids[key] = static_cast<int>(pair_buckets_.size());
            pair_buckets_.push_back({a, b, 0., {}});
        }
        auto& bucket = pair_buckets_[bucket_ids[key]];
        bucket.pairs.push_back(i);
        bucket.schwarz = std::max(bucket.schwarz, p.schwarz);
    }
    // The inner screening loop breaks at the first rejected bound.
    for (auto& bucket : pair_buckets_)
    {
        std::ranges::stable_sort(bucket.pairs, std::ranges::greater{}, [&](int i) { return pairs_.pairs[i].schwarz; });
    }
    // Products refer to the final shell order, including the cached prefix.
    direct_products_ = std::make_shared<const RysProducts>(pairs_, omega_);
}

void ExactJK::prepare_step(std::span<const JKRequest> requests)
{
    if (!direct_products_)
        throw std::logic_error("ExactJK::prepare_step needs a prepared direct engine");
    const std::size_t nao = c2s_.size() ? c2s_.shape(1) : n_;
    history_.clear();
    direct_.work.reserve(requests.size());
    for (const auto& q : requests)
    {
        if (q.channel < 0)
            throw std::invalid_argument("ExactJK channel must be nonnegative");
        if (static_cast<std::size_t>(q.channel) >= history_.size())
            history_.resize(static_cast<std::size_t>(q.channel) + 1);
        auto& h = history_[q.channel];
        h.P.resize({nao, nao});
        h.delta.resize({nao, nao});
        if (q.J)
        {
            h.J.resize({nao, nao});
            q.J->resize({nao, nao});
        }
        if (q.K)
        {
            h.K.resize({nao, nao});
            q.K->resize({nao, nao});
        }
    }
    size_direct(requests);
}

void ExactJK::size_direct(std::span<const JKRequest> requests) const
{
    int mj = 0;
    int mk = 0;
    for (const auto& q : requests)
    {
        if (q.J)
            ++mj;
        if (q.K)
            ++mk;
    }
    const auto n = static_cast<std::size_t>(n_);
    const auto ns = pairs_.blocks.size();
    const int nb = static_cast<int>(block_ao_.size() - 1);
    const int nt = omp_get_max_threads();
    direct_.pj.reserve(mj);
    direct_.pk.reserve(mk);
    direct_.scales.reserve(mk);
    if (c2s_.size())
    {
        direct_.cartesian.resize(requests.size());
        for (auto& matrix : direct_.cartesian)
            matrix.resize({n, n});
        direct_.transform.resize({c2s_.shape(1), n});
    }
    shell_dj_.reserve(ns * ns);
    shell_dk_.reserve(ns * ns);
    block_dj_.reserve(static_cast<std::size_t>(nb) * nb);
    block_dk_.reserve(static_cast<std::size_t>(nb) * nb);
    tiled_pj_.reserve(n * n * mj);
    tiled_pk_.reserve(n * n * mk);
    direct_j_.reserve(n * n * mj);
    direct_k_.reserve(n * n * mk);
    workers_.resize(nt);
    int largest = 0;
    for (int b = 0; b < nb; ++b)
        largest = std::max(largest, block_ao_[b + 1] - block_ao_[b]);
    int shell_dim = 0;
    for (const auto& shell : pairs_.blocks)
        shell_dim = std::max(shell_dim, shell.n_cart);
    for (auto& w : workers_)
    {
        w.j.configure(nb, mj, static_cast<std::size_t>(largest) * largest);
        w.k.configure(nb, mk, static_cast<std::size_t>(largest) * largest);
        w.integral.resize(static_cast<std::size_t>(shell_dim) * shell_dim * shell_dim * shell_dim);
        w.coulomb.resize(static_cast<std::size_t>(shell_dim) * shell_dim);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the screened quartet loops of the integral engine
void ExactJK::compute_direct(std::span<const JKRequest> requests, Profile* profile) const
{
    const int ns = static_cast<int>(pairs_.blocks.size());
    const int nb = static_cast<int>(block_ao_.size() - 1);
    const auto workspace_start = profile ? LogClock::now() : LogClock::time_point{};
    size_direct(requests);
    const auto density_start = profile ? LogClock::now() : LogClock::time_point{};
    if (profile)
        profile->workspace_s = elapsed_ms(workspace_start) * .001;
    auto& pj = direct_.pj;
    auto& pk = direct_.pk;
    auto& scales = direct_.scales;
    pj.clear();
    pk.clear();
    scales.clear();
    for (std::size_t r = 0; r < requests.size(); ++r)
    {
        const auto& q = requests[r];
        if (c2s_.size())
            transform_ao_matrix(*q.P, c2s_, direct_.transform, direct_.cartesian[r]);
        const auto* density = c2s_.size() ? direct_.cartesian[r].data() : q.P->data();
        if (q.J)
            pj.push_back(density);
        if (q.K)
        {
            pk.push_back(density);
            scales.push_back(q.k_scale);
        }
    }
    if (profile)
        profile->density_s += elapsed_ms(density_start) * .001;
    const int mj = static_cast<int>(pj.size());
    const int mk = static_cast<int>(pk.size());
    if (!mj && !mk)
        return;
    // A density update contributes along every AO row of the energy
    // trace. Budget the density-weighted Schwarz cutoff per row so small
    // omitted updates do not accumulate an extensive drift in direct SCF.
    // The geometry-only shell pair list retains its original threshold.
    const double cutoff = pairs_.threshold / n_;
    // A symmetric density makes the four reverse K contractions the
    // transpose of the forward ones. Equal shell pairs already include
    // both directions, so digest those at half weight before unfolding.
    // The generic multi-J digest reads both K orientations. Test the input
    // before C P C^T rounds its two triangles separately.
    const bool symmetric = mk == 1 && mj <= 1 && std::ranges::all_of(requests, [](const JKRequest& q) {
                               return !q.K || exactly_symmetric(*q.P);
                           });
    auto start = LogClock::now();
    // Both orientations are bounded, even for signed/nonsymmetric densities.
    const auto bounds = [&](const auto& densities, auto& shell, auto& block, bool exchange) {
        shell.assign(static_cast<std::size_t>(ns) * ns, 0.);
        block.assign(static_cast<std::size_t>(nb) * nb, 0.);
        for (int a = 0; a < ns; ++a)
        {
            for (int b = 0; b <= a; ++b)
            {
                const auto& A = pairs_.blocks[a];
                const auto& B = pairs_.blocks[b];
                double value = 0.;
                for (std::size_t t = 0; t < densities.size(); ++t)
                {
                    for (int i = A.ao_start; i < A.ao_start + A.n_cart; ++i)
                    {
                        for (int j = B.ao_start; j < B.ao_start + B.n_cart; ++j)
                        {
                            const auto* p = densities[t];
                            const double scale = exchange ? std::max(1., std::abs(scales[t])) : 1.;
                            value = std::max(value, scale * std::max(std::abs(p[i + j * n_]), std::abs(p[j + i * n_])));
                        }
                    }
                }
                shell[a * ns + b] = shell[b * ns + a] = value;
                const int x = shell_block_[a];
                const int y = shell_block_[b];
                block[x * nb + y] = block[y * nb + x] = std::max(block[x * nb + y], value);
            }
        }
    };
    bounds(pj, shell_dj_, block_dj_, false);
    bounds(pk, shell_dk_, block_dk_, true);
    if (profile)
        profile->bounds_s = elapsed_ms(start) * .001;
    start = LogClock::now();
    const auto pack = [&](const auto& densities, auto& output, bool exchange) {
        const int m = densities.size();
        output.resize(static_cast<std::size_t>(n_) * n_ * m);
        for (int a = 0; a < ns; ++a)
        {
            for (int b = 0; b < ns; ++b)
            {
                const auto& A = pairs_.blocks[a];
                const auto& B = pairs_.blocks[b];
                auto offset = density_offsets_[a * ns + b] * m;
                for (int i = 0; i < A.n_cart; ++i)
                {
                    for (int j = 0; j < B.n_cart; ++j)
                    {
                        for (int t = 0; t < m; ++t)
                        {
                            const int x = A.ao_start + i;
                            const int y = B.ao_start + j;
                            const auto* p = densities[t];
                            // Fold both J orientations once per density. Equal
                            // shells already span the full Cartesian square.
                            double v = p[x + y * n_];
                            if (exchange)
                            {
                                v *= scales[t];
                            }
                            else if (a != b)
                            {
                                v += p[y + x * n_];
                            }
                            output[offset++] = v;
                        }
                    }
                }
            }
        }
    };
    pack(pj, tiled_pj_, false);
    pack(pk, tiled_pk_, true);
    if (profile)
        profile->reorder_s = elapsed_ms(start) * .001;
    const auto bound = [&](const auto& bra, const auto& ket, const auto& dj, const auto& dk, int n) {
        const int a = bra.a;
        const int b = bra.b;
        const int c = ket.a;
        const int d = ket.b;
        double value = mj ? std::max(dj[a * n + b], dj[c * n + d]) : 0.;
        if (mk)
            value = std::max({value, dk[a * n + c], dk[a * n + d], dk[b * n + c], dk[b * n + d]});
        return value;
    };
    start = LogClock::now();
    const int nt = omp_get_max_threads();
    direct_j_.assign(static_cast<std::size_t>(n_) * n_ * mj, 0.);
    direct_k_.assign(static_cast<std::size_t>(n_) * n_ * mk, 0.);
    const auto& products = direct_products_->pairs;
    std::vector<Profile> statistics(profile ? nt : 0);
    if (profile)
        profile->workspace_s += elapsed_ms(start) * .001;
    const int buckets = static_cast<int>(pair_buckets_.size());
    int bucket_row = 0;
    int column = 0;
    std::size_t ordinal = 0;
    const auto schedule_panel = [&] {
        const auto begin = profile ? LogClock::now() : LogClock::time_point{};
        direct_tasks_.clear();
        while (bucket_row < buckets && direct_tasks_.size() < panel_size)
        {
            if (profile)
                ++profile->block_candidates;
            const auto& bra = pair_buckets_[bucket_row];
            const auto& ket = pair_buckets_[column];
            if (!(bra.schwarz * ket.schwarz * bound(bra, ket, block_dj_, block_dk_, nb) < cutoff))
            {
                // Partition the global accepted sequence, independent of panel boundaries.
                if (ordinal % ranks_ == static_cast<std::size_t>(rank_))
                    direct_tasks_.push_back({bucket_row, column});
                ++ordinal;
            }
            if (++column > bucket_row)
            {
                ++bucket_row;
                column = 0;
            }
        }
        if (profile)
        {
            profile->block_accepted = ordinal;
            profile->scheduling_s += elapsed_ms(begin) * .001;
        }
    };
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        auto& w = workers_[tid];
        auto* stats = profile ? &statistics[tid] : nullptr;
        const auto worker_start = LogClock::now();
        if (stats)
            stats->threads = omp_get_num_threads();
        // NOLINTNEXTLINE(readability-function-cognitive-complexity): keep the screened quartet kernel and its tile views together
        const auto contract = [&](std::size_t task) {
            const auto ids = direct_tasks_[task];
            const auto& bra_bucket = pair_buckets_[ids[0]];
            const auto& ket_bucket = pair_buckets_[ids[1]];
            const int groups[] = {bra_bucket.a, bra_bucket.b, ket_bucket.a, ket_bucket.b};
            const auto tile_start = stats ? LogClock::now() : LogClock::time_point{};
            // Resolve only the operator's output orientations. Tile bases and
            // widths do not change within a macroblock task; do not rediscover
            // them for every quartet.
            TileView j_base[4][4]{};
            TileView k_base[4][4]{};
            const auto bases = [&](auto& views, auto& tiles, auto& output, const auto& orientations) {
                if (!tiles.channels)
                    return;
                constexpr auto count = std::tuple_size_v<std::decay_t<decltype(orientations)>>;
                std::array<int, count> keys;
                for (std::size_t i = 0; i < keys.size(); ++i)
                {
                    const auto [x, y] = orientations[i];
                    keys[i] = groups[x] * nb + groups[y];
                }
                tiles.locate(keys, output, block_ao_, n_, stats);
                for (std::size_t i = 0; i < keys.size(); ++i)
                {
                    const auto [x, y] = orientations[i];
                    views[x][y] = {tiles.data.data() + tiles.offsets[keys[i]],
                                   block_ao_[groups[y] + 1] - block_ao_[groups[y]]};
                }
            };
            bases(j_base, w.j, direct_j_, j_orientations);
            constexpr std::array forward{k_orientations[0], k_orientations[1], k_orientations[2], k_orientations[3]};
            if (symmetric)
            {
                bases(k_base, w.k, direct_k_, forward);
            }
            else
            {
                bases(k_base, w.k, direct_k_, k_orientations);
            }
            if (stats)
                stats->tile_worker_s += elapsed_ms(tile_start) * .001;
            const double block_density = bound(bra_bucket, ket_bucket, block_dj_, block_dk_, nb);
            for (std::size_t left = 0; left < bra_bucket.pairs.size(); ++left)
            {
                const auto& bra = pairs_.pairs[bra_bucket.pairs[left]];
                const auto end = ids[0] == ids[1] ? left + 1 : ket_bucket.pairs.size();
                for (std::size_t right = 0; right < end; ++right)
                {
                    const auto& ket = pairs_.pairs[ket_bucket.pairs[right]];
                    if (bra.schwarz * ket.schwarz * block_density < cutoff)
                        break;
                    if (stats)
                        ++stats->candidates;
                    const struct
                    {
                        int a, b;
                    } b{bra.si, bra.sj}, k{ket.si, ket.sj};
                    if (bra.schwarz * ket.schwarz * bound(b, k, shell_dj_, shell_dk_, ns) < cutoff)
                        continue;
                    if (stats)
                        ++stats->accepted;
                    const std::array<int, 4> sh{bra.si, bra.sj, ket.si, ket.sj};
                    std::array<int, 4> dim;
                    for (int x = 0; x < 4; ++x)
                        dim[x] = pairs_.blocks[sh[x]].n_cart;
                    const auto integral_start = profile ? LogClock::now() : LogClock::time_point{};
                    double* integral = w.integral.data();
                    // Bucket order, unlike task schedule and density screening,
                    // is fixed until prepare(). Each unordered pair of pairs
                    // belongs to exactly one task, including diagonal buckets.
                    const auto [lo, hi] = std::minmax(bra_bucket.pairs[left], ket_bucket.pairs[right]);
                    bool reuse = false;
                    if (static_cast<std::size_t>(hi) < quartet_rows_.size())
                    {
                        auto& row = quartet_rows_[hi];
                        integral = row.values.data() + row.width * quartet_rows_[lo].prefix;
                        auto& ready = quartet_ready_[exact_jk_detail::pair_index(hi, lo)];
                        reuse = (ready != 0u);
                        if (!reuse)
                            ready = 1;
                    }
                    if (!reuse)
                    {
                        std::fill_n(integral, dim[0] * dim[1] * dim[2] * dim[3], 0.);
                        products[bra_bucket.pairs[left]].accumulate(products[ket_bucket.pairs[right]], integral,
                                                                    omega_);
                    }
                    else if (stats)
                    {
                        ++stats->reused;
                    }
                    if (stats)
                        stats->integral_worker_s += elapsed_ms(integral_start) * .001;
                    const auto digest_start = profile ? LogClock::now() : LogClock::time_point{};
                    TileView j[4][4];
                    TileView k_out[4][4];
                    DensityView p_j[4][4];
                    DensityView p_k[4][4];
                    int local[4];
                    for (int x = 0; x < 4; ++x)
                        local[x] = pairs_.blocks[sh[x]].ao_start - block_ao_[groups[x]];
                    const auto locate = [&](auto& views, const auto& base, auto& density, const auto& packed, int m,
                                            const auto& orientations) {
                        if (!m)
                            return;
                        for (const auto [x, y] : orientations)
                        {
                            const auto tile = base[x][y];
                            views[x][y] = {tile.at(local[x], local[y], m), tile.stride};
                            density[x][y] = {packed.data() + density_offsets_[sh[x] * ns + sh[y]] * m, dim[y]};
                        }
                    };
                    locate(j, j_base, p_j, tiled_pj_, mj, j_orientations);
                    if (symmetric)
                    {
                        locate(k_out, k_base, p_k, tiled_pk_, mk, forward);
                    }
                    else
                    {
                        locate(k_out, k_base, p_k, tiled_pk_, mk, k_orientations);
                    }
#define DIGEST(MJ, MK, ...)                                                                                            \
    digest_shell<MJ, MK __VA_OPT__(, ) __VA_ARGS__>(integral, dim, sh, j, k_out, p_j, p_k, mj, mk, w.coulomb.data())
                    if (mj == 1 && mk == 2)
                    {
                        DIGEST(1, 2);
                    }
                    else if (mj == 0 && mk == 2)
                    {
                        DIGEST(0, 2);
                    }
                    else if (mj == 1 && mk == 1)
                    {
                        if (symmetric)
                        {
                            DIGEST(1, 1, true);
                        }
                        else
                        {
                            DIGEST(1, 1);
                        }
                    }
                    else if (mj == 1 && mk == 0)
                    {
                        DIGEST(1, 0);
                    }
                    else if (mj == 0 && mk == 1)
                    {
                        if (symmetric)
                        {
                            DIGEST(0, 1, true);
                        }
                        else
                        {
                            DIGEST(0, 1);
                        }
                    }
                    else if (mj == 1)
                    {
                        DIGEST(1, -1);
                    }
                    else
                    {
                        DIGEST(-1, -1);
                    }
#undef DIGEST
                    if (stats)
                        stats->digest_worker_s += elapsed_ms(digest_start) * .001;
                }
            }
        };
        // Both implicit barriers protect the shared queue. Workers keep their
        // partial tiles until the last panel, even if the team is undersubscribed.
        bool more = false;
        do
        {
#pragma omp single
            schedule_panel();
            more = bucket_row < buckets;
#pragma omp for schedule(dynamic, 1)
            for (std::size_t task = 0; task < direct_tasks_.size(); ++task)
                contract(task);
        } while (more);
        w.j.flush(direct_j_, block_ao_, n_, stats);
        w.k.flush(direct_k_, block_ao_, n_, stats);
        if (stats)
            stats->worker_s = elapsed_ms(worker_start) * .001;
    }
    if (profile)
    {
        for (const auto& s : statistics)
        {
            profile->candidates += s.candidates;
            profile->accepted += s.accepted;
            profile->reused += s.reused;
            profile->integral_worker_s += s.integral_worker_s;
            profile->digest_worker_s += s.digest_worker_s;
            profile->tile_worker_s += s.tile_worker_s;
            profile->flush_worker_s += s.flush_worker_s;
            profile->worker_s += s.worker_s;
            profile->flushes += s.flushes;
            profile->threads = std::max(profile->threads, s.threads);
        }
    }
    // Each distinct shell pair owns one orientation, even across ranks.
    // Restore its transpose before projection to the working basis.
    if (mj)
        mirror_coulomb(pairs_, n_, mj, direct_j_);
    const auto emit = [&](auto& data, int m, int t, RealMatrix* output) {
        const auto reduction_start = LogClock::now();
        // After contraction the Cartesian input is free for the projection.
        auto& matrix = c2s_.size() ? direct_.cartesian.front() : *output;
        matrix.resize({static_cast<std::size_t>(n_), static_cast<std::size_t>(n_)});
        const std::size_t nn = static_cast<std::size_t>(n_) * n_;
        for (std::size_t i = 0; i < nn; ++i)
            matrix.data()[i] = data[i * m + t];
#ifdef ATV_HAS_MPI
        if (ranks_ > 1)
            for (std::size_t offset = 0; offset < nn;)
            {
                const int count = std::min(nn - offset, std::size_t(std::numeric_limits<int>::max()));
                MPI_Allreduce(MPI_IN_PLACE, matrix.data() + offset, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                offset += count;
            }
#endif
        if (profile)
            profile->reduction_s += elapsed_ms(reduction_start) * .001;
        const auto output_start = LogClock::now();
        if (c2s_.size())
            transform_ao_matrix(matrix, xt::transpose(c2s_), direct_.transform, *output);
        if (profile)
            profile->output_s += elapsed_ms(output_start) * .001;
    };
    if (symmetric)
        add_transpose(n_, direct_k_);
    int j = 0;
    int k = 0;
    for (const auto& q : requests)
    {
        if (q.J)
            emit(direct_j_, mj, j++, q.J);
        if (q.K)
            emit(direct_k_, mk, k++, q.K);
    }
}
} // namespace ATV::cpu::scf::internal
