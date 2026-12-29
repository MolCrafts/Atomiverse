/// @file src/cpu/longrange/ewald_sum.cpp
/// @brief Reciprocal-space Ewald kernels (see the header).
#include "atomiverse/cpu/longrange/ewald_sum.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "atomiverse/cpu/device/team.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ATV::longrange
{

namespace
{

/// Atoms per stack block of the kernels. S(k) is summed block by block in
/// atom order, so the block (not the team) fixes its rounding.
constexpr int kBlock = 256;

/// Fewest atoms of an atom-split block: below it the per-column setup
/// (phase products, coefficient loads) eats into the SIMD lanes (phases,
/// S(k) and forces of 238 atoms on 1 thread: 110 µs in one block, 113 µs in
/// 64-atom blocks, 119 µs in 32-atom blocks).
constexpr int kMinAtomBlock = 64;
/// Blocks the atom split cuts once its blocks would exceed the minimum: a
/// wide team (two sockets of EPYC cores) still balances whole blocks.
constexpr int kAtomBlocks = 256;
/// Atom-block sizes are a multiple of one 512-bit register of doubles, so
/// only the last block of a kernel has a vector remainder.
constexpr int kAtomBlockQuantum = 8;
/// Columns per thread a column-split kernel needs for its dynamic pickup to
/// even out the unequal column lengths of the sphere.
constexpr std::int64_t kMinColumnsPerThread = 4;
/// A column-split thread reads every atom's phase tables, written by other
/// threads, whatever its share of the columns: the kernel goes threaded only
/// once a thread's share of (k-vector, atom) pairs is at least this many
/// times the table entries it pulls in.
constexpr std::int64_t kPairsPerPhaseEntry = 8;

/// Items [begin, end) of thread `rank` out of `team` over `n` items.
void team_range(int n, int rank, int team, int& begin, int& end)
{
    begin = static_cast<int>(static_cast<long long>(n) * rank / team);
    end = static_cast<int>(static_cast<long long>(n) * (rank + 1) / team);
}

/// The atom blocks of the atom-split kernels (phases, forces, curvature)
/// over `n` atoms; a thread takes whole blocks (`team_range` over `count`).
///
/// The blocks are a function of `n` alone, so each atom meets the same
/// instructions whatever the team. Cutting the atoms per thread instead
/// moved the atoms next to a cut between a block loop's vector body and its
/// remainder, which GCC's default -ffp-contract=fast fuses into different
/// multiply-adds (x86-64-v4, 512-bit body): their 4-thread forces left the
/// 1-thread bits.
struct AtomBlocks
{
    explicit AtomBlocks(int n_atoms) : n(n_atoms), size(block_size(n_atoms)), count((n + size - 1) / size) {}
    /// Atoms per block: an even share, rounded up to whole vectors.
    static int block_size(int n_atoms)
    {
        const int share = (n_atoms + kAtomBlocks - 1) / kAtomBlocks;
        const int quantized = (share + kAtomBlockQuantum - 1) / kAtomBlockQuantum * kAtomBlockQuantum;
        return std::clamp(quantized, kMinAtomBlock, kBlock);
    }
    [[nodiscard]] int begin(int b) const { return b * size; }
    [[nodiscard]] int end(int b) const { return std::min(n, (b + 1) * size); }

    int n;     ///< atoms
    int size;  ///< atoms per block, ≤ kBlock (the last block may be short)
    int count; ///< blocks
};

/// exp(i (mx b₀ + my b₁)·r_j) for atoms [j0, j0 + jn), times q_j when `q`
/// is given. A negative power is the conjugate of the tabulated one.
void column_phase(const EwaldPhases& ph, int mx, int my, int j0, int jn, const StorageReal* q, double* __restrict pr,
                  double* __restrict pi)
{
    const double* __restrict cx = ph.cos_row(0, std::abs(mx)) + j0;
    const double* __restrict sx = ph.sin_row(0, std::abs(mx)) + j0;
    const double* __restrict cy = ph.cos_row(1, std::abs(my)) + j0;
    const double* __restrict sy = ph.sin_row(1, std::abs(my)) + j0;
    const double gx = mx < 0 ? -1.0 : 1.0;
    const double gy = my < 0 ? -1.0 : 1.0;
    if (q == nullptr)
    {
#pragma omp simd
        for (int j = 0; j < jn; ++j)
        {
            const double ux = gx * sx[j];
            const double uy = gy * sy[j];
            pr[j] = cx[j] * cy[j] - ux * uy;
            pi[j] = cx[j] * uy + ux * cy[j];
        }
        return;
    }
    const StorageReal* __restrict qj = q + j0;
#pragma omp simd
    for (int j = 0; j < jn; ++j)
    {
        const double ux = gx * sx[j];
        const double uy = gy * sy[j];
        pr[j] = qj[j] * (cx[j] * cy[j] - ux * uy);
        pi[j] = qj[j] * (cx[j] * uy + ux * cy[j]);
    }
}

} // namespace

bool EwaldSum::rebuild(const Mat3& inv_cell)
{
    // Reciprocal basis b_i = 2π · (row i of cell⁻¹); g = Σ m_i b_i.
    const double tp = 2.0 * ATV::units::pi;
    for (int i = 0; i < 3; ++i)
    {
        b_[i][0] = tp * inv_cell(i, 0);
        b_[i][1] = tp * inv_cell(i, 1);
        b_[i][2] = tp * inv_cell(i, 2);
    }
    const auto& b = b_;
    const Mat3 cell = inv_cell.inverse();
    const double gcut = 2.0 * alpha_ * std::sqrt(-std::log(accuracy_));
    const double gcut2 = gcut * gcut;
    int kmax[3];
    for (int i = 0; i < 3; ++i)
    {
        // m_i = a_i dot G / (2*pi): reciprocal vector norms alone
        // underestimate the integer range when basis vectors cancel.
        const double a_norm = std::sqrt(cell(0, i) * cell(0, i) + cell(1, i) * cell(1, i) + cell(2, i) * cell(2, i));
        kmax[i] = std::max(1, static_cast<int>(std::ceil(gcut * a_norm / tp)));
    }

    const std::size_t max_vectors = static_cast<std::size_t>(2 * kmax[0] + 1) *
                                        static_cast<std::size_t>(2 * kmax[1] + 1) *
                                        static_cast<std::size_t>(2 * kmax[2] + 1) -
                                    1;
    const std::size_t max_columns =
        static_cast<std::size_t>(2 * kmax[0] + 1) * static_cast<std::size_t>(2 * kmax[1] + 1);
    const bool capacity_grows = kx_.capacity() < max_vectors || ky_.capacity() < max_vectors ||
                                kz_.capacity() < max_vectors || kw_.capacity() < max_vectors ||
                                kvterm_.capacity() < max_vectors || columns_.capacity() < max_columns;
    if (capacity_grows)
    {
        kx_.reserve(max_vectors);
        ky_.reserve(max_vectors);
        kz_.reserve(max_vectors);
        kw_.reserve(max_vectors);
        kvterm_.reserve(max_vectors);
        columns_.reserve(max_columns);
    }

    const double inv4a2 = 1.0 / (4.0 * alpha_ * alpha_);
    kx_.clear();
    ky_.clear();
    kz_.clear();
    kw_.clear();
    kvterm_.clear();
    columns_.clear();
    mmax_ = {0, 0, 0};
    // Positive hemisphere only. Paired with prefactor 4π/V in energy/forces
    // (not 2π/V over the full sphere).
    for (int mx = -kmax[0]; mx <= kmax[0]; ++mx)
    {
        for (int my = -kmax[1]; my <= kmax[1]; ++my)
        {
            for (int mz = -kmax[2]; mz <= kmax[2]; ++mz)
            {
                if (mx == 0 && my == 0 && mz == 0)
                    continue;
                if (mz < 0)
                    continue;
                if (mz == 0 && my < 0)
                    continue;
                if (mz == 0 && my == 0 && mx < 0)
                    continue;
                const double gx = mx * b[0][0] + my * b[1][0] + mz * b[2][0];
                const double gy = mx * b[0][1] + my * b[1][1] + mz * b[2][1];
                const double gz = mx * b[0][2] + my * b[1][2] + mz * b[2][2];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > gcut2)
                    continue;
                const int k = static_cast<int>(kx_.size());
                kx_.push_back(gx);
                ky_.push_back(gy);
                kz_.push_back(gz);
                kw_.push_back(std::exp(-g2 * inv4a2) / g2);
                kvterm_.push_back(-2.0 * (1.0 / g2 + inv4a2));
                // The kept m₂ of one (m₀, m₁) are consecutive (the sphere
                // is convex); a gap would still open a new column.
                if (columns_.empty() || columns_.back().mx != mx || columns_.back().my != my ||
                    columns_.back().mz0 + (k - columns_.back().begin) != mz)
                    columns_.push_back({mx, my, mz, k, k});
                ++columns_.back().end;
                mmax_[0] = std::max(mmax_[0], std::abs(mx));
                mmax_[1] = std::max(mmax_[1], std::abs(my));
                mmax_[2] = std::max(mmax_[2], mz);
            }
        }
    }
    return capacity_grows;
}

// Each kernel opens the whole team or none (`cpu::device::team_for`): once both
// its (k-vector, atom) pairs and its atom blocks or columns fill two threads.
int EwaldSum::atom_team_(int n) const
{
    const auto pairs = static_cast<std::int64_t>(n) * static_cast<std::int64_t>(kx_.size() + columns_.size());
    return std::min(cpu::device::team_for(pairs, static_cast<std::int64_t>(kPairsPerThread)),
                    cpu::device::team_for(AtomBlocks(n).count, 1));
}

int EwaldSum::column_team_(int n) const
{
    const auto pairs = static_cast<std::int64_t>(n) * static_cast<std::int64_t>(kx_.size() + columns_.size());
    const auto entries = static_cast<std::int64_t>(n) * (mmax_[0] + mmax_[1] + mmax_[2] + 3);
    return std::min({cpu::device::team_for(pairs, static_cast<std::int64_t>(kPairsPerThread)),
                     cpu::device::team_for(static_cast<std::int64_t>(columns_.size()), kMinColumnsPerThread),
                     cpu::device::team_for(pairs, kPairsPerPhaseEntry * entries)});
}

void EwaldSum::resize_phases(int n, EwaldPhases& out) const
{
    out.n = n;
    out.mmax = mmax_;
    for (int a = 0; a < 3; ++a)
    {
        const std::size_t rows = static_cast<std::size_t>(mmax_[a]) + 1;
        out.re[a].resize(rows * static_cast<std::size_t>(n));
        out.im[a].resize(rows * static_cast<std::size_t>(n));
    }
}

void EwaldSum::phases(const StorageReal* x, const StorageReal* y, const StorageReal* z, int n, EwaldPhases& out) const
{
    resize_phases(n, out);
    // The atom blocks of the force kernels: each thread then finds its own
    // atoms' tables in its cache there.
    const AtomBlocks blocks(n);
    const int team = atom_team_(n);
#pragma omp parallel num_threads(team) if (team > 1)
    {
        int rank = 0;
        int size = 1;
#ifdef _OPENMP
        rank = omp_get_thread_num();
        size = omp_get_num_threads();
#endif
        int b0 = 0;
        int b1 = 0;
        team_range(blocks.count, rank, size, b0, b1);
        for (int b = b0; b < b1; ++b)
        {
            const int j0 = blocks.begin(b);
            const int j1 = blocks.end(b);
            for (int a = 0; a < 3; ++a)
            {
                double* __restrict re = out.re[a].data();
                double* __restrict im = out.im[a].data();
                const double ba0 = b_[a][0];
                const double ba1 = b_[a][1];
                const double ba2 = b_[a][2];
                for (int j = j0; j < j1; ++j)
                {
                    const double phase = ba0 * x[j] + ba1 * y[j] + ba2 * z[j];
                    re[j] = 1.0;
                    im[j] = 0.0;
                    if (mmax_[a] > 0)
                    {
                        re[n + j] = std::cos(phase);
                        im[n + j] = std::sin(phase);
                    }
                }
                // exp(i m θ) = exp(i (m−1) θ) · exp(i θ).
                const double* __restrict c1 = re + n;
                const double* __restrict s1 = im + n;
                for (int m = 2; m <= mmax_[a]; ++m)
                {
                    const double* __restrict cp = re + (m - 1) * static_cast<std::size_t>(n);
                    const double* __restrict sp = im + (m - 1) * static_cast<std::size_t>(n);
                    double* __restrict cm = re + m * static_cast<std::size_t>(n);
                    double* __restrict sm = im + m * static_cast<std::size_t>(n);
#pragma omp simd
                    for (int j = j0; j < j1; ++j)
                    {
                        cm[j] = cp[j] * c1[j] - sp[j] * s1[j];
                        sm[j] = sp[j] * c1[j] + cp[j] * s1[j];
                    }
                }
            }
        }
    }
}

void EwaldSum::structure_factor(const EwaldPhases& ph, const StorageReal* q, int n, double* sr, double* si) const
{
    const int n_columns = static_cast<int>(columns_.size());
    const int team = column_team_(n);
    // Reuse each atom block's z phases across adjacent columns before
    // streaming the next block. Limit the tile to 16 columns (64 KiB of
    // y phases at kBlock atoms) and retain enough work for dynamic pickup.
    constexpr int max_tile = 16;
    const int tile = std::clamp(n_columns / team / static_cast<int>(kMinColumnsPerThread), 1, max_tile);
#pragma omp parallel for num_threads(team) if (team > 1) schedule(dynamic, 1)
    for (int first = 0; first < n_columns; first += tile)
    {
        const int last = std::min(first + tile, n_columns);
        std::fill(sr + columns_[first].begin, sr + columns_[last - 1].end, 0.0);
        std::fill(si + columns_[first].begin, si + columns_[last - 1].end, 0.0);
        alignas(64) double qr[kBlock];
        alignas(64) double qi[kBlock];
        for (int j0 = 0; j0 < n; j0 += kBlock)
        {
            const int jn = std::min(kBlock, n - j0);
            for (int c = first; c < last; ++c)
            {
                const Column col = columns_[c];
                column_phase(ph, col.mx, col.my, j0, jn, q, qr, qi);
                for (int k = col.begin; k < col.end; ++k)
                {
                    const int mz = col.mz0 + (k - col.begin);
                    const double* __restrict cz = ph.cos_row(2, mz) + j0;
                    const double* __restrict sz = ph.sin_row(2, mz) + j0;
                    double re = 0.0;
                    double im = 0.0;
#pragma omp simd reduction(+ : re, im)
                    for (int j = 0; j < jn; ++j)
                    {
                        re += qr[j] * cz[j] - qi[j] * sz[j];
                        im += qr[j] * sz[j] + qi[j] * cz[j];
                    }
                    sr[k] += re;
                    si[k] += im;
                }
            }
        }
    }
}

// F_j = 2K q_j Σ_k A_k Im(e^{ik·r_j} S̄_k) k, with k = (m₀b₀ + m₁b₁) + m₂b₂
// split per column: Σ_k t_k k = (m₀b₀ + m₁b₁) Σ t_k + b₂ Σ m₂ t_k.
void EwaldSum::add_forces(const EwaldPhases& ph, const StorageReal* q, int n, double volume, const double* sr,
                          const double* si, AccReal* fx, AccReal* fy, AccReal* fz,
                          std::array<std::span<AccReal>, 7> sites) const
{
    if ((fx == nullptr) != (fy == nullptr) || (fx == nullptr) != (fz == nullptr))
        throw std::invalid_argument("EwaldSum: supply all three force arrays or none");
    for (const auto& site : sites)
        if (site.size() != sites.front().size() || (!site.empty() && site.size() != static_cast<std::size_t>(n)))
            throw std::invalid_argument("EwaldSum: expected seven per-atom columns of length n");

    const auto gather = [&]<bool Sites, bool Forces>() {
        // Half-sphere: energy prefactor is 4π k_e / V; force factor uses 2·ug.
        const double K2 = 2.0 * (qqrd2e_ * 4.0 * ATV::units::pi / volume);
        const double* __restrict kw = kw_.data();
        const AtomBlocks blocks(n);
        const int team = atom_team_(n);
#pragma omp parallel num_threads(team) if (team > 1)
        {
            int rank = 0;
            int size = 1;
#ifdef _OPENMP
            rank = omp_get_thread_num();
            size = omp_get_num_threads();
#endif
            int b0 = 0;
            int b1 = 0;
            team_range(blocks.count, rank, size, b0, b1);
            alignas(64) double pr[kBlock];
            alignas(64) double pi[kBlock];
            alignas(64) double t1[kBlock];
            alignas(64) double t2[kBlock];
            alignas(64) double ax[kBlock];
            alignas(64) double ay[kBlock];
            alignas(64) double az[kBlock];
            alignas(64) double energy[kBlock];
            alignas(64) double h0[kBlock];
            alignas(64) double h1[kBlock];
            alignas(64) double h2[kBlock];
            alignas(64) double virial[6][kBlock];
            for (int b = b0; b < b1; ++b)
            {
                const int j0 = blocks.begin(b);
                const int jn = blocks.end(b) - j0;
                if constexpr (Sites)
                {
                    std::fill_n(energy, jn, 0.0);
                    for (auto& component : virial)
                        std::fill_n(component, jn, 0.0);
                }
                std::fill_n(ax, jn, 0.0);
                std::fill_n(ay, jn, 0.0);
                std::fill_n(az, jn, 0.0);
                for (const Column& col : columns_)
                {
                    column_phase(ph, col.mx, col.my, j0, jn, nullptr, pr, pi);
                    if constexpr (Sites)
                    {
                        std::fill_n(h0, jn, 0.0);
                        std::fill_n(h1, jn, 0.0);
                        std::fill_n(h2, jn, 0.0);
                    }
                    std::fill_n(t1, jn, 0.0);
                    std::fill_n(t2, jn, 0.0);
                    for (int k = col.begin; k < col.end; ++k)
                    {
                        const int mz = col.mz0 + (k - col.begin);
                        const double* __restrict cz = ph.cos_row(2, mz) + j0;
                        const double* __restrict sz = ph.sin_row(2, mz) + j0;
                        const double ar = kw[k] * sr[k];
                        const double ai = kw[k] * si[k];
                        const double m2 = mz;
                        // t = A (sin(k·r) S_r − cos(k·r) S_i)
#pragma omp simd
                        for (int j = 0; j < jn; ++j)
                        {
                            const double a = ar * cz[j] + ai * sz[j];
                            const double b_im = ar * sz[j] - ai * cz[j];
                            if constexpr (Forces)
                            {
                                const double t = pr[j] * b_im + pi[j] * a;
                                t1[j] += t;
                                t2[j] += m2 * t;
                            }
                            if constexpr (Sites)
                            {
                                // Sum q_j Re(exp(i k.r_j) conj(S)) = |S|², once per +/- pair.
                                const double p = pr[j] * a - pi[j] * b_im;
                                const double h = kvterm_[k] * p;
                                energy[j] += p;
                                h0[j] += h;
                                h1[j] += m2 * h;
                                h2[j] += m2 * m2 * h;
                            }
                        }
                    }
                    const double g0 = col.mx * b_[0][0] + col.my * b_[1][0];
                    const double g1 = col.mx * b_[0][1] + col.my * b_[1][1];
                    const double g2 = col.mx * b_[0][2] + col.my * b_[1][2];
                    const double c0 = b_[2][0];
                    const double c1 = b_[2][1];
                    const double c2 = b_[2][2];
                    if constexpr (Sites)
                    {
                        // k = g + m c. Expand h kk^T once per column using the
                        // three moments of h, for arbitrary reciprocal bases.
                        const double g[] = {g0, g1, g2};
                        const double c[] = {c0, c1, c2};
                        constexpr int row[] = {0, 1, 2, 0, 0, 1};
                        constexpr int col_index[] = {0, 1, 2, 1, 2, 2};
                        for (int d = 0; d < 6; ++d)
                        {
                            const int u = row[d];
                            const int v = col_index[d];
                            const double gg = g[u] * g[v];
                            const double gc = g[u] * c[v] + c[u] * g[v];
                            const double cc = c[u] * c[v];
#pragma omp simd
                            for (int j = 0; j < jn; ++j)
                                virial[d][j] += gg * h0[j] + gc * h1[j] + cc * h2[j];
                        }
                    }
                    if constexpr (Forces)
                    {
#pragma omp simd
                        for (int j = 0; j < jn; ++j)
                        {
                            ax[j] += g0 * t1[j] + c0 * t2[j];
                            ay[j] += g1 * t1[j] + c1 * t2[j];
                            az[j] += g2 * t1[j] + c2 * t2[j];
                        }
                    }
                }
                for (int j = 0; j < jn; ++j)
                {
                    const double s = K2 * q[j0 + j];
                    if constexpr (Forces)
                    {
                        fx[j0 + j] += s * ax[j];
                        fy[j0 + j] += s * ay[j];
                        fz[j0 + j] += s * az[j];
                    }
                    if constexpr (Sites)
                    {
                        sites[0][j0 + j] = .5 * s * energy[j];
                        for (int d = 0; d < 6; ++d)
                            sites[d + 1][j0 + j] = .5 * s * (virial[d][j] + (d < 3 ? energy[j] : 0.));
                    }
                }
            }
        }
    };
    if (sites.front().empty())
    {
        if (fx)
            gather.operator()<false, true>();
    }
    else if (fx)
        gather.operator()<true, true>();
    else
        gather.operator()<true, false>();
}

// T(k) = Σ_j q_j (k·u_j) e^{ik·r_j}; per column k·u = (m₀b₀ + m₁b₁)·u + m₂ b₂·u.
void EwaldSum::directional_factor(const EwaldPhases& ph, const StorageReal* q, const double* ux, const double* uy,
                                  const double* uz, int n, double* tr, double* ti) const
{
    const int n_columns = static_cast<int>(columns_.size());
    const int team = column_team_(n);
#pragma omp parallel for num_threads(team) if (team > 1) schedule(dynamic, 1)
    for (int c = 0; c < n_columns; ++c)
    {
        const Column col = columns_[c];
        for (int k = col.begin; k < col.end; ++k)
        {
            tr[k] = 0.0;
            ti[k] = 0.0;
        }
        alignas(64) double pr[kBlock];
        alignas(64) double pi[kBlock];
        alignas(64) double ar[kBlock];
        alignas(64) double ai[kBlock];
        alignas(64) double br[kBlock];
        alignas(64) double bi[kBlock];
        for (int j0 = 0; j0 < n; j0 += kBlock)
        {
            const int jn = std::min(kBlock, n - j0);
            column_phase(ph, col.mx, col.my, j0, jn, q, pr, pi);
            const double g0 = col.mx * b_[0][0] + col.my * b_[1][0];
            const double g1 = col.mx * b_[0][1] + col.my * b_[1][1];
            const double g2 = col.mx * b_[0][2] + col.my * b_[1][2];
#pragma omp simd
            for (int j = 0; j < jn; ++j)
            {
                const double u0 = ux[j0 + j];
                const double u1 = uy[j0 + j];
                const double u2 = uz[j0 + j];
                const double w = g0 * u0 + g1 * u1 + g2 * u2;
                const double v = b_[2][0] * u0 + b_[2][1] * u1 + b_[2][2] * u2;
                ar[j] = w * pr[j];
                ai[j] = w * pi[j];
                br[j] = v * pr[j];
                bi[j] = v * pi[j];
            }
            for (int k = col.begin; k < col.end; ++k)
            {
                const int mz = col.mz0 + (k - col.begin);
                const double m2 = mz;
                const double* __restrict cz = ph.cos_row(2, mz) + j0;
                const double* __restrict sz = ph.sin_row(2, mz) + j0;
                double re = 0.0;
                double im = 0.0;
#pragma omp simd reduction(+ : re, im)
                for (int j = 0; j < jn; ++j)
                {
                    const double xr = ar[j] + m2 * br[j];
                    const double xi = ai[j] + m2 * bi[j];
                    re += xr * cz[j] - xi * sz[j];
                    im += xr * sz[j] + xi * cz[j];
                }
                tr[k] += re;
                ti[k] += im;
            }
        }
    }
}

// The header's three sums per atom j, with c + i s = e^{ik·r_j}: each sum
// over k of a term times k is split per column as
// (m₀b₀ + m₁b₁) Σ term + b₂ Σ m₂ term.
void EwaldSum::add_curvature(const EwaldPhases& ph, const StorageReal* q, const double* ux, const double* uy,
                             const double* uz, int n, double volume, const double* sr, const double* si,
                             const double* tr, const double* ti, double* hx, double* hy, double* hz, double* lap,
                             double* gx, double* gy, double* gz) const
{
    const double K = qqrd2e_ * 4.0 * ATV::units::pi / volume;
    const double* __restrict kx = kx_.data();
    const double* __restrict ky = ky_.data();
    const double* __restrict kz = kz_.data();
    const double* __restrict kw = kw_.data();
    const AtomBlocks blocks(n);
    const int team = atom_team_(n);
#pragma omp parallel num_threads(team) if (team > 1)
    {
        int rank = 0;
        int size = 1;
#ifdef _OPENMP
        rank = omp_get_thread_num();
        size = omp_get_num_threads();
#endif
        int b0 = 0;
        int b1 = 0;
        team_range(blocks.count, rank, size, b0, b1);
        alignas(64) double pr[kBlock];
        alignas(64) double pi[kBlock];
        alignas(64) double ku0[kBlock];
        alignas(64) double ku2[kBlock];
        alignas(64) double h1[kBlock];
        alignas(64) double h2[kBlock];
        alignas(64) double g1[kBlock];
        alignas(64) double g2[kBlock];
        alignas(64) double ah[3][kBlock];
        alignas(64) double ag[3][kBlock];
        alignas(64) double al[kBlock];
        for (int b = b0; b < b1; ++b)
        {
            const int j0 = blocks.begin(b);
            const int jn = blocks.end(b) - j0;
            for (int d = 0; d < 3; ++d)
            {
                std::fill_n(ah[d], jn, 0.0);
                std::fill_n(ag[d], jn, 0.0);
            }
            std::fill_n(al, jn, 0.0);
            for (int j = 0; j < jn; ++j)
                ku2[j] = b_[2][0] * ux[j0 + j] + b_[2][1] * uy[j0 + j] + b_[2][2] * uz[j0 + j];
            for (const Column& col : columns_)
            {
                column_phase(ph, col.mx, col.my, j0, jn, nullptr, pr, pi);
                const double c0 = col.mx * b_[0][0] + col.my * b_[1][0];
                const double c1 = col.mx * b_[0][1] + col.my * b_[1][1];
                const double c2 = col.mx * b_[0][2] + col.my * b_[1][2];
                for (int j = 0; j < jn; ++j)
                    ku0[j] = c0 * ux[j0 + j] + c1 * uy[j0 + j] + c2 * uz[j0 + j];
                std::fill_n(h1, jn, 0.0);
                std::fill_n(h2, jn, 0.0);
                std::fill_n(g1, jn, 0.0);
                std::fill_n(g2, jn, 0.0);
                for (int k = col.begin; k < col.end; ++k)
                {
                    const int mz = col.mz0 + (k - col.begin);
                    const double m2 = mz;
                    const double* __restrict cz = ph.cos_row(2, mz) + j0;
                    const double* __restrict sz = ph.sin_row(2, mz) + j0;
                    const double k2 = kx[k] * kx[k] + ky[k] * ky[k] + kz[k] * kz[k];
                    const double w = kw[k];
                    const double wk2 = kw[k] * k2;
                    const double s_r = sr[k];
                    const double s_i = si[k];
                    const double t_r = tr[k];
                    const double t_i = ti[k];
#pragma omp simd
                    for (int j = 0; j < jn; ++j)
                    {
                        const double c = pr[j] * cz[j] - pi[j] * sz[j];
                        const double s = pr[j] * sz[j] + pi[j] * cz[j];
                        const double cs = c * s_r + s * s_i;
                        const double ku = ku0[j] + m2 * ku2[j];
                        const double hs = w * (c * t_r + s * t_i - ku * cs);
                        const double gs = wk2 * (s * s_r - c * s_i);
                        h1[j] += hs;
                        h2[j] += m2 * hs;
                        g1[j] += gs;
                        g2[j] += m2 * gs;
                        al[j] += wk2 * (q[j0 + j] - cs);
                    }
                }
                const double cc[3] = {c0, c1, c2};
                for (int d = 0; d < 3; ++d)
                {
                    const double e = b_[2][d];
#pragma omp simd
                    for (int j = 0; j < jn; ++j)
                    {
                        ah[d][j] += cc[d] * h1[j] + e * h2[j];
                        ag[d][j] += cc[d] * g1[j] + e * g2[j];
                    }
                }
            }
            for (int j = 0; j < jn; ++j)
            {
                const double a = 2.0 * K * q[j0 + j];
                hx[j0 + j] += a * ah[0][j];
                hy[j0 + j] += a * ah[1][j];
                hz[j0 + j] += a * ah[2][j];
                lap[j0 + j] += a * al[j];
                gx[j0 + j] += 2.0 * a * ag[0][j];
                gy[j0 + j] += 2.0 * a * ag[1][j];
                gz[j0 + j] += 2.0 * a * ag[2][j];
            }
        }
    }
}

void EwaldSum::reciprocal_energy_virial(const double* sr, const double* si, double volume, double& e_recip,
                                        double stress[6]) const
{
    const int ng = static_cast<int>(kx_.size());
    // Half-sphere prefactor 4π k_e / V (see rebuild() hemisphere filter).
    const double K = qqrd2e_ * 4.0 * ATV::units::pi / volume;
    const double* __restrict kx = kx_.data();
    const double* __restrict ky = ky_.data();
    const double* __restrict kz = kz_.data();
    const double* __restrict kw = kw_.data();
    const double* __restrict kvt = kvterm_.data();
    e_recip = 0;
    double s_xx = 0;
    double s_yy = 0;
    double s_zz = 0;
    double s_xy = 0;
    double s_xz = 0;
    double s_yz = 0;
    for (int k = 0; k < ng; ++k)
    {
        const double sk2 = sr[k] * sr[k] + si[k] * si[k];
        const double ug = K * kw[k] * sk2;
        e_recip += ug;
        const double vt = kvt[k];
        s_xx += ug * (1.0 + vt * kx[k] * kx[k]);
        s_yy += ug * (1.0 + vt * ky[k] * ky[k]);
        s_zz += ug * (1.0 + vt * kz[k] * kz[k]);
        s_xy += ug * (vt * kx[k] * ky[k]);
        s_xz += ug * (vt * kx[k] * kz[k]);
        s_yz += ug * (vt * ky[k] * kz[k]);
    }
    stress[0] = s_xx;
    stress[1] = s_yy;
    stress[2] = s_zz;
    stress[3] = s_xy;
    stress[4] = s_xz;
    stress[5] = s_yz;
}

void EwaldSum::clear() noexcept
{
    std::vector<double>().swap(kx_);
    std::vector<double>().swap(ky_);
    std::vector<double>().swap(kz_);
    std::vector<double>().swap(kw_);
    std::vector<double>().swap(kvterm_);
    std::vector<Column>().swap(columns_);
    mmax_ = {0, 0, 0};
}

std::size_t EwaldSum::memory_bytes() const noexcept
{
    return (kx_.capacity() + ky_.capacity() + kz_.capacity() + kw_.capacity() + kvterm_.capacity()) * sizeof(double) +
           columns_.capacity() * sizeof(Column);
}

} // namespace ATV::longrange
