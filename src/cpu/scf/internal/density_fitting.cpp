/// @file cpu/scf/internal/density_fitting.cpp
/// @brief internal::DensityFitting — RI-J / RI-JK workspace construction
///        and the fitted J/K contractions. @see density_fitting.h for the
///        conventions and the DOI trail (Vahtras 1993; Weigend 2002/2006).

#include "atomiverse/cpu/scf/internal/density_fitting.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/cart.h"
#include "atomiverse/cpu/scf/internal/basis_workspace.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rys_eri.h"

namespace ATV::cpu::scf::internal
{

namespace
{

// Unit zero-exponent s dummy shell: exp(-0·r²)·1 is the constant
// function 1, so a 4-center quartet with this shell on one ket slot evaluates
// the 3-center Coulomb integral (μν|P) exactly (the usual 3c2e construction).
// Coefficient 1, not normalized (a zero-exponent Gaussian has no
// finite norm); centered on its partner so every center difference the kernel
// forms is 0.
struct DummyS
{
    double zero = 0.0;
    double one = 1.0;
    native::ShellBlock block(const double center[3]) const
    {
        native::ShellBlock b{};
        b.n_prim = 1;
        b.alpha = &zero;
        b.coeff = &one;
        b.center[0] = center[0];
        b.center[1] = center[1];
        b.center[2] = center[2];
        b.l = 0;
        b.n_cart = 1;
        b.ao_start = 0;
        return b;
    }
};

// Contracted same-center Cartesian overlap of two components of one aux
// shell block (needed to self-normalize the spherical aux columns the
// same way internal::IntegralWorkspace::c2s does for the orbital basis).
double intra_block_overlap(const native::ShellBlock& b, const int ang_i[3], const int ang_k[3])
{
    double s = 0.0;
    for (int p = 0; p < b.n_prim; ++p)
    {
        for (int q = 0; q < b.n_prim; ++q)
        {
            s += b.coeff[p] * b.coeff[q] *
                 native::overlap_prim_3d(ang_i, ang_k, b.alpha[p], b.center, b.alpha[q], b.center);
        }
    }
    return s;
}

/// Spherical columns of one shell block, unit-normalized in its Cartesian overlap.
RealMatrix normalized_transform(const native::ShellBlock& b, const CartToSph& tables)
{
    const auto& m = tables.block(b.l);
    const int nc = b.n_cart;
    const int ns = 2 * b.l + 1;
    int ang[kMaxNCart][3];
    fill_cart_comps(b.l, ang);
    RealMatrix S_blk = xt::zeros<double>({static_cast<std::size_t>(nc), static_cast<std::size_t>(nc)});
    for (int i = 0; i < nc; ++i)
    {
        for (int k = 0; k <= i; ++k)
        {
            const double v = intra_block_overlap(b, ang[i], ang[k]);
            S_blk(i, k) = v;
            S_blk(k, i) = v;
        }
    }
    RealMatrix C = xt::zeros<double>({static_cast<std::size_t>(nc), static_cast<std::size_t>(ns)});
    for (int j = 0; j < ns; ++j)
    {
        std::vector<double> v(static_cast<std::size_t>(nc));
        for (int i = 0; i < nc; ++i)
            v[static_cast<std::size_t>(i)] = m(i, j) / std::sqrt(S_blk(i, i));
        double nrm2 = 0.0;
        for (int i = 0; i < nc; ++i)
        {
            for (int k = 0; k < nc; ++k)
                nrm2 += v[static_cast<std::size_t>(i)] * S_blk(i, k) * v[static_cast<std::size_t>(k)];
        }
        const double inv = 1.0 / std::sqrt(nrm2);
        for (int i = 0; i < nc; ++i)
            C(i, j) = v[static_cast<std::size_t>(i)] * inv;
    }
    return C;
}

/// (P|Q) over the spherical auxiliary functions.
RealMatrix coulomb_metric(const std::vector<native::ShellBlock>& aux_blocks, const std::vector<RealMatrix>& aux_c2s,
                          const std::vector<int>& aux_sph_start, int n_aux)
{
    const DummyS dummy;
    RealMatrix V = xt::zeros<double>({static_cast<std::size_t>(n_aux), static_cast<std::size_t>(n_aux)});
    for (std::size_t ip = 0; ip < aux_blocks.size(); ++ip)
    {
        const auto& P = aux_blocks[ip];
        const auto Pd = dummy.block(P.center);
        for (std::size_t iq = 0; iq <= ip; ++iq)
        {
            const auto& Q = aux_blocks[iq];
            const auto Qd = dummy.block(Q.center);
            std::vector<double> buf(static_cast<std::size_t>(P.n_cart * Q.n_cart), 0.0);
            native::rys_eri_block(P, Pd, Q, Qd, buf.data());
            auto blk = xt::adapt(
                buf.data(), static_cast<std::size_t>(P.n_cart) * Q.n_cart, xt::no_ownership(),
                std::vector<std::size_t>{static_cast<std::size_t>(P.n_cart), static_cast<std::size_t>(Q.n_cart)});
            // (P.n_cart × Q.n_cart) → spherical sandwich on both sides.
            const RealMatrix sph =
                xt::linalg::dot(xt::transpose(aux_c2s[ip]), RealMatrix(xt::linalg::dot(blk, aux_c2s[iq])));
            const int np = 2 * P.l + 1;
            const int nq = 2 * Q.l + 1;
            for (int a = 0; a < np; ++a)
            {
                for (int c = 0; c < nq; ++c)
                {
                    V(aux_sph_start[ip] + a, aux_sph_start[iq] + c) = sph(a, c);
                    V(aux_sph_start[iq] + c, aux_sph_start[ip] + a) = sph(a, c);
                }
            }
        }
    }
    return V;
}

void check_metric_condition(const RealMatrix& L, double threshold)
{
    double dmin = L(0, 0);
    double dmax = L(0, 0);
    for (int i = 0; i < static_cast<int>(L.shape(0)); ++i)
    {
        const double d = L(i, i);
        if (!std::isfinite(d) || d <= 0.0)
        {
            dmin = 0.0;
        }
        else
        {
            dmin = std::min(dmin, d);
            dmax = std::max(dmax, d);
        }
    }
    if (dmin * dmin < threshold * dmax * dmax)
    {
        throw std::runtime_error("internal::DensityFitting: auxiliary Coulomb metric is "
                                 "near-singular (Cholesky pivot ratio " +
                                 std::to_string(dmin * dmin / (dmax * dmax)) + " below lindep_threshold " +
                                 std::to_string(threshold) + ") — linearly dependent auxiliary functions.");
    }
}

/// sqrt(max |(AB|AB)|)
double schwarz_bound(const native::ShellBlock& A, const native::ShellBlock& Bb)
{
    const int nab = A.n_cart * Bb.n_cart;
    std::vector<double> qb(static_cast<std::size_t>(nab) * nab, 0.0);
    native::rys_eri_block(A, Bb, A, Bb, qb.data());
    double qmax = 0.0;
    for (int ab = 0; ab < nab; ++ab)
        qmax = std::max(qmax, std::fabs(qb[static_cast<std::size_t>(ab) * nab + static_cast<std::size_t>(ab)]));
    return std::sqrt(qmax);
}

/// Whitening acts independently on AO pairs. Pack one block triangle
/// and omit pairs screened for every auxiliary block. Keep the original
/// Schwarz threshold and per-block screen of the caller. Within diagonal shell
/// blocks retain both independently evaluated entries to preserve roundoff
/// in the SCF trajectory.
/// @param offsets First entry of every block pair (written).
/// @return The two AO-pair rows, (mu, nu) and (nu, mu), of every entry.
std::vector<std::pair<int, int>> retained_pairs(const std::vector<native::ShellBlock>& orb_blocks,
                                                const std::vector<std::pair<int, int>>& pairs,
                                                const std::vector<double>& q_pair, double max_aux, double threshold,
                                                int n_ao, std::vector<std::size_t>& offsets)
{
    std::vector<std::pair<int, int>> indices;
    for (std::size_t ip = 0; ip < pairs.size(); ++ip)
    {
        offsets[ip] = indices.size();
        if (q_pair[ip] * max_aux < threshold)
            continue;
        const auto [bi, bj] = pairs[ip];
        const auto& a = orb_blocks[bi];
        const auto& b = orb_blocks[bj];
        for (int ia = 0; ia < a.n_cart; ++ia)
        {
            for (int ib = 0; ib < b.n_cart; ++ib)
            {
                const int mu = a.ao_start + ia;
                const int nu = b.ao_start + ib;
                const int mn = mu * n_ao + nu;
                indices.emplace_back(mn, bi == bj ? mn : nu * n_ao + mu);
            }
        }
    }
    return indices;
}

} // namespace

DensityFitting::DensityFitting(const std::vector<native::Shell>& orbital_shells, const std::vector<native::Atom>& atoms,
                               AuxBasis aux, double lindep_threshold)
    : lindep_threshold_(lindep_threshold)
{
    if (orbital_shells.empty() || atoms.empty())
    {
        throw std::runtime_error("internal::DensityFitting: empty orbital shell list or atom "
                                 "list.");
    }

    // ── Auxiliary shells (throws for elements without a JKFIT row) ────
    AtomList aux_atoms;
    aux_atoms.atoms = atoms;
    const ShellList aux_list(aux_atoms, aux);
    const auto aux_blocks = blocks_from_shells(aux_list.shells);
    const auto orb_blocks = blocks_from_shells(orbital_shells);

    n_ao_ = static_cast<int>(orbital_shells.size());
    n_aux_ = 0;
    for (const auto& b : aux_blocks)
        n_aux_ += 2 * b.l + 1;

    // ── Spherical transform per aux block, self-normalized in the aux
    //    Cartesian overlap metric (mirrors internal::IntegralWorkspace::c2s: the engine
    //    primitive-normalizes but does not unit-normalize contractions).
    //    def2-universal-jkfit is a spherical basis family — fitting in
    //    the raw Cartesian aux span would span extra lower-l functions and give
    //    other numbers (see density_fitting.h).
    const CartToSph c2s_tables;
    std::vector<RealMatrix> aux_c2s(aux_blocks.size());
    std::vector<int> aux_sph_start(aux_blocks.size());
    {
        int col = 0;
        for (std::size_t ib = 0; ib < aux_blocks.size(); ++ib)
        {
            const auto& b = aux_blocks[ib];
            aux_c2s[ib] = normalized_transform(b, c2s_tables);
            aux_sph_start[ib] = col;
            col += 2 * b.l + 1;
        }
    }

    const DummyS dummy;
    const auto t_v = LogClock::now();

    // ── 2-center Coulomb metric V_PQ = (P|Q), spherical aux basis ─────
    V_ = coulomb_metric(aux_blocks, aux_c2s, aux_sph_start, n_aux_);

    ATV_DEBUG("[df] 2-center metric ms={:.1f}", elapsed_ms(t_v));
    const auto t_chol = LogClock::now();

    // ── Cholesky V = L·Lᵀ → whitening factor W = L⁻¹ ──────────────────
    try
    {
        W_ = xt::linalg::cholesky(V_);
    }
    catch (const std::exception& e)
    {
        throw std::runtime_error(std::string("internal::DensityFitting: Cholesky of the "
                                             "auxiliary Coulomb metric failed (metric not "
                                             "positive definite — linearly dependent auxiliary "
                                             "functions?): ") +
                                 e.what());
    }
    check_metric_condition(W_, lindep_threshold_);
    // Cholesky clears the upper triangle. Invert L in place, avoiding
    // a second factorization and a dense identity right-hand side.
    int info = 0;
    dtrtri_("L", "N", &n_aux_, W_.data(), &n_aux_, &info);
    if (info != 0)
    {
        throw std::runtime_error("internal::DensityFitting: auxiliary Cholesky factor inversion failed");
    }
    ATV_DEBUG("[df] cholesky+whiten ms={:.1f}", elapsed_ms(t_chol));
    const auto t_3c = LogClock::now();

    // ── 3-center (μν|P) → spherical aux index → B = (μν|Q) · Wᵀ ───────
    const std::size_t n2 = static_cast<std::size_t>(n_ao_) * static_cast<std::size_t>(n_ao_);
    if (n2 > std::numeric_limits<int>::max())
        throw std::overflow_error("DensityFitting: AO pair count exceeds BLAS integer range");

    // Canonical orbital block pairs (bi >= bj); each pair writes a
    // disjoint set of (μν) rows of M3, so the pair loop is race-free.
    std::vector<std::pair<int, int>> pairs;
    const int n_orb_blocks = static_cast<int>(orb_blocks.size());
    pairs.reserve(static_cast<std::size_t>(n_orb_blocks) * static_cast<std::size_t>(n_orb_blocks + 1) / 2);
    for (int bi = 0; bi < n_orb_blocks; ++bi)
    {
        for (int bj = 0; bj <= bi; ++bj)
            pairs.emplace_back(bi, bj);
    }

    // Cauchy-Schwarz prescreen: |(μν|P)| ≤ Q_AB·Q_P with
    // Q_AB = √max|(AB|AB)| and Q_P = √max(P|P). Exponentially decaying
    // bra pairs drop out for EVERY auxiliary block; the 1e-11 Hartree
    // product threshold perturbs the fitted energy far below the 50 μHa
    // regression gate.
    constexpr double kSchwarzThr = 1e-11;
    std::vector<double> q_pair(pairs.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t ip = 0; ip < static_cast<std::ptrdiff_t>(pairs.size()); ++ip)
    {
        const auto& A = orb_blocks[static_cast<std::size_t>(pairs[static_cast<std::size_t>(ip)].first)];
        const auto& Bb = orb_blocks[static_cast<std::size_t>(pairs[static_cast<std::size_t>(ip)].second)];
        q_pair[static_cast<std::size_t>(ip)] = schwarz_bound(A, Bb);
    }
    std::vector<double> q_aux(aux_blocks.size(), 0.0);
    double max_aux = 0.0;
    for (std::size_t ipb = 0; ipb < aux_blocks.size(); ++ipb)
    {
        const auto& P = aux_blocks[ipb];
        const auto Pd = dummy.block(P.center);
        q_aux[ipb] = schwarz_bound(P, Pd);
        max_aux = std::max(max_aux, q_aux[ipb]);
    }

    std::vector<std::size_t> offsets(pairs.size());
    pair_rows_ = retained_pairs(orb_blocks, pairs, q_pair, max_aux, kSchwarzThr, n_ao_, offsets);
    RealMatrix M3 = xt::zeros<double>({pair_rows_.size(), static_cast<std::size_t>(n_aux_)});

#pragma omp parallel for schedule(dynamic)
    for (std::ptrdiff_t ipair = 0; ipair < static_cast<std::ptrdiff_t>(pairs.size()); ++ipair)
    {
        const auto& A = orb_blocks[static_cast<std::size_t>(pairs[static_cast<std::size_t>(ipair)].first)];
        const auto& Bb = orb_blocks[static_cast<std::size_t>(pairs[static_cast<std::size_t>(ipair)].second)];
        const int na = A.n_cart;
        const int nb = Bb.n_cart;
        const double q_ab = q_pair[static_cast<std::size_t>(ipair)];
        if (q_ab * max_aux < kSchwarzThr)
            continue;
        std::vector<double> buf;
        for (std::size_t ipb = 0; ipb < aux_blocks.size(); ++ipb)
        {
            if (q_ab * q_aux[ipb] < kSchwarzThr)
                continue;
            const auto& P = aux_blocks[ipb];
            const auto Pd = dummy.block(P.center);
            const int ncp = P.n_cart;
            buf.assign(static_cast<std::size_t>(na) * nb * ncp, 0.0);
            native::rys_eri_block(A, Bb, P, Pd, buf.data());
            // Spherical transform of the aux index + scatter, fused as
            // plain loops (no per-call heap temporaries — this triple
            // loop runs once per surviving (pair, aux-block)).
            const RealMatrix& C = aux_c2s[ipb];
            const int ns = 2 * P.l + 1;
            const int q0 = aux_sph_start[ipb];
            auto packed = offsets[static_cast<std::size_t>(ipair)];
            for (int ia = 0; ia < na; ++ia)
            {
                for (int ib = 0; ib < nb; ++ib, ++packed)
                {
                    const double* row = buf.data() + static_cast<std::size_t>(ia * nb + ib) * ncp;
                    for (int q = 0; q < ns; ++q)
                    {
                        double v = 0.0;
                        for (int c = 0; c < ncp; ++c)
                            v += row[c] * C(c, q);
                        M3(packed, static_cast<std::size_t>(q0) + q) = v;
                    }
                }
            }
        }
    }

    ATV_DEBUG("[df] 3-center integrals ms={:.1f}", elapsed_ms(t_3c));
    const auto t_gemm = LogClock::now();

    const int rows = static_cast<int>(pair_rows_.size());
    coulomb_pairs_ = RealMatrix::from_shape(M3.shape());
    linalg::internal::gemm('N', 'T', rows, n_aux_, n_aux_, 1.0, M3.data(), rows, W_.data(), n_aux_, 0.0,
                           coulomb_pairs_.data(), rows);
    M3 = RealMatrix{};

    // Whitening mixes only auxiliary functions. A pair absent from
    // pair_rows_ is exactly zero for every P, including its reflection.
    support_.assign((n_ao_ + kTile - 1) / kTile, {n_ao_, 0});
    for (const auto& [mn, nm] : pair_rows_)
    {
        for (const int pair : {mn, nm})
        {
            auto& span = support_[pair / n_ao_ / kTile];
            const int nu = pair % n_ao_;
            span.begin = std::min(span.begin, nu);
            span.end = std::max(span.end, nu + 1);
        }
    }
    if (std::ranges::all_of(support_, [&](Support span) { return span.begin == 0 && span.end == n_ao_; }))
        support_.clear();

    // Restore contiguous symmetric slices for exchange and RI-MP2.
    B_ = RealMatrix::from_shape({n2, static_cast<std::size_t>(n_aux_)});
#pragma omp parallel for schedule(static)
    for (int q = 0; q < n_aux_; ++q)
    {
        double* slice = B_.data() + static_cast<std::size_t>(q) * n2;
        std::fill_n(slice, n2, 0.0);
        for (std::size_t r = 0; r < pair_rows_.size(); ++r)
        {
            const auto [mn, nm] = pair_rows_[r];
            slice[mn] = slice[nm] = coulomb_pairs_(r, q);
        }
    }
    ATV_DEBUG("[df] B contraction ms={:.1f}", elapsed_ms(t_gemm));
}

RealMatrix DensityFitting::j_fitted(const RealMatrix& P_total) const
{
    const auto n = static_cast<std::size_t>(n_ao_);
    if (P_total.shape(0) != n || P_total.shape(1) != n)
        throw std::invalid_argument("DensityFitting::j_fitted: expected square AO density");
    // Write B = R F, where R scatters each retained factor row to its
    // dense AO pair and its reflection. J = R F Fᵀ Rᵀ P needs two passes
    // over F only. Within diagonal shell blocks each row is stored once
    // per orientation, so Rᵀ must not double those density entries.
    const int rows = static_cast<int>(pair_rows_.size());
    RealVector pairs = RealVector::from_shape({pair_rows_.size()});
    for (int r = 0; r < rows; ++r)
    {
        const auto [mn, nm] = pair_rows_[r];
        pairs(r) = P_total(mn / n_ao_, mn % n_ao_) + (mn == nm ? 0.0 : P_total(mn % n_ao_, mn / n_ao_));
    }
    RealVector gamma = RealVector::from_shape({static_cast<std::size_t>(n_aux_)});
    const int inc = 1;
    const double one = 1.0;
    const double zero = 0.0;
    dgemv_("T", &rows, &n_aux_, &one, coulomb_pairs_.data(), &rows, pairs.data(), &inc, &zero, gamma.data(), &inc);
    dgemv_("N", &rows, &n_aux_, &one, coulomb_pairs_.data(), &rows, gamma.data(), &inc, &zero, pairs.data(), &inc);
    RealMatrix result = xt::zeros<double>({n, n});
    for (int r = 0; r < rows; ++r)
    {
        const auto [mn, nm] = pair_rows_[r];
        result(mn / n_ao_, mn % n_ao_) = result(nm / n_ao_, nm % n_ao_) = pairs(r);
    }
    return result;
}

RealMatrix DensityFitting::k_fitted(const RealMatrix& C_occ) const
{
    return k_signed_(C_occ, static_cast<int>(C_occ.shape()[1]));
}

RealMatrix DensityFitting::k_signed_(const RealMatrix& C, int n_pos) const
{
    const auto n = static_cast<std::size_t>(n_ao_);
    const auto naux = static_cast<std::size_t>(n_aux_);
    const std::size_t ncol = C.shape()[1];
    RealMatrix K = xt::zeros<double>({n, n});
    if (ncol == 0 || naux == 0)
        return K;
    if (C.shape()[0] != n)
        throw std::invalid_argument("DensityFitting::k_fitted: coefficient rows != n_ao");
    // Auxiliary panel contractions (Weigend 2002 exchange):
    //   S = Xᵀ C, with X the (n, n·nb) column-major view of the block's
    //   contiguous B columns, X(ν, μ + n P) = B^P_μν, so
    //   S(μ + n P, i) = Σ_ν B^P_μν C_νi = T^P_μi;
    //   the same memory read as Z (n, nb·ncol), Z(μ, P + nb i) = T^P_μi,
    //   gives K ±= Z Zᵀ = Σ_P T^P (T^P)ᵀ over the positive / negative
    //   column ranges i < n_pos / i ≥ n_pos.
    // Keep the half-transform near cache size for immediate reuse by SYRK.
    constexpr std::size_t kBufferDoubles = static_cast<std::size_t>(1) << 18;
    const std::size_t nb_block = std::min(naux, std::max<std::size_t>(1, kBufferDoubles / (n * ncol)));
    const int in = static_cast<int>(n);
    const int ic = static_cast<int>(ncol);
    const int n_neg = ic - n_pos;
    int workers = 1;
    workers = std::min(omp_get_max_threads(), static_cast<int>((naux + nb_block - 1) / nb_block));
    std::vector<RealMatrix> partial(workers);
    for (auto& block : partial)
        block = xt::zeros<double>({n, n});
    auto scratch = RealVector::from_shape({n * nb_block * ncol * workers});
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int worker = 0; worker < workers; ++worker)
    {
        auto* S = scratch.data() + worker * n * nb_block * ncol;
        auto& sum = partial[worker];
        // Divide slices before blocking so the last panel does not leave
        // one worker with an extra full panel.
        const auto end = (worker + 1) * naux / workers;
        for (std::size_t p0 = worker * naux / workers; p0 < end; p0 += nb_block)
        {
            const int nb = static_cast<int>(std::min(nb_block, end - p0));
            const int rows = in * nb;
            const auto* B = B_.data() + p0 * n * n;
            if (support_.empty())
            {
                linalg::internal::gemm('T', 'N', rows, ic, in, 1.0, B, in, C.data(), in, 0.0, S, rows);
            }
            else
            {
                for (int p = 0; p < nb; ++p)
                {
                    for (int mu = 0; mu < in; mu += kTile)
                    {
                        const auto [first, last] = support_[mu / kTile];
                        const int width = std::min(kTile, in - mu);
                        const int row = p * in + mu;
                        if (first >= last)
                        {
                            for (int i = 0; i < ic; ++i)
                                std::fill_n(S + i * static_cast<std::size_t>(rows) + row, width, 0.0);
                            continue;
                        }
                        linalg::internal::gemm('T', 'N', width, ic, last - first, 1.0, B + row * n + first, in,
                                               C.data() + first, in, 0.0, S + row, rows);
                    }
                }
            }
            if (n_pos > 0)
                linalg::internal::syrk_lower('N', in, nb * n_pos, 1.0, S, in, 1.0, sum.data(), in);
            if (n_neg > 0)
            {
                linalg::internal::syrk_lower('N', in, nb * n_neg, -1.0, S + static_cast<std::size_t>(rows) * n_pos, in,
                                             1.0, sum.data(), in);
            }
        }
    }
    for (const auto& sum : partial)
        K += sum;
    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = mu + 1; nu < n; ++nu)
            K(mu, nu) = K(nu, mu);
    }
    return K;
}

RealMatrix DensityFitting::k_fitted_from_density(const RealMatrix& P) const
{
    const auto n = static_cast<std::size_t>(n_ao_);
    auto ew = xt::linalg::eigh(P);
    const auto& lam = std::get<0>(ew);
    const auto& U = std::get<1>(ew);
    double amax = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        amax = std::max(amax, std::fabs(lam(i)));
    const double eps = 1e-14 * amax;
    std::vector<std::size_t> cols;
    int n_pos = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (lam(i) > eps)
        {
            cols.push_back(i);
            ++n_pos;
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        if (lam(i) < -eps)
            cols.push_back(i);
    }
    // One pass over B: K = K[C+] − K[C−] with C± = √|λ±| v±.
    RealMatrix C = xt::zeros<double>({n, cols.size()});
    for (std::size_t c = 0; c < cols.size(); ++c)
    {
        const double sc = std::sqrt(std::fabs(lam(cols[c])));
        for (std::size_t r = 0; r < n; ++r)
            C(r, c) = sc * U(r, cols[c]);
    }
    return k_signed_(C, n_pos);
}

} // namespace ATV::cpu::scf::internal
