/// @file cpu/linalg/internal/diis_mixer.cpp
/// CDIIS with physical history slots and a bordered linear solve.
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"

#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::linalg::internal
{
namespace
{
void finite(const RealMatrix& a)
{
    if (!a.size() || !std::all_of(a.data(), a.data() + a.size(), [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("CDIIS: nonempty finite matrices required");
}
void square(const RealMatrix& a, std::size_t n)
{
    if (a.shape(0) != n || a.shape(1) != n)
        throw std::invalid_argument("CDIIS: incompatible square AO matrices");
    finite(a);
}
double inner(const RealMatrix& a, const RealMatrix& b)
{
    return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
}
} // namespace

RealVector cdiis_coefficients(const RealMatrix& gram, RealVector* eigenvalues, bool* projected)
{
    const auto m = gram.shape(0);
    square(gram, m);
    const int n = static_cast<int>(m + 1);
    RealMatrix h = xt::zeros<double>({m + 1, m + 1});
    for (std::size_t i = 0; i < m; ++i)
    {
        h(0, i + 1) = h(i + 1, 0) = 1.;
        for (std::size_t j = 0; j < m; ++j)
            h(i + 1, j + 1) = gram(i, j);
    }
    RealMatrix a = h;
    RealMatrix v = xt::zeros<double>({m + 1, m + 1});
    RealVector w = xt::zeros<double>({m + 1});
    std::vector<int> support(2 * (m + 1));
    const char job = 'V';
    const char range = 'A';
    const char lower = 'L';
    const double zero = 0.;
    const int izero = 0;
    const int query = -1;
    int found = 0;
    int info = 0;
    int iw = 0;
    double worksize = 0.;
    dsyevr_(&job, &range, &lower, &n, a.data(), &n, &zero, &zero, &izero, &izero, &zero, &found, w.data(), v.data(), &n,
            support.data(), &worksize, &query, &iw, &query, &info);
    if (info || !(worksize >= 26 * n && worksize <= std::numeric_limits<int>::max()) || iw < 10 * n)
        throw std::runtime_error("CDIIS: DSYEVR workspace query failed");
    const int nw = static_cast<int>(worksize);
    std::vector<double> work(nw);
    std::vector<int> iwork(iw);
    dsyevr_(&job, &range, &lower, &n, a.data(), &n, &zero, &zero, &izero, &izero, &zero, &found, w.data(), v.data(), &n,
            support.data(), work.data(), &nw, iwork.data(), &iw, &info);
    if (info < 0)
        throw std::runtime_error("CDIIS: invalid DSYEVR argument " + std::to_string(-info));
    const auto valid = [&] {
        const auto ok = [](double x) { return std::isfinite(x); };
        return w.size() == m + 1 && v.shape() == h.shape() && std::ranges::all_of(w, ok) &&
               std::all_of(v.data(), v.data() + v.size(), ok);
    };
    if (info || found != n || !valid())
    {
        // DSYEVR can fail on clustered near-zero modes even with found == n.
        // Retry with divide and conquer on H, never its overwritten scratch.
        try
        {
            std::tie(w, v) = xt::linalg::eigh(h);
            if (!valid())
                throw std::runtime_error("incomplete or nonfinite eigenpairs");
        }
        catch (const std::exception& error)
        {
            throw std::runtime_error("CDIIS: DSYEVR info=" + std::to_string(info) + ", found=" + std::to_string(found) +
                                     "; DSYEVD: " + error.what());
        }
    }
    const bool dependent = std::ranges::any_of(w, [](double x) { return std::abs(x) < 1e-14; });
    RealMatrix rhs = xt::zeros<double>({m + 1, std::size_t{1}});
    rhs(0, 0) = 1.;
    RealMatrix c;
    if (dependent)
    {
        c = xt::zeros<double>({m + 1, std::size_t{1}});
        for (int k = 0; k < n; ++k)
        {
            if (std::abs(w(k)) > 1e-14)
            {
                for (int i = 0; i < n; ++i)
                    c(i, 0) += (v(i, k) / w(k)) * v(0, k);
            }
        }
    }
    else
    {
        c = xt::linalg::solve(h, rhs);
    }
    RealVector result = xt::zeros<double>({m});
    for (std::size_t i = 0; i < m; ++i)
    {
        result(i) = c(i + 1, 0);
        if (!std::isfinite(result(i)))
            throw std::runtime_error("CDIIS: nonfinite coefficients");
    }
    if (eigenvalues)
        *eigenvalues = std::move(w);
    if (projected)
        *projected = dependent;
    return result;
}

DIISMixer::DIISMixer(int max_vectors, double relative_shift) : DIISMixer(max_vectors, 0, 0)
{
    if (!std::isfinite(relative_shift) || relative_shift < 0.)
        throw std::invalid_argument("DIIS: invalid relative Gram shift");
    source_ = false;
    relative_shift_ = relative_shift;
}

DIISMixer::DIISMixer(int max_vectors, int rollback, double damp)
    : max_vectors_(max_vectors), rollback_(rollback), damp_(damp)
{
    if (max_vectors < 1 || rollback < 0 || rollback > max_vectors || !std::isfinite(damp))
        throw std::invalid_argument("CDIIS: invalid depth, rollback or damping");
}

void DIISMixer::prepare(std::size_t n, std::size_t r)
{
    if (!n || !r || r > n || n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("CDIIS: invalid workspace dimensions");
    work_left_.resize({r, n});
    work_right_.resize({r, n});
    work_square_.resize({r, r});
    if (!source_ && !channels_ && (fa_.empty() || fa_[0].shape(0) != n || ea_[0].shape(0) != r))
        prepare_history(n, r, 1);
}

void DIISMixer::prepare_history(std::size_t n, std::size_t r, int channels)
{
    const auto depth = static_cast<std::size_t>(max_vectors_);
    fa_.resize(depth);
    ea_.resize(depth);
    if (channels == 2)
    {
        fb_.resize(depth);
        eb_.resize(depth);
    }
    for (std::size_t i = 0; i < depth; ++i)
    {
        fa_[i].resize({n, n});
        ea_[i].resize({r, r});
        if (channels == 2)
        {
            fb_[i].resize({n, n});
            eb_[i].resize({r, r});
        }
    }
    gram_.resize({depth, depth});
    bordered_.resize({depth + 1, depth + 1});
    coefficients_.resize({depth + 1});
    pivots_.resize(depth + 1);
}

RealMatrix DIISMixer::error(const RealMatrix& f, const RealMatrix& p, const RealMatrix& s, const RealMatrix* x)
{
    DIISMixer workspace(1, 0, 0);
    RealMatrix e;
    workspace.error_into(f, p, s, x, e);
    return e;
}

void DIISMixer::error_into(const RealMatrix& F, const RealMatrix& P, const RealMatrix& S, const RealMatrix* X,
                           RealMatrix& result)
{
    const auto n = F.shape(0);
    const auto r = X ? X->shape(1) : n;
    square(F, n);
    square(P, n);
    square(S, n);
    if (X)
    {
        if (X->shape(0) != n || !r || r > n)
            throw std::invalid_argument("CDIIS: invalid X shape");
        finite(*X);
    }
    prepare(n, r);
    const int ni = static_cast<int>(n);
    const int ri = static_cast<int>(r);
    if (X)
    {
        // Xᵀ S P F X, multiplied from the left. Explicit column-major strides
        // avoid transpose materialization and copies.
        cdiis_product('T', 'N', ri, ni, ni, X->data(), ni, S.data(), ni, work_left_.data(), ri);
        cdiis_product('N', 'N', ri, ni, ni, work_left_.data(), ri, P.data(), ni, work_right_.data(), ri);
        cdiis_product('N', 'N', ri, ni, ni, work_right_.data(), ri, F.data(), ni, work_left_.data(), ri);
        cdiis_product('N', 'N', ri, ri, ni, work_left_.data(), ri, X->data(), ni, work_square_.data(), ri);
    }
    else
    {
        cdiis_product('N', 'N', ni, ni, ni, S.data(), ni, P.data(), ni, work_left_.data(), ni);
        cdiis_product('N', 'N', ni, ni, ni, work_left_.data(), ni, F.data(), ni, work_square_.data(), ni);
    }
    finite(work_square_);
    result.resize({r, r});
    for (std::size_t j = 0; j < r; ++j)
    {
        for (std::size_t i = 0; i < r; ++i)
            result.data()[i + r * j] = work_square_.data()[j + r * i] - work_square_.data()[i + r * j];
    }
    finite(result);
}

RealMatrix DIISMixer::working_fock(const RealMatrix& F, const RealMatrix& X, RealMatrix out)
{
    const auto n = F.shape(0);
    const auto r = X.shape(1);
    square(F, n);
    if (X.shape(0) != n || !r || r > n)
        throw std::invalid_argument("CDIIS: invalid X shape");
    finite(X);
    prepare(n, r);
    const int ni = static_cast<int>(n);
    const int ri = static_cast<int>(r);
    cdiis_product('T', 'N', ri, ni, ni, X.data(), ni, F.data(), ni, work_left_.data(), ri);
    out.resize({r, r});
    cdiis_product('N', 'N', ri, ri, ni, work_left_.data(), ri, X.data(), ni, out.data(), ri);
    finite(out);
    return out;
}

std::pair<RealMatrix, RealMatrix> DIISMixer::step(const RealMatrix& F_alpha, const RealMatrix& e_alpha,
                                                  const RealMatrix& F_beta, const RealMatrix& e_beta,
                                                  const RealMatrix* previous_alpha, const RealMatrix* previous_beta)
{
    return update(F_alpha, e_alpha, &F_beta, &e_beta, previous_alpha, previous_beta);
}
RealMatrix DIISMixer::step(const RealMatrix& F, const RealMatrix& e, const RealMatrix* previous)
{
    return update(F, e, nullptr, nullptr, previous, nullptr).first;
}

void DIISMixer::step_in_place(RealMatrix& f, const RealMatrix& e)
{
    if (source_ || fa_.empty())
        throw std::invalid_argument("DIIS: prepare a chronological mixer before in-place extrapolation");
    update_chronological_(f, e, nullptr, nullptr);
}

void DIISMixer::update_chronological_(RealMatrix& f, const RealMatrix& e, RealMatrix* b, const RealMatrix* eb)
{
    const int channels = b ? 2 : 1;
    if ((channels_ && channels != channels_) || f.shape() != fa_.front().shape() || e.shape() != ea_.front().shape() ||
        (b && (b->shape() != f.shape() || eb->shape() != e.shape())))
        throw std::invalid_argument("DIIS: reset before changing channel count or dimensions");
    channels_ = channels;
    // Record the physical matrices before overwriting the caller's Fock.
    const int slot = head_;
    std::copy_n(f.data(), f.size(), fa_[slot].data());
    std::copy_n(e.data(), e.size(), ea_[slot].data());
    if (b)
    {
        std::copy_n(b->data(), b->size(), fb_[slot].data());
        std::copy_n(eb->data(), eb->size(), eb_[slot].data());
    }
    head_ = (slot + 1) % max_vectors_;
    count_ = std::min(count_ + 1, max_vectors_);
    // Only the newest row changes. A restricted residual contributes twice.
    for (int i = 0; i < count_; ++i)
    {
        const double alpha = xt::sum(e * ea_[i])();
        const double value = alpha + (b ? xt::sum(*eb * eb_[i])() : alpha);
        if (!std::isfinite(value))
            throw std::invalid_argument("DIIS: residual inner products must be finite");
        gram_(slot, i) = gram_(i, slot) = value;
    }
    if (count_ == 1)
        return;

    // Factor the bordered Pulay system [G -1; -1^T 0] in chronological
    // order. Keep the unshifted Gram in physical slots across wraps.
    const int m = count_;
    const auto index = [&](int i) { return (head_ + max_vectors_ - m + i) % max_vectors_; };
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
            bordered_(i, j) = gram_(index(i), index(j));
        bordered_(i, i) *= 1. + relative_shift_;
        if (!std::isfinite(bordered_(i, i)))
            throw std::invalid_argument("DIIS: shifted residual norm must be finite");
        bordered_(i, m) = bordered_(m, i) = -1.;
        coefficients_(i) = 0.;
    }
    bordered_(m, m) = 0.;
    coefficients_(m) = -1.;
    const int n = m + 1;
    if (cxxlapack::gesv(n, 1, bordered_.data(), max_vectors_ + 1, pivots_.data(), coefficients_.data(), n) != 0 ||
        !std::all_of(coefficients_.data(), coefficients_.data() + m, [](double c) { return std::isfinite(c); }))
        return; // Singular history retains the latest physical Fock.

    const auto mix = [&](RealMatrix& out, const std::vector<RealMatrix>& history) {
        std::fill_n(out.data(), out.size(), 0.);
        for (int i = 0; i < m; ++i)
        {
            const double weight = coefficients_(i);
            const auto& matrix = history[index(i)];
            for (std::size_t k = 0; k < out.size(); ++k)
                out.data()[k] += weight * matrix.data()[k];
        }
    };
    mix(f, fa_);
    if (b)
        mix(*b, fb_);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the second spin channel repeats each step under `if (b)`
std::pair<RealMatrix, RealMatrix> DIISMixer::update(const RealMatrix& f, const RealMatrix& e, const RealMatrix* b,
                                                    const RealMatrix* eb, const RealMatrix* prev,
                                                    const RealMatrix* prevb)
{
    if (!source_)
    {
        if (fa_.empty() || (b && fb_.empty() && !channels_))
            prepare_history(f.shape(0), e.shape(0), b ? 2 : 1);
        RealMatrix alpha = f;
        RealMatrix beta;
        if (b)
            beta = *b;
        update_chronological_(alpha, e, b ? &beta : nullptr, eb);
        return {std::move(alpha), std::move(beta)};
    }
    const int channels = b ? 2 : 1;
    square(f, f.shape(0));
    square(e, e.shape(0));
    if (e.shape(0) > f.shape(0))
        throw std::invalid_argument("CDIIS: error dimension exceeds AO dimension");
    if (b)
    {
        square(*b, f.shape(0));
        square(*eb, e.shape(0));
    }
    if (channels_ && (channels_ != channels || f.shape() != fa_[0].shape() || e.shape() != ea_[0].shape()))
        throw std::invalid_argument("CDIIS: reset before changing channel count or dimensions");
    if (prev)
        square(*prev, f.shape(0));
    if (prevb)
        square(*prevb, f.shape(0));
    if (b && (prev == nullptr) != (prevb == nullptr))
        throw std::invalid_argument("CDIIS: both previous spins required");
    RealMatrix fa = f;
    RealMatrix fb;
    if (b)
        fb = *b;
    if (prev && std::abs(damp_) >= 1e-6)
    {
        fa = f * (1 - damp_) + *prev * damp_;
        if (b)
            fb = *b * (1 - damp_) + *prevb * damp_;
        finite(fa);
        if (b)
            finite(fb);
    }
    const int slot = head_ >= max_vectors_ ? 0 : head_;
    const int count = rollback_ ? slot + 1 : std::min(count_ + 1, max_vectors_);
    RealMatrix gram = xt::zeros<double>({count, count});
    for (int i = 0; i < count; ++i)
    {
        for (int j = 0; j < count; ++j)
        {
            if (i != slot && j != slot)
                gram(i, j) = gram_(i, j);
        }
    }
    for (int i = 0; i < count; ++i)
    {
        const double g = inner(e, i == slot ? e : ea_[i]) + (b ? inner(*eb, i == slot ? *eb : eb_[i]) : 0.);
        if (!std::isfinite(g))
            throw std::invalid_argument("CDIIS: nonfinite Gram entry");
        gram(slot, i) = gram(i, slot) = g;
    }
    RealVector eig;
    bool projected = false;
    auto c = cdiis_coefficients(gram, &eig, &projected);
    RealMatrix out = xt::zeros<double>(f.shape());
    RealMatrix outb;
    if (b)
        outb = xt::zeros<double>(b->shape());
    for (int i = 0; i < count; ++i)
    {
        out += c(i) * (i == slot ? fa : fa_[i]);
        if (b)
            outb += c(i) * (i == slot ? fb : fb_[i]);
    }
    finite(out);
    if (b)
        finite(outb);
    if (!channels_)
    {
        fa_.resize(max_vectors_);
        ea_.resize(max_vectors_);
        if (b)
        {
            fb_.resize(max_vectors_);
            eb_.resize(max_vectors_);
        }
    }
    fa_[slot] = std::move(fa);
    ea_[slot] = e;
    if (b)
    {
        fb_[slot] = std::move(fb);
        eb_[slot] = *eb;
    }
    if (static_cast<int>(slots_.size()) >= max_vectors_ && max_vectors_ > 1)
        slots_.erase(slots_.begin(), slots_.end() - (max_vectors_ - 1));
    slots_.push_back(slot);
    if (rollback_ && static_cast<int>(slots_.size()) == max_vectors_)
        slots_.erase(slots_.begin(), slots_.end() - rollback_);
    channels_ = channels;
    head_ = slot + 1;
    count_ = count;
    gram_ = std::move(gram);
    coefficients_ = std::move(c);
    eigenvalues_ = std::move(eig);
    projected_ = projected;
    return {std::move(out), std::move(outb)};
}

void DIISMixer::reset()
{
    // Swap with a new owner to release capacities, including all physical slots.
    *this = source_ ? DIISMixer(max_vectors_, rollback_, damp_) : DIISMixer(max_vectors_, relative_shift_);
}
} // namespace ATV::cpu::linalg::internal
