/// @file cpu/linalg/internal/diis_mixer.cpp
/// CDIIS with physical history slots and a bordered linear solve.
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"

#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/linalg/pulay.h"
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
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

CdiisWorkspace::CdiisWorkspace(std::size_t depth)
{
    const auto n = depth + 1;
    h_.resize(n * n);
    a_.resize(n * n);
    v_.resize(n * n);
    rhs_.resize(n);
    spectrum_.reserve(n);
    support_.resize(2 * n);
    // Documented minima for DSYEVR and DSYEVD with eigenvectors.
    work_.resize(std::max(26 * n, 1 + 6 * n + 2 * n * n));
    iwork_.resize(10 * n);
}

std::span<const double> CdiisWorkspace::solve(const RealMatrix& gram, std::size_t count, double scale)
{
    if (!count || count >= rhs_.size() || count > gram.shape(0) || gram.shape(0) != gram.shape(1))
        throw std::invalid_argument("CDIIS: invalid active Gram dimension");
    const int n = static_cast<int>(count + 1);
    const auto nn = (count + 1) * (count + 1);
    h_[0] = 0.;
    for (std::size_t j = 1; j <= count; ++j)
    {
        h_[j] = h_[j * n] = 1.;
        for (std::size_t i = 1; i <= count; ++i)
        {
            const double value = gram(i - 1, j - 1) * scale;
            if (!std::isfinite(value))
                throw std::invalid_argument("CDIIS: nonempty finite matrices required");
            h_[i + j * n] = value;
        }
    }
    std::copy_n(h_.data(), nn, a_.data());
    spectrum_.resize(count + 1);
    const int nw = static_cast<int>(work_.size());
    const int iw = static_cast<int>(iwork_.size());
    const double zero = 0.;
    const int izero = 0;
    int found = 0;
    int info = 0;
    dsyevr_("V", "A", "L", &n, a_.data(), &n, &zero, &zero, &izero, &izero, &zero, &found, spectrum_.data(), v_.data(),
            &n, support_.data(), work_.data(), &nw, iwork_.data(), &iw, &info);
    if (info < 0)
        throw std::runtime_error("CDIIS: invalid DSYEVR argument " + std::to_string(-info));
    const auto valid = [&] {
        const auto ok = [](double x) { return std::isfinite(x); };
        return std::ranges::all_of(spectrum_, ok) && std::all_of(v_.data(), v_.data() + nn, ok);
    };
    if (info || found != n || !valid())
    {
        std::copy_n(h_.data(), nn, v_.data());
        int retry = 0;
        dsyevd_("V", "L", &n, v_.data(), &n, spectrum_.data(), work_.data(), &nw, iwork_.data(), &iw, &retry);
        if (retry || !valid())
        {
            throw std::runtime_error("CDIIS: DSYEVR info=" + std::to_string(info) + ", found=" + std::to_string(found) +
                                     "; DSYEVD info=" + std::to_string(retry) + ", incomplete or invalid eigenpairs");
        }
    }
    projected_ = std::ranges::any_of(spectrum_, [](double x) { return std::abs(x) < 1e-14; });
    std::fill_n(rhs_.data(), n, 0.);
    if (projected_)
    {
        for (std::size_t k = 0; k <= count; ++k)
        {
            if (std::abs(spectrum_[k]) > 1e-14)
            {
                for (std::size_t i = 0; i <= count; ++i)
                    rhs_[i] += (v_[i + k * n] / spectrum_[k]) * v_[k * n];
            }
        }
    }
    else
    {
        rhs_[0] = 1.;
        if (cxxlapack::gesv(n, 1, h_.data(), n, iwork_.data(), rhs_.data(), n) != 0)
            throw std::runtime_error("CDIIS: singular bordered system");
    }
    const std::span<const double> result(rhs_.data() + 1, count);
    if (!std::ranges::all_of(result, [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("CDIIS: nonfinite coefficients");
    return result;
}

RealVector cdiis_coefficients(const RealMatrix& gram, RealVector* eigenvalues, bool* projected, double scale)
{
    const auto m = gram.shape(0);
    square(gram, m);
    CdiisWorkspace workspace(m);
    const auto weights = workspace.solve(gram, m, scale);
    if (eigenvalues)
    {
        eigenvalues->resize({m + 1});
        std::ranges::copy(workspace.spectrum(), eigenvalues->data());
    }
    if (projected)
        *projected = workspace.projected();
    RealVector result = RealVector::from_shape({m});
    std::ranges::copy(weights, result.data());
    return result;
}

DIISMixer::DIISMixer(int max_vectors, double relative_shift) : DIISMixer(max_vectors, 0, 0)
{
    if (!std::isfinite(relative_shift) || relative_shift < 0.)
        throw std::invalid_argument("DIIS: invalid relative Gram shift");
    source_ = false;
    relative_shift_ = relative_shift;
}

DIISMixer::DIISMixer(int max_vectors, int rollback, double damp, double max_gram_scale)
    : max_vectors_(max_vectors), rollback_(rollback), damp_(damp), max_gram_scale_(max_gram_scale)
{
    if (!std::isfinite(max_gram_scale) || max_gram_scale < 1.)
        throw std::invalid_argument("CDIIS: Gram scale must be finite and at least one");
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

RealMatrix DIISMixer::working_fock(const RealMatrix& F, const RealMatrix& X)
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
    RealMatrix out = RealMatrix::from_shape({r, r});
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

std::pair<RealMatrix, RealMatrix> DIISMixer::update_chronological_(const RealMatrix& f, const RealMatrix& e,
                                                                   const RealMatrix* b, const RealMatrix* eb)
{
    // The policy of the GPW matrix mixer: the restricted residual counts twice, the history is
    // chronological and the fallback is the latest Fock matrix. The Gaussian policy above differs.
    legacy_fa_.push_back(f);
    legacy_fb_.push_back(b ? *b : f);
    legacy_ea_.push_back(e);
    legacy_eb_.push_back(eb ? *eb : e);
    while (static_cast<int>(legacy_fa_.size()) > max_vectors_)
    {
        legacy_fa_.pop_front();
        legacy_fb_.pop_front();
        legacy_ea_.pop_front();
        legacy_eb_.pop_front();
    }
    const int m = static_cast<int>(legacy_fa_.size());
    if (m < 2)
        return {legacy_fa_.back(), legacy_fb_.back()};
    RealMatrix gram = xt::zeros<double>({m, m});
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            gram(i, j) = gram(j, i) =
                xt::sum(legacy_ea_[i] * legacy_ea_[j])() + xt::sum(legacy_eb_[i] * legacy_eb_[j])();
        }
    }
    for (int i = 0; i < m; ++i)
        gram(i, i) *= 1. + relative_shift_;
    try
    {
        auto c = pulay_coefficients(gram);
        RealMatrix a = xt::zeros<double>(f.shape());
        RealMatrix beta = xt::zeros<double>(f.shape());
        for (int i = 0; i < m; ++i)
        {
            a += c(i) * legacy_fa_[i];
            beta += c(i) * legacy_fb_[i];
        }
        return {std::move(a), std::move(beta)};
    }
    catch (const std::runtime_error&)
    {
        return {legacy_fa_.back(), legacy_fb_.back()};
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the second spin channel repeats each step under `if (b)`
std::pair<RealMatrix, RealMatrix> DIISMixer::update(const RealMatrix& f, const RealMatrix& e, const RealMatrix* b,
                                                    const RealMatrix* eb, const RealMatrix* prev,
                                                    const RealMatrix* prevb)
{
    if (!source_)
        return update_chronological_(f, e, b, eb);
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
    // Uniform scaling preserves the constrained minimizer. Keep the
    // border well conditioned and store unscaled entries for the next step.
    double scale = 1.;
    if (max_gram_scale_ > 1.)
    {
        const double largest = *std::ranges::max_element(gram);
        if (largest > 0. && largest < 1.)
            scale = std::min(max_gram_scale_, 1. / largest);
    }
    auto c = cdiis_coefficients(gram, &eig, &projected, scale);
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
    *this =
        source_ ? DIISMixer(max_vectors_, rollback_, damp_, max_gram_scale_) : DIISMixer(max_vectors_, relative_shift_);
}
} // namespace ATV::cpu::linalg::internal
