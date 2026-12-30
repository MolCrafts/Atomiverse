/// @file cpu/scf/internal/cfmm_j.cpp
/// @brief Continuous-FMM Coulomb matrix J (near ERI + far multipole).

#include "atomiverse/cpu/scf/internal/cfmm_j.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace ATV::cpu::scf::internal
{
namespace
{

inline void sym_add(RealMatrix& M, int p, int q, double v)
{
    M(p, q) += v;
    if (p != q)
        M(q, p) += v;
}

double pair_density(const RealMatrix& density, int i, int j)
{
    return i == j ? density(i, i) : density(i, j) + density(j, i);
}

} // namespace

void CfmmJ::Dist::prepare(const native::Shell& a, const native::Shell& b, double threshold, int order)
{
    const Vec3 A{a.center[0], a.center[1], a.center[2]};
    const Vec3 B{b.center[0], b.center[1], b.center[2]};
    const Vec3 delta = B - A;
    const double r2 = delta.norm_squared();
    double weight = 0;
    Vec3 offset = Vec3::zeros();
    for (int p = 0; p < a.n_prim; ++p)
    {
        for (int q = 0; q < b.n_prim; ++q)
        {
            // Gaussian product theorem with normalized contraction coefficients.
            const double zeta = a.alpha[p] + b.alpha[q];
            const double fraction = b.alpha[q] / zeta;
            const double w = a.coeff[p] * b.coeff[q] * std::exp(-a.alpha[p] * fraction * r2);
            if (w == 0)
                continue;
            const Vec3 shift = delta * fraction;
            offset = offset + shift * std::abs(w);
            weight += std::abs(w);
            const double volume = std::numbers::pi / zeta;
            products.push_back(
                {A + shift, w * volume * std::sqrt(volume), longrange::GaussianExtent(zeta, threshold).r_ext()});
        }
    }
    center = A + offset / weight;
    for (const auto& product : products)
        r_ext = std::max(r_ext, (product.center - center).norm() + product.extent);
    if (r2 == 0 || products.size() == 1 || order == 0)
    {
        products.clear();
        products.push_back({center, charge0, r_ext});
        return;
    }
    expansion.emplace(order, center);
    for (const auto& product : products)
        expansion->accumulate(product.charge, product.center);
}

// Outside the combined extents the Gaussian erf factor is unity to tail
// accuracy. Integrate the source potential against each target charge.
double CfmmJ::Dist::interaction(const Dist& target) const
{
    double value = 0;
    for (const auto& product : target.products)
    {
        const double potential =
            expansion ? expansion->evaluate(product.center) : charge0 / (product.center - center).norm();
        value += product.charge * potential;
    }
    return value;
}

CfmmJ::CfmmJ(const std::vector<native::Shell>& shells, int order, double threshold, double schwarz_thr)
    : n_ao_(static_cast<int>(shells.size())), order_(order), threshold_(threshold), schwarz_thr_(schwarz_thr)
{
    if (shells.empty())
        throw std::runtime_error("CfmmJ: empty shell list");
    if (order_ < 0)
        throw std::invalid_argument("CfmmJ: order must be >= 0");
    if (!(threshold_ > 0.0 && threshold_ <= 1.0))
        throw std::invalid_argument("CfmmJ: threshold must lie in (0, 1]");

    // Own shell storage so pointers remain valid after the pack moves.
    shells_.resize(static_cast<std::size_t>(n_ao_));
    shell_data_.resize(static_cast<std::size_t>(n_ao_));
    for (int i = 0; i < n_ao_; ++i)
    {
        const auto& sh = shells[static_cast<std::size_t>(i)];
        const int np = sh.n_prim;
        shell_data_[static_cast<std::size_t>(i)].resize(std::size_t{2} * np);
        for (int p = 0; p < np; ++p)
        {
            shell_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(p)] = sh.alpha[p];
            shell_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(np) + p] = sh.coeff[p];
        }
        shells_[static_cast<std::size_t>(i)] = sh;
        shells_[static_cast<std::size_t>(i)].alpha = shell_data_[static_cast<std::size_t>(i)].data();
        shells_[static_cast<std::size_t>(i)].coeff = shell_data_[static_cast<std::size_t>(i)].data() + np;
    }
}

void CfmmJ::form_distributions_()
{
    dists_.clear();
    dists_.reserve(static_cast<std::size_t>(n_ao_ * (n_ao_ + 1) / 2));
    for (int i = 0; i < n_ao_; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            const auto& si = shells_[static_cast<std::size_t>(i)];
            const auto& sj = shells_[static_cast<std::size_t>(j)];
            double schwarz = 0.0;
            if (si.l >= 2 || sj.l >= 2)
            {
                schwarz = std::numeric_limits<double>::infinity();
            }
            else
            {
                const double diag = native::eri(si, sj, si, sj);
                schwarz = std::sqrt(std::max(0.0, diag));
            }
            if (schwarz <= schwarz_thr_)
                continue;

            Dist d;
            d.i = i;
            d.j = j;
            d.schwarz = schwarz;
            d.charge0 = native::overlap(si, sj);
            d.spherical = (si.l == 0 && sj.l == 0);
            if (d.spherical)
                d.prepare(si, sj, threshold_, order_);
            dists_.push_back(std::move(d));
        }
    }
}

void CfmmJ::classify_pairs_()
{
    near_pairs_.clear();
    far_pairs_.clear();
    const int nd = static_cast<int>(dists_.size());
    near_pairs_.reserve(static_cast<std::size_t>(nd) * static_cast<std::size_t>(nd) / 2 + 1);
    for (int left = 0; left < nd; ++left)
    {
        const Dist& A = dists_[static_cast<std::size_t>(left)];
        for (int right = 0; right <= left; ++right)
        {
            const Dist& B = dists_[static_cast<std::size_t>(right)];
            // Schwarz pre-screen of the quartet (same as direct SCF).
            if (A.schwarz * B.schwarz < schwarz_thr_)
                continue;

            // Angular products stay analytic. Require twice the sum of
            // both displaced extents and at least 50 Bohr of separation.
            const bool far =
                A.spherical && B.spherical && (A.center - B.center).norm() > std::max(50.0, 2.0 * (A.r_ext + B.r_ext));
            if (far)
            {
                far_pairs_.emplace_back(left, right);
            }
            else
            {
                near_pairs_.emplace_back(left, right);
            }
        }
    }
}

void CfmmJ::prepare(const xt::xtensor<double, 2>& c2s)
{
    prepared_ = false;
    form_distributions_();
    classify_pairs_();
    // Each s row of C has a single entry. For C P C^T and C^T J C
    // together the quartet weight is C_i C_j C_k C_l. Fold it into the
    // table so each iteration touches only the working-basis pairs.
    std::vector<int> working;
    if (c2s.size() != 0 && !far_pairs_.empty())
    {
        working.resize(n_ao_);
        int offset = 0;
        for (const auto& block : blocks_from_shells(shells_))
        {
            if (block.l == 0)
                working[block.ao_start] = offset;
            offset += 2 * block.l + 1;
        }
    }
    // Cache a permutation-symmetric difference per canonical pair. The
    // exact engine retains its own unmodified incremental history.
    correction_.resize(far_pairs_.size());
#pragma omp parallel for schedule(dynamic, 64)
    for (std::size_t k = 0; k < far_pairs_.size(); ++k)
    {
        const auto [left, right] = far_pairs_[k];
        const Dist& a = dists_[left];
        const Dist& b = dists_[right];
        const double far = !a.expansion && !b.expansion ? a.charge0 * b.charge0 / (a.center - b.center).norm()
                                                        : 0.5 * (a.interaction(b) + b.interaction(a));
        const double delta = far - native::eri(shells_[a.i], shells_[a.j], shells_[b.i], shells_[b.j]);
        if (working.empty())
        {
            correction_[k] = {a.i, a.j, b.i, b.j, delta};
            continue;
        }
        const int i = working[a.i];
        const int j = working[a.j];
        const int u = working[b.i];
        const int v = working[b.j];
        correction_[k] = {i, j, u, v, delta * c2s(a.i, i) * c2s(a.j, j) * c2s(b.i, u) * c2s(b.j, v)};
    }
    prepared_ = true;
    ATV_INFO("[cfmm] prepared n_dist={} near={} far={} order={} thr={:.1e}", dists_.size(), near_pairs_.size(),
             far_pairs_.size(), order_, threshold_);
}

double CfmmJ::unit_monopole(int d) const { return dists_.at(static_cast<std::size_t>(d)).charge0; }

bool CfmmJ::distribution_spherical(int d) const { return dists_.at(static_cast<std::size_t>(d)).spherical; }

std::pair<int, int> CfmmJ::distribution_aos(int d) const
{
    const Dist& x = dists_.at(static_cast<std::size_t>(d));
    return {x.i, x.j};
}

void CfmmJ::apply_far_correction(const RealMatrix& P_total, RealMatrix& J) const
{
    if (!prepared_)
        throw std::runtime_error("CfmmJ::apply_far_correction called before prepare()");
    for (const auto& [i, j, k, l, delta] : correction_)
    {
        sym_add(J, i, j, delta * pair_density(P_total, k, l));
        sym_add(J, k, l, delta * pair_density(P_total, i, j));
    }
}

} // namespace ATV::cpu::scf::internal
