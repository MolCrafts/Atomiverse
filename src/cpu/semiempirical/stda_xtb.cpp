#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "stda_xtb_internal.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace ATV::cpu::semiempirical
{
using linalg::internal::gemm;
namespace internal::stda
{
double damping(double direct)
{
    const double x = direct * units::kHartreeInEv / .1;
    return .5 * units::kEvInHartree / (1 + x * x * x * x);
}

// Reuse the panel column for PT2 terms. Commit the lowering only after the
// entire column has failed promotion, always using the original diagonals.
bool promote(double secondary, std::span<const double> primary, std::span<double> coupling, double threshold,
             std::span<double> lowering)
{
    double sum = 0;
    for (std::size_t p = 0; p < primary.size(); ++p)
    {
        const double a = coupling[p];
        coupling[p] = a * a / (secondary - primary[p] + 1e-10);
        sum += coupling[p];
    }
    if (sum > threshold)
        return true;
    for (std::size_t p = 0; p < primary.size(); ++p)
        lowering[p] += coupling[p];
    return false;
}
} // namespace internal::stda

namespace
{
int packed(int i, int j)
{
    if (i < j)
        std::swap(i, j);
    return i * (i + 1) / 2 + j;
}

void project_charges(const internal::stda::Orbitals& ref, int first, int nv, std::vector<double>& ia,
                     std::vector<double>& ij, std::vector<double>& ab)
{
    const int no = ref.occupied - first;
    const int m = ref.offset.back();
    const int n = static_cast<int>(ref.offset.size()) - 1;
    const auto atoms = static_cast<std::size_t>(n);
    const auto* c = &ref.coefficients(0, first);
    const auto root = linalg::sym_power(ref.overlap, .5);
    std::vector<double> lowdin(static_cast<std::size_t>(m) * (no + nv));
    gemm('N', 'N', m, no + nv, m, 1, root.data(), m, c, m, 0, lowdin.data(), m);
#pragma omp parallel for schedule(static)
    for (int u = 0; u < no + nv; ++u)
    {
        for (int v = 0; v <= u; ++v)
        {
            double* q = nullptr;
            if (u < no)
            {
                q = ij.data() + atoms * packed(u, v);
            }
            else if (v < no)
            {
                q = ia.data() + atoms * (v * nv + u - no);
            }
            else
            {
                q = ab.data() + atoms * packed(u - no, v - no);
            }
            for (int a = 0; a < n; ++a)
            {
                q[a] = std::inner_product(lowdin.data() + static_cast<std::size_t>(u) * m + ref.offset[a],
                                          lowdin.data() + static_cast<std::size_t>(u) * m + ref.offset[a + 1],
                                          lowdin.data() + static_cast<std::size_t>(v) * m + ref.offset[a], 0.);
            }
        }
    }
}
} // namespace

StdaXtb::StdaXtb(const Frame& frame, double energy_cutoff_ev, double pt_threshold_ha)
    : limit_(energy_cutoff_ev * units::kEvInHartree), pt_threshold_ha_(pt_threshold_ha)
{
    if (!(limit_ > 0) || !std::isfinite(limit_) || !(pt_threshold_ha_ >= 0) || !std::isfinite(pt_threshold_ha_))
        throw std::invalid_argument("StdaXtb: require a positive finite cutoff and nonnegative finite PT threshold");
    const double window_ha = 2.8 * limit_;
    const internal::stda::Orbitals ref(frame, window_ha);
    const int m = ref.offset.back();
    const int n = static_cast<int>(ref.offset.size()) - 1;
    const int occ = ref.occupied;
    const auto& e = ref.eps;
    int first = 0;
    while (first < occ && e(first) <= e(occ) - window_ha)
        ++first;
    if (first == occ)
        throw std::invalid_argument("StdaXtb: empty orbital window");
    const int no = occ - first;
    const int nv = ref.virtual_end - occ;
    const int np = no * nv;
    const auto* c = &ref.coefficients(0, first);

    // Q vectors have contiguous atoms. Like-space pairs are symmetric and
    // stored once. Apply K and J once, before gathering exchange terms.
    const auto atoms = static_cast<std::size_t>(n);
    const int nij = no * (no + 1) / 2;
    const int nab = nv * (nv + 1) / 2;
    std::vector<double> ia(atoms * np);
    std::vector<double> ij(atoms * nij);
    std::vector<double> ab(atoms * nab);

    project_charges(ref, first, nv, ia, ij, ab);
    std::vector<double> kia(ia.size());
    std::vector<double> jij(ij.size());
    gemm('N', 'N', n, np, n, 1, ref.coulomb.data(), n, ia.data(), n, 0, kia.data(), n);
    gemm('N', 'N', n, nij, n, 1, ref.exchange.data(), n, ij.data(), n, 0, jij.data(), n);
    auto exchange = [&](int p, int q) {
        const auto* left = jij.data() + atoms * packed(p / nv, q / nv);
        return std::inner_product(left, left + n, ab.data() + atoms * packed(p % nv, q % nv), 0.);
    };
    auto gap = [&](int p) { return e(occ + p % nv) - e(first + p / nv); };
    std::vector<double> diag(np);
    std::vector<int> selected;
    std::vector<int> secondary;
    for (int p = 0; p < np; ++p)
    {
        const auto* q = ia.data() + atoms * p;
        const double direct = std::inner_product(q, q + n, kia.data() + atoms * p, 0.);
        diag[p] = gap(p) + 2 * direct - exchange(p, p) + internal::stda::damping(direct);
        (diag[p] <= limit_ ? selected : secondary).push_back(p);
    }
    if (selected.empty())
        throw std::invalid_argument("StdaXtb: no primary configurations within cutoff");
    std::ranges::stable_sort(selected, [&](int p, int q) { return diag[p] < diag[q]; });
    const int primary = static_cast<int>(selected.size());
    pairs_.primary_ = primary;
    std::vector<double> original(primary);
    std::vector<double> lowering(primary);
    std::vector<double> left(atoms * primary);
    for (int p = 0; p < primary; ++p)
    {
        original[p] = diag[selected[p]];
        std::copy_n(ia.data() + atoms * selected[p], n, left.data() + atoms * p);
    }
    constexpr int batch = 128;
    std::vector<double> right(atoms * batch);
    std::vector<double> panel(static_cast<std::size_t>(primary) * batch);
    for (int begin = 0; begin < static_cast<int>(secondary.size()); begin += batch)
    {
        const int width = std::min(batch, static_cast<int>(secondary.size()) - begin);
        for (int j = 0; j < width; ++j)
            std::copy_n(kia.data() + atoms * secondary[begin + j], n, right.data() + atoms * j);
        gemm('T', 'N', primary, width, n, 2, left.data(), n, right.data(), n, 0, panel.data(), primary);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < width; ++j)
        {
            for (int p = 0; p < primary; ++p)
                panel[static_cast<std::size_t>(j) * primary + p] -= exchange(selected[p], secondary[begin + j]);
        }
        for (int j = 0; j < width; ++j)
        {
            const int s = secondary[begin + j];
            std::span<double> column(panel.data() + static_cast<std::size_t>(j) * primary,
                                     static_cast<std::size_t>(primary));
            if (internal::stda::promote(diag[s], original, column, pt_threshold_ha_, lowering))
                selected.push_back(s);
        }
    }
    for (int p = 0; p < primary; ++p)
        diag[selected[p]] -= lowering[p];
    const int size = static_cast<int>(selected.size());
    if (size > std::numeric_limits<int>::max() / 32)
        throw std::length_error("StdaXtb: response exceeds LAPACK limits");
    left.resize(atoms * size);
    matrix_.resize(selected.size() * size);
    for (int p = 0; p < size; ++p)
    {
        const int k = selected[p];
        pairs_.occ_.push_back(first + k / nv);
        pairs_.virt_.push_back(occ + k % nv);
        pairs_.gap_.push_back(gap(k) * units::kHartreeInEv);
    }
    // Screening already gathered the primary columns in matrix order.
    for (int p = primary; p < size; ++p)
        std::copy_n(ia.data() + atoms * selected[p], n, left.data() + atoms * p);
    // Compute lower panels of 2X-Y. The mirrored entries serve residual GEMM.
    for (int begin = 0; begin < size; begin += batch)
    {
        const int width = std::min(batch, size - begin);
        for (int j = 0; j < width; ++j)
            std::copy_n(kia.data() + atoms * selected[begin + j], n, right.data() + atoms * j);
        gemm('T', 'N', size - begin, width, n, 2, left.data() + atoms * begin, n, right.data(), n, 0,
             matrix_.data() + selected.size() * begin + begin, size);
#pragma omp parallel for schedule(static)
        for (int j = begin; j < begin + width; ++j)
        {
            matrix_[selected.size() * j + j] = diag[selected[j]];
            for (int i = j + 1; i < size; ++i)
            {
                double& entry = matrix_[selected.size() * j + i];
                entry -= exchange(selected[i], selected[j]);
                matrix_[selected.size() * i + j] = entry;
            }
        }
    }

    std::vector<double> rca(static_cast<std::size_t>(m) * nv);
    std::vector<double> moments(np);
    dipole_.resize(3 * selected.size());
    for (int d = 0; d < 3; ++d)
    {
        gemm('N', 'N', m, nv, m, 1, ref.position[d].data(), m, &ref.coefficients(0, occ), m, 0, rca.data(), m);
        gemm('T', 'N', nv, no, m, std::numbers::sqrt2, rca.data(), m, c, m, 0, moments.data(), nv);
        for (int p = 0; p < size; ++p)
            dipole_[3 * static_cast<std::size_t>(p) + d] = moments[selected[p]];
    }
}

StdaXtbResult StdaXtb::solve(int n_states) const
{
    const auto size = pairs_.occ_.size();
    const int n = static_cast<int>(size);
    if (n_states <= 0 || n_states > n)
        throw std::invalid_argument("StdaXtb: invalid number of states");
    auto matrix = matrix_;
    std::vector<double> w(size);
    std::vector<double> vectors(size * n_states);
    const int lw = 32 * n;
    const int liw = 10 * n;
    std::vector<double> work(lw);
    std::vector<int> iwork(liw);
    std::vector<int> support(2 * size);
    auto diagonalize = [&](char range) {
        constexpr double zero = 0;
        constexpr int first = 1;
        int found = 0;
        int info = 0;
        dsyevr_("V", &range, "L", &n, matrix.data(), &n, &zero, &limit_, &first, &n_states, &zero, &found, w.data(),
                vectors.data(), &n, support.data(), work.data(), &lw, iwork.data(), &liw, &info);
        if (info || (range == 'I' && found != n_states))
            throw std::runtime_error("StdaXtb: response diagonalization failed");
        return found;
    };
    // Only backtransform the requested columns for a positive spectrum.
    // Nonpositive modes shift the indices, so restore the overwritten matrix
    // and let the energy window select (0, limit_] in that case.
    int found = diagonalize('I');
    if (w.front() <= 0)
    {
        matrix = matrix_;
        vectors.resize(size * size);
        found = diagonalize('V');
    }
    if (found < n_states || w[n_states - 1] > limit_)
        throw std::invalid_argument("StdaXtb: insufficient positive roots within cutoff");
    auto out = pairs_;
    std::vector<double> mu(3 * static_cast<std::size_t>(n_states));
    gemm('N', 'N', 3, n_states, n, 1, dipole_.data(), 3, vectors.data(), n, 0, mu.data(), 3);
    gemm('N', 'N', n, n_states, n, 1, matrix_.data(), n, vectors.data(), n, 0, matrix.data(), n);
    for (int root = 0; root < n_states; ++root)
    {
        double norm2 = 0;
        for (std::size_t i = size * root; i < size * (root + 1); ++i)
        {
            const double diff = matrix[i] - w[root] * vectors[i];
            norm2 += diff * diff;
        }
        if (!(norm2 <= 1e-18))
            throw std::runtime_error("StdaXtb: response residual exceeds 1e-9 Ha");
        const auto* dip = mu.data() + 3 * static_cast<std::size_t>(root);
        out.residual_.push_back(std::sqrt(norm2));
        out.energy_.push_back(units::kHartreeInEv * w[root]);
        out.strength_.push_back(2 * w[root] * std::inner_product(dip, dip + 3, dip, 0.) / 3);
    }
    return out;
}
} // namespace ATV::cpu::semiempirical
