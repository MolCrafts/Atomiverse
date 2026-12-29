#include "atomiverse/cpu/scf/internal/uadc_ip.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"

namespace ATV::cpu::scf::internal
{
int UadcIp::doubles(int occupied, int core, int partners, int partner_core, int particles, bool same)
{
    // Count k in the removal core with any j, then valence k with core j.
    // For identical spins j < k packs each antisymmetric pair once.
    const long long c = core;
    const long long pairs = (same ? c * (c - 1) / 2 : c * partners) + (occupied - c) * partner_core;
    if (particles && pairs > std::numeric_limits<int>::max() / particles)
        throw std::overflow_error("UADC doubles exceed the BLAS integer range");
    return static_cast<int>(pairs * particles);
}

UadcIp::UadcIp(Matrix holes, int rows)
    : holes_(std::move(holes)), coupling_(Matrix::from_shape({static_cast<std::size_t>(rows), holes_.shape(0)}))
{
    diagonal_.reserve(rows);
}

void UadcIp::append(const Tensor& ovoo, const Vector& removal, const Vector& partner, int partner_core, bool same)
{
    const int partners = static_cast<int>(ovoo.shape(0));
    const int particles = static_cast<int>(ovoo.shape(1));
    const int occupied = static_cast<int>(ovoo.shape(2));
    const int c = static_cast<int>(holes_.shape(0));
    for (int k = 0; k < occupied; ++k)
    {
        const int end = k < c ? (same ? k : partners) : partner_core;
        for (int j = 0; j < end; ++j)
        {
            for (int a = 0; a < particles; ++a)
            {
                const auto row = diagonal_.size();
                diagonal_.push_back(partner(partners + a) - partner(j) - removal(k));
                // H = [-M, -B^T; -B, D]. No additional spin weight on packed rows.
                for (int i = 0; i < c; ++i)
                    coupling_(row, i) = (same ? ovoo(k, a, j, i) : 0.) - ovoo(j, a, k, i);
            }
        }
    }
}

UadcIp::Matrix UadcIp::reduced(double cutoff, double shift, Matrix& scaled) const
{
    const int c = static_cast<int>(holes_.shape(0));
    const int rows = static_cast<int>(diagonal_.size());
    const int size = c + static_cast<int>(std::ranges::count_if(diagonal_, [=](double d) { return d <= cutoff; }));
    Matrix h = xt::zeros<double>({size, size});
    xt::view(h, xt::range(0, c), xt::range(0, c)) = holes_;
    int next = c;
    for (int r = 0; r < rows; ++r)
    {
        if (diagonal_[r] <= cutoff)
        {
            h(next, next) = diagonal_[r];
            for (int i = 0; i < c; ++i)
            {
                h(i, next) = h(next, i) = coupling_(r, i);
                scaled(r, i) = 0.;
            }
            ++next;
        }
        else
        {
            const double weight = 1 / (diagonal_[r] - shift);
            for (int i = 0; i < c; ++i)
                scaled(r, i) = weight * coupling_(r, i);
        }
    }
    if (size < rows + c)
        linalg::internal::gemm('N', 'T', c, c, rows, -1., coupling_.data(), c, scaled.data(), c, 1., h.data(), size);
    return h;
}

std::vector<double> UadcIp::solve(int count) const
{
    const int c = static_cast<int>(holes_.shape(0));
    const int rows = static_cast<int>(diagonal_.size());
    if (diagonal_.size() != coupling_.shape(0) || count < 1 || count > c + rows)
        throw std::invalid_argument("UADC sector size or root count is inconsistent");
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!std::ranges::all_of(holes_, finite) || !std::ranges::all_of(diagonal_, finite) ||
        !std::ranges::all_of(coupling_, finite))
        throw std::runtime_error("UADC nonfinite matrix element");

    // The count-th diagonal of D bounds the requested eigenvalues from
    // above by interlacing. Tighten it with the corresponding 1h bound.
    // Keep all poles up to that bound plus a guard, even uncoupled ones.
    double upper = std::numeric_limits<double>::infinity();
    if (count <= rows)
    {
        auto poles = diagonal_;
        std::nth_element(poles.begin(), poles.begin() + count - 1, poles.end());
        upper = poles[count - 1];
    }
    if (count <= c)
        upper = std::min(upper, xt::linalg::eigvalsh(holes_)(count - 1));
    const int dim = rows + c;
    const double cutoff =
        10. * count * c * c >= static_cast<double>(dim) * dim ? std::numeric_limits<double>::infinity() : upper + 1e-3;
    Matrix scaled = xt::empty_like(coupling_);
    if (std::ranges::all_of(diagonal_, [=](double d) { return d <= cutoff; }))
    {
        const auto values = xt::linalg::eigvalsh(reduced(cutoff, 0., scaled));
        return {values.begin(), values.begin() + count};
    }

    // Eliminate only positive D_high - x. By inertia the kth root is the
    // unique zero of lambda_k(H_reduced(x)) - x. Its slope is -1 minus
    // the squared norm of the eliminated component. Safeguard Newton at
    // crossings. Each evaluation costs O(rows*c^2 + (c+low)^3).
    std::vector<double> roots;
    for (int k = 0; k < count; ++k)
    {
        double hi = upper;
        double lo = -std::numeric_limits<double>::infinity();
        double x = hi;
        for (int iteration = 0; iteration < 100; ++iteration)
        {
            auto [values, vectors] = xt::linalg::eigh(reduced(cutoff, x, scaled));
            const double residual = values(k) - x;
            // Lifting the reduced eigenvector cancels the high rows
            // exactly, so this also bounds the normalized full residual.
            if (std::abs(residual) <= 1e-11)
            {
                roots.push_back(x);
                break;
            }
            if (residual < 0)
            {
                hi = x;
                lo = std::max(lo, values(k));
            }
            else
            {
                lo = x;
            }
            double norm2 = 1;
            for (int r = 0; r < rows; ++r)
            {
                double y = 0;
                for (int i = 0; i < c; ++i)
                    y += scaled(r, i) * vectors(i, k);
                norm2 += y * y;
            }
            x += residual / norm2;
            if (!(x > lo && x < hi))
                x = std::midpoint(lo, hi);
        }
        if (static_cast<int>(roots.size()) <= k)
            throw std::runtime_error("UADC root residual did not converge");
    }
    return roots;
}
} // namespace ATV::cpu::scf::internal
