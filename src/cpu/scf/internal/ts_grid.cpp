#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/basis_eval.h"
#include "atomiverse/cpu/scf/internal/cphf_pack.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace ATV::cpu::scf::internal
{
TsGrid::TsGrid(IntegralView ints, const RealMatrix& density)
    : ints_(ints), density_(density), grid_(ints.atoms.data(), static_cast<int>(ints.atoms.size()), GridLevel::Fine),
      points_(grid_.raw_points())
{
    for (const auto& atom : ints.atoms)
    {
        auto& ref = neutral_.emplace_back(atom.Z);
        if (!std::isfinite(ref.moment) || ref.moment <= 0)
            throw std::invalid_argument("Invalid neutral third moment");
    }
}

std::vector<double> TsGrid::volumes() const
{
    std::vector<double> v(neutral_.size());
    RealMatrix unused;
    integrate<false>(v, {}, unused, unused);
    for (double x : v)
    {
        if (!std::isfinite(x) || x <= 0)
            throw std::runtime_error("Invalid Hirshfeld volume ratio");
    }
    return v;
}

RealMatrix TsGrid::reverse(std::span<const double> adjoints, RealMatrix& gradient) const
{
    RealMatrix potential = xt::zeros<double>({ints_.n_basis, ints_.n_basis});
    integrate<true>({}, adjoints, gradient, potential);
    return potential;
}

void TsGrid::add_rhf_response(const SlaterDeterminant& det, std::span<const double> adjoints,
                              RealMatrix& gradient) const
{
    const auto potential = reverse(adjoints, gradient);
    // RHF nuclear skeleton and overlap response as in Hessian<RHF>::run.
    xt::xtensor<double, 4> rebuilt;
    if (!ints_.ERI.size())
        rebuilt = ints_.eri_working();
    const auto& eri = ints_.ERI.size() ? ints_.ERI : rebuilt;
    const OrbitalHessian oh{det, eri};
    const IntegralDerivPack derivatives{ints_};
    xt::xtensor<double, 4> df = derivatives.dT + derivatives.dV;
    accumulate_two_electron_fock_derivative(df, ints_, density_);
    CphfPack cphf{det, oh, ints_, eri, derivatives.dS, df};
    gradient += cphf.contract_density_response(potential);
}

template <bool Reverse>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one pass over the grid batches, their points and the atoms
void TsGrid::integrate(std::span<double> volumes, std::span<const double> adjoints, RealMatrix& gradient,
                       RealMatrix& potential) const
{
    using linalg::internal::gemm;
    const int n = ints_.n_basis;
    const int nat = static_cast<int>(neutral_.size());
    constexpr int batch = 56 * 8;
    std::vector<double> ao(static_cast<std::size_t>(batch) * n);
    std::vector<double> product(static_cast<std::size_t>(batch) * n);
    std::vector<double> dw(Reverse ? batch * nat * 3 : 0);
    struct Site
    {
        double r, p, dp, q, weight;
    };
    std::vector<Site> sites(nat);
    for (size_t start = 0; start < points_.size(); start += batch)
    {
        const auto* points = points_.data() + start;
        const int count = static_cast<int>(std::min<size_t>(batch, points_.size() - start));
        for (int g = 0; g < count; ++g)
        {
            const auto& x = points[g];
            for (int j = 0; j < n; ++j)
                ao[g * n + j] = eval_basis(ints_.shells[j], x.x, x.y, x.z);
        }
        // Column-major BLAS sees one contiguous AO column per point.
        gemm('N', 'N', n, count, n, 1, density_.data(), n, ao.data(), n, 0, product.data(), n);
        if constexpr (Reverse)
            grid_.response(points, count, dw.data());
        for (int g = 0; g < count; ++g)
        {
            const auto& x = points[g];
            const double pos[] = {x.x, x.y, x.z};
            const auto* chi = ao.data() + static_cast<std::ptrdiff_t>(g) * n;
            auto* b = product.data() + static_cast<std::ptrdiff_t>(g) * n;
            const double rho = std::inner_product(chi, chi + n, b, 0.);
            double sum = 0;
            for (int a = 0; a < nat; ++a)
            {
                const auto* r = ints_.atoms[a].pos;
                auto& s = sites[a];
                s.r = std::hypot(x.x - r[0], x.y - r[1], x.z - r[2]);
                auto [p, dp] = neutral_[a].evaluate(s.r);
                s.p = p + 1e-100;
                s.dp = dp;
                sum += s.p;
                s.q = s.r * s.r * s.r / neutral_[a].moment;
            }
            if (!std::isfinite(sum) || sum == 0)
                throw std::runtime_error("Invalid promolecular density");
            double potential_g = 0;
            double mean = 0;
            for (int a = 0; a < nat; ++a)
            {
                auto& s = sites[a];
                s.weight = std::clamp(s.p / sum, 0., 1.);
                if constexpr (Reverse)
                {
                    const double term = adjoints[a] * s.weight * s.q;
                    potential_g += term;
                    if (s.weight > 0 && s.weight < 1)
                        mean += term;
                }
                else
                {
                    volumes[a] += x.weight * rho * s.weight * s.q;
                }
            }
            if constexpr (Reverse)
            {
                // d |g-Ra| has equal and opposite contributions on parent and a.
                for (int a = 0; a < nat; ++a)
                {
                    const auto& s = sites[a];
                    const double active = s.weight > 0 && s.weight < 1 ? adjoints[a] * s.q : 0;
                    const double radial =
                        3 * adjoints[a] * s.weight * s.r * s.r / neutral_[a].moment + (active - mean) * s.dp / sum;
                    for (int k = 0; k < 3; ++k)
                    {
                        gradient(a, k) += rho * potential_g * dw[(g * nat + a) * 3 + k];
                        if (s.r > 0)
                        {
                            const double shift = x.weight * rho * radial * (pos[k] - ints_.atoms[a].pos[k]) / s.r;
                            gradient(x.parent_atom, k) += shift;
                            gradient(a, k) -= shift;
                        }
                    }
                }
                const double factor = x.weight * potential_g;
                for (int j = 0; j < n; ++j)
                {
                    double grad[3];
                    eval_basis_grad(ints_.shells[j], x.x, x.y, x.z, grad[0], grad[1], grad[2]);
                    for (int k = 0; k < 3; ++k)
                    {
                        const double shift = 2 * factor * b[j] * grad[k];
                        gradient(x.parent_atom, k) += shift;
                        gradient(ints_.shell_atom[j], k) -= shift;
                    }
                    b[j] = factor * chi[j];
                }
            }
        }
        if constexpr (Reverse)
            gemm('N', 'T', n, n, count, 1, ao.data(), n, product.data(), n, 1, potential.data(), n);
    }
}
} // namespace ATV::cpu::scf::internal
