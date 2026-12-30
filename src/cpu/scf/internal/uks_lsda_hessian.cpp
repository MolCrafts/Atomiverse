/// @file
/// @brief Relaxed LSDA Hessian on an atom-centered quadrature.
#include "atomiverse/cpu/scf/internal/uks_lsda_hessian.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/linear_solve.h"
#include "atomiverse/cpu/scf/internal/becke_grid.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/uks_tddft_gradient.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"

namespace ATV::cpu::scf::internal
{
void apply_spin_kernel(std::span<const std::array<double, 3>> kernel, RealMatrix& alpha, RealMatrix& beta)
{
    for (std::size_t x = 0; x < alpha.shape()[1]; ++x)
    {
        for (std::size_t g = 0; g < kernel.size(); ++g)
        {
            const auto& f = kernel[g];
            const double a = alpha(g, x);
            const double b = beta(g, x);
            alpha(g, x) = f[0] * a + f[1] * b;
            beta(g, x) = f[1] * a + f[2] * b;
        }
    }
}

namespace
{
using xt::transpose;
using xt::linalg::dot;
using Matrix = xt::xtensor<double, 2>;
using Spins = std::array<RealMatrix, 2>;
using Directions = std::vector<Spins>;
using Kernel = std::vector<std::array<double, 3>>;
using Block = XCGridBasis::Block;

// One column per unique AO product. Pack only the significant functions
// in the tile. The same Q projects densities and scatters potentials.
struct Products
{
    RealMatrix q;
    std::vector<std::pair<int, int>> pairs;
    explicit Products(const Block& block)
    {
        const auto m = block.ao.size();
        q.resize({static_cast<std::size_t>(block.ng), m * (m + 1) / 2});
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                const auto k = pairs.size();
                pairs.emplace_back(block.ao[i], block.ao[j]);
                for (int g = 0; g < block.ng; ++g)
                    q(g, k) = block.phi(g, i) * block.phi(g, j);
            }
        }
    }

    void add(const Spins& weights, Directions& output) const
    {
        const int rows = static_cast<int>(q.shape()[0]);
        const int cols = static_cast<int>(pairs.size());
        const int count = static_cast<int>(output.size());
        RealMatrix potential = RealMatrix::from_shape({pairs.size(), output.size()});
        for (int s = 0; s < 2; ++s)
        {
            linalg::internal::gemm('T', 'N', cols, count, rows, 1., q.data(), rows, weights[s].data(), rows, 0.,
                                   potential.data(), cols);
            for (std::size_t x = 0; x < output.size(); ++x)
            {
                for (std::size_t k = 0; k < pairs.size(); ++k)
                {
                    const auto [i, j] = pairs[k];
                    output[x][s](i, j) += potential(k, x);
                    if (i != j)
                        output[x][s](j, i) += potential(k, x);
                }
            }
        }
    }
};

// G[D] = J[Da+Db] + Q^T w f Q D. All directions share the Coulomb
// traversal and two matrix products per spin and grid tile.
Directions response(const ExactJK& jk, const XCGridBasis& basis, const Kernel& kernel, const Directions& density)
{
    const auto count = density.size();
    std::vector<RealMatrix> total(count);
    Directions result(count);
    std::vector<JKRequest> requests;
    for (std::size_t x = 0; x < count; ++x)
    {
        total[x] = density[x][0] + density[x][1];
        requests.push_back({&total[x], result[x].data()});
    }
    jk.compute(requests);
    for (auto& v : result)
        v[1] = v[0];
    for (const auto& block : basis.blocks)
    {
        if (block.ao.empty())
            continue;
        const Products products(block);
        Spins rho;
        const int rows = block.ng;
        const int cols = static_cast<int>(products.pairs.size());
        RealMatrix packed = RealMatrix::from_shape({products.pairs.size(), count});
        for (int s = 0; s < 2; ++s)
        {
            for (std::size_t x = 0; x < count; ++x)
            {
                for (std::size_t k = 0; k < products.pairs.size(); ++k)
                {
                    const auto [i, j] = products.pairs[k];
                    packed(k, x) = (i == j ? 1. : 2.) * density[x][s](i, j);
                }
            }
            rho[s].resize({static_cast<std::size_t>(rows), count});
            linalg::internal::gemm('N', 'N', rows, static_cast<int>(count), cols, 1., products.q.data(), rows,
                                   packed.data(), cols, 0., rho[s].data(), rows);
        }
        apply_spin_kernel(std::span(kernel).subspan(block.g0, block.ng), rho[0], rho[1]);
        products.add(rho, result);
    }
    return result;
}

struct Derivative
{
    std::array<double, 3> grad;
    std::array<std::array<double, 3>, 3> hess;

    void evaluate(const native::Shell& shell, const GridPoint& p)
    {
        double value = 0;
        eval_basis_all(shell, p.x, p.y, p.z, value, grad[0], grad[1], grad[2], hess[0][0], hess[0][1], hess[0][2],
                       hess[1][1], hess[1][2], hess[2][2]);
        hess[1][0] = hess[0][1];
        hess[2][0] = hess[0][2];
        hess[2][1] = hess[1][2];
    }
};

// With the point attached to its parent, phi_x = (delta_parent - delta_center) grad phi.
// Add w v rho_xy and w v Q_x together, using the sparsity of those two deltas.
void basis_terms(const IntegralView& pack, const Block& block, int g, const GridPoint& p, bool moving,
                 const std::vector<Derivative>& deriv, const Spins& density, const Spins& phi_p,
                 const LsdaDerivatives& xc, Directions& fock, Matrix& h)
{
    const int parent = 3 * p.parent_atom;
    // Each center derivative also acts on the parent with opposite sign
    // when the quadrature follows the nuclei.
    const auto add = [&](int x, int y, int u, int v, double z) {
        h(x + u, y + v) += z;
        if (moving)
        {
            h(parent + u, parent + v) += z;
            h(x + u, parent + v) -= z;
            h(parent + u, y + v) -= z;
        }
    };
    const auto& ao = block.ao;
    for (std::size_t i = 0; i < ao.size(); ++i)
    {
        const int a = ao[i];
        const int x = 3 * pack.shell_atom[a];
        if (moving && x == parent)
            continue;
        const auto& di = deriv[i];
        const double radial = 2 * p.weight * (xc.v[0] * phi_p[0](g, i) + xc.v[1] * phi_p[1](g, i));
        for (int u = 0; u < 3; ++u)
        {
            for (int v = 0; v < 3; ++v)
                add(x, x, u, v, radial * di.hess[u][v]);
        }
        for (std::size_t j = 0; j < ao.size(); ++j)
        {
            const int b = ao[j];
            const int y = 3 * pack.shell_atom[b];
            for (int u = 0; u < 3; ++u)
            {
                const double value = p.weight * di.grad[u] * block.phi(g, j);
                for (int s = 0; s < 2; ++s)
                {
                    const double z = xc.v[s] * value;
                    if (moving)
                    {
                        fock[parent + u][s](a, b) += z;
                        fock[parent + u][s](b, a) += z;
                    }
                    fock[x + u][s](a, b) -= z;
                    fock[x + u][s](b, a) -= z;
                }
            }
            if (moving && y == parent)
                continue;
            const double coeff = 2 * p.weight * (xc.v[0] * density[0](a, b) + xc.v[1] * density[1](a, b));
            for (int u = 0; u < 3; ++u)
            {
                for (int v = 0; v < 3; ++v)
                    add(x, y, u, v, coeff * di.grad[u] * deriv[j].grad[v]);
            }
        }
    }
}

void integrate_tile(const IntegralView& pack, const Block& block, std::span<const GridPoint> points,
                    const BeckeGrid* becke, const Spins& density, Kernel& kernel, Directions& fock, Matrix& h)
{
    const auto m = block.ao.size();
    const auto d = fock.size();
    const auto n = points.size();
    Spins phi_p;
    Spins drho;
    Spins weights;
    for (int s = 0; s < 2; ++s)
    {
        RealMatrix sub = RealMatrix::from_shape({m, m});
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j < m; ++j)
                sub(i, j) = density[s](block.ao[i], block.ao[j]);
        }
        phi_p[s] = dot(block.phi, sub);
        drho[s] = xt::zeros<double>({n, d});
        weights[s].resize({n, d});
    }
    Matrix dw = Matrix::from_shape({n, d});
    if (becke)
    {
        becke->response(points.data(), n, dw.data());
    }
    else
    {
        dw.fill(0.);
    }
    std::vector<double> energy(n);
    std::vector<Derivative> deriv(m);
    for (int g = 0; g < block.ng; ++g)
    {
        const auto& p = points[g];
        std::array<double, 2> rho{};
        for (std::size_t i = 0; i < m; ++i)
        {
            const int a = block.ao[i];
            const int center = pack.shell_atom[a];
            deriv[i].evaluate(pack.shells[a], p);
            for (int s = 0; s < 2; ++s)
            {
                rho[s] += block.phi(g, i) * phi_p[s](g, i);
                for (int k = 0; k < 3; ++k)
                {
                    const double delta = 2 * deriv[i].grad[k] * phi_p[s](g, i);
                    if (becke)
                        drho[s](g, 3 * p.parent_atom + k) += delta;
                    drho[s](g, 3 * center + k) -= delta;
                }
            }
        }
        const auto xc = lsda_derivatives(rho[0], rho[1]);
        energy[g] = xc.energy;
        for (int k = 0; k < 3; ++k)
            kernel[block.g0 + g][k] = xc.f[k] * p.weight;
        for (int s = 0; s < 2; ++s)
        {
            for (std::size_t x = 0; x < d; ++x)
                weights[s](g, x) = dw(g, x) * xc.v[s];
        }
        basis_terms(pack, block, g, p, becke != nullptr, deriv, density, phi_p, xc, fock, h);
    }
    if (becke)
        becke->accumulate_curvature(points, energy.data(), dw.data(), h.data());
    // Remaining terms: w_x v rho_y + w_y v rho_x + w rho_x^T f rho_y.
    Spins weighted = drho;
    apply_spin_kernel(std::span(kernel).subspan(block.g0, n), weighted[0], weighted[1]);
    for (int s = 0; s < 2; ++s)
    {
        h += dot(transpose(drho[s]), weights[s]);
        weights[s] += weighted[s];
        h += dot(transpose(weights[s]), drho[s]);
    }
    Products(block).add(weights, fock);
}

struct Orbitals
{
    Spins p, weighted, occ, virt, occ_e;
    std::vector<double> gaps;

    explicit Orbitals(const SlaterDeterminant& det)
    {
        using Spin = SlaterDeterminant::Spin;
        for (int s = 0; s < 2; ++s)
        {
            const auto spin = s == 0 ? Spin::alpha : Spin::beta;
            const auto& c = det.coefficients(spin);
            const auto& eps = det.orbital_energies(spin);
            const auto no = static_cast<std::size_t>(det.n_electrons(spin));
            for (std::size_t i = 0; i < eps.size(); ++i)
            {
                if (det.occupations(spin)(i) != (i < no ? 1. : 0.))
                    throw std::invalid_argument("LSDA Hessian requires integer occupations");
            }
            p[s] = det.density(spin);
            weighted[s] = xt::zeros<double>(p[s].shape());
            if (!no)
                continue;
            occ[s] = xt::view(c, xt::all(), xt::range(0, no));
            occ_e[s] = occ[s];
            for (std::size_t i = 0; i < no; ++i)
            {
                for (std::size_t mu = 0; mu < c.shape()[0]; ++mu)
                    occ_e[s](mu, i) *= eps(i);
                for (std::size_t a = no; a < eps.size(); ++a)
                    gaps.push_back(eps(a) - eps(i));
            }
            weighted[s] = dot(occ_e[s], transpose(occ[s]));
            virt[s] = xt::view(c, xt::all(), xt::range(no, eps.size()));
        }
    }

    void project(const Spins& f, double* b, const RealMatrix* overlap = nullptr) const
    {
        for (int s = 0; s < 2; ++s)
        {
            if (!virt[s].size())
                continue;
            RealMatrix rhs = dot(f[s], occ[s]);
            if (overlap)
                rhs -= dot(*overlap, occ_e[s]);
            const RealMatrix vo = dot(transpose(virt[s]), rhs);
            b = std::copy_n(vo.data(), vo.size(), b);
        }
    }

    Spins trial(const double* u) const
    {
        Spins delta;
        for (int s = 0; s < 2; ++s)
        {
            if (!virt[s].size())
            {
                delta[s] = xt::zeros<double>(p[s].shape());
                continue;
            }
            RealMatrix x = RealMatrix::from_shape({virt[s].shape()[1], occ[s].shape()[1]});
            std::copy_n(u, x.size(), x.data());
            u += x.size();
            const RealMatrix t = dot(virt[s], dot(x, transpose(occ[s])));
            delta[s] = t + transpose(t);
        }
        return delta;
    }
};

// For a dense solve, project Q directly as t[g,ai] = phi_a(g) phi_i(g).
// Form the three independent blocks 2 t_s^T diag(w f_st) t_t once,
// instead of applying the AO kernel to every unit rotation separately.
void add_projected_kernel(const Orbitals& mo, const XCGridBasis& basis, const Kernel& kernel, RealMatrix& a)
{
    const int n = static_cast<int>(a.shape()[0]);
    for (const auto& block : basis.blocks)
    {
        if (block.ao.empty())
            continue;
        const int rows = block.ng;
        Spins products;
        int offset = 0;
        for (int s = 0; s < 2; ++s)
        {
            if (!mo.virt[s].size())
                continue;
            const auto project = [&](const RealMatrix& c) -> RealMatrix {
                RealMatrix sub = RealMatrix::from_shape({block.ao.size(), c.shape()[1]});
                for (std::size_t j = 0; j < c.shape()[1]; ++j)
                {
                    for (std::size_t i = 0; i < block.ao.size(); ++i)
                        sub(i, j) = c(block.ao[i], j);
                }
                return dot(block.phi, sub);
            };
            const RealMatrix o = project(mo.occ[s]);
            const RealMatrix v = project(mo.virt[s]);
            const auto no = o.shape()[1];
            const auto nv = v.shape()[1];
            auto& right = products[s];
            right.resize({static_cast<std::size_t>(rows), no * nv});
            for (std::size_t i = 0; i < no; ++i)
            {
                for (std::size_t j = 0; j < nv; ++j)
                {
                    for (int g = 0; g < rows; ++g)
                        right(g, i * nv + j) = o(g, i) * v(g, j);
                }
            }
            const int width = static_cast<int>(no * nv);
            RealMatrix weighted = RealMatrix::from_shape(right.shape());
            int start = 0;
            for (int t = 0; t <= s; ++t)
            {
                const auto& left = products[t];
                if (!left.size())
                    continue;
                const int height = static_cast<int>(left.shape()[1]);
                for (int j = 0; j < width; ++j)
                {
                    for (int g = 0; g < rows; ++g)
                        weighted(g, j) = kernel[block.g0 + g][s + t] * right(g, j);
                }
                linalg::internal::gemm('T', 'N', height, width, rows, 2., left.data(), rows, weighted.data(), rows, 1.,
                                       a.data() + static_cast<std::ptrdiff_t>(offset) * n + start, n);
                start += height;
            }
            offset += width;
        }
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < i; ++j)
            a(i, j) = a(j, i);
    }
}

// Static coupled response (Pople et al., Int. J. Quantum Chem. Symp. 13,
// 225, 1979). Pack virtual rows contiguously, alpha before beta. In small
// spaces forming the operator once costs fewer actions than all PCG steps.
RealMatrix relax(const Orbitals& mo, const ExactJK& jk, const XCGridBasis& basis, const Kernel& kernel,
                 const RealMatrix& rhs, double memory_mb)
{
    const auto n = mo.gaps.size();
    const auto d = rhs.shape()[1];
    // Budget 5% for the dense matrix and factorization workspace.
    // Small and negative gaps make the PCG preconditioner unreliable.
    const double budget = memory_mb * 5e4;
    const double dense_bytes = 3. * sizeof(double) * n * n;
    const bool small_gap = *std::ranges::min_element(mo.gaps) < 1e-3;
    if (small_gap && dense_bytes > budget)
    {
        throw std::runtime_error("LSDA Hessian: small-gap response requires " + std::to_string(dense_bytes) +
                                 " bytes of dense workspace. Raise the budget with set_max_memory_mb().");
    }
    const auto batch = [&](std::size_t count) {
        const double bytes = 8. * (8 * mo.p[0].size() + 4 * n + std::size_t{4} * XCGridBasis::kBlockSize);
        return static_cast<std::size_t>(std::clamp(budget / bytes, 1., static_cast<double>(count)));
    };
    const auto action = [&](const RealVector& input, const XCGridBasis& tiles) {
        Directions trial(input.size() / n);
        for (std::size_t j = 0; j < trial.size(); ++j)
            trial[j] = mo.trial(input.data() + j * n);
        const auto induced = response(jk, tiles, kernel, trial);
        RealVector result = RealVector::from_shape({input.size()});
        for (std::size_t j = 0; j < trial.size(); ++j)
            mo.project(induced[j], result.data() + j * n);
        for (std::size_t k = 0; k < input.size(); ++k)
            result(k) += mo.gaps[k % n] * input(k);
        return result;
    };
    const auto apply = [&](const RealVector& input) { return action(input, basis); };
    RealMatrix u = RealMatrix::from_shape(rhs.shape());
    if (dense_bytes <= budget && (small_gap || n <= 16 * d))
    {
        RealMatrix a = RealMatrix::from_shape({n, n});
        for (std::size_t start = 0; start < n; start += batch(n))
        {
            const auto width = std::min(batch(n), n - start);
            RealVector columns = xt::zeros<double>({n * width});
            for (std::size_t j = 0; j < width; ++j)
                columns(j * n + start + j) = 1;
            const auto values = action(columns, XCGridBasis{});
            std::copy_n(values.data(), values.size(), a.data() + start * n);
        }
        add_projected_kernel(mo, basis, kernel, a);
        u = xt::linalg::solve(a, rhs);
    }
    else
    {
        for (std::size_t start = 0; start < d; start += batch(d))
        {
            const auto width = std::min(batch(d), d - start);
            RealVector b = RealVector::from_shape({n * width});
            RealVector diag = RealVector::from_shape(b.shape());
            std::vector<double> scales(width);
            for (std::size_t j = 0; j < width; ++j)
            {
                const double* col = rhs.data() + (start + j) * n;
                scales[j] = std::sqrt(std::inner_product(col, col + n, col, 0.));
                for (std::size_t k = 0; k < n; ++k)
                {
                    diag(j * n + k) = mo.gaps[k];
                    b(j * n + k) = scales[j] > 0 ? col[k] / scales[j] : 0.;
                }
            }
            const auto x = linalg::solve_pcg(apply, diag, b, 1e-11, 200);
            for (std::size_t j = 0; j < width; ++j)
            {
                for (std::size_t k = 0; k < n; ++k)
                    u(k, start + j) = x(j * n + k) * scales[j];
            }
        }
    }
    for (std::size_t start = 0; start < d; start += batch(d))
    {
        const auto width = std::min(batch(d), d - start);
        RealVector values = RealVector::from_shape({n * width});
        std::copy_n(u.data() + start * n, values.size(), values.data());
        const auto actual = apply(values);
        for (std::size_t j = 0; j < width; ++j)
        {
            double norm = 0;
            for (std::size_t k = 0; k < n; ++k)
            {
                const double error = actual(j * n + k) - rhs(k, start + j);
                norm += error * error;
            }
            if (!(norm < 1e-16))
                throw std::runtime_error("LSDA Hessian: excessive coupled response residual");
        }
    }
    return u;
}

double contract(const RealMatrix& a, const RealMatrix& b)
{
    return std::inner_product(a.data(), a.data() + a.size(), b.data(), 0.);
}

// Evaluate W=P F P by the product rule. Write M=-P S' P and collect
// the terms linear in the rotations using self-adjoint G, so only G[M]
// is needed in addition to the solve. The rotation contribution is 2 B^T U.
void add_relaxation(const Orbitals& mo, const ExactJK& jk, const XCGridBasis& basis, const Kernel& kernel,
                    const std::vector<RealMatrix>& overlap, const Directions& fock, Matrix& h, double memory_mb)
{
    const auto d = fock.size();
    Directions metric(d);
    for (std::size_t x = 0; x < d; ++x)
    {
        for (int s = 0; s < 2; ++s)
            metric[x][s] = -dot(mo.p[s], dot(overlap[x], mo.p[s]));
    }
    auto full = response(jk, basis, kernel, metric);
    RealMatrix b = RealMatrix::from_shape({mo.gaps.size(), d});
    for (std::size_t y = 0; y < d; ++y)
    {
        for (int s = 0; s < 2; ++s)
        {
            full[y][s] += fock[y][s];
            const RealMatrix t = dot(mo.p[s], dot(overlap[y], mo.weighted[s]));
            for (std::size_t x = 0; x < d; ++x)
            {
                h(x, y) += contract(metric[y][s], fock[x][s]) + contract(metric[x][s], full[y][s]) +
                           2 * contract(overlap[x], t);
            }
        }
        if (!mo.gaps.empty())
            mo.project(full[y], b.data() + y * mo.gaps.size(), &overlap[y]);
    }
    if (!mo.gaps.empty())
    {
        const RealMatrix u = relax(mo, jk, basis, kernel, -b, memory_mb);
        h += 2 * dot(transpose(b), u);
    }
}

Matrix skeleton(IntegralView pack, const Matrix& p, const RealMatrix& w)
{
    const IntegralSecondDerivPack second(pack);
    const int d = 3 * second.n_atoms;
    Matrix h = xt::zeros<double>({d, d});
    for (int x = 0; x < d; ++x)
    {
        for (int y = 0; y < d; ++y)
        {
            double acc = second.d2V_nuc(x / 3, x % 3, y / 3, y % 3);
            const auto offset = (x * d + y) * p.size();
            for (std::size_t k = 0; k < p.size(); ++k)
            {
                const auto i = offset + k;
                acc += p.data()[k] * (second.d2T.data()[i] + second.d2V.data()[i]) - w.data()[k] * second.d2S.data()[i];
            }
            h(x, y) = acc;
        }
    }
    accumulate_two_electron_hessian(h, pack, p, 0.);
    return h;
}
} // namespace

xt::xtensor<double, 2> uks_lsda_hessian(IntegralView pack, const ExactJK& jk, const SlaterDeterminant& det,
                                        const MolecularGrid& grid, const BeckeGrid* becke, double memory_mb)
{
    const Orbitals mo(det);
    const Matrix total = mo.p[0] + mo.p[1];
    Matrix h = skeleton(pack, total, mo.weighted[0] + mo.weighted[1]);
    const IntegralDerivPack first(pack);
    xt::xtensor<double, 4> common = first.dT + first.dV;
    accumulate_two_electron_fock_derivative(common, pack, total, 0.);
    const auto d = h.shape()[0];
    Directions fock(d);
    std::vector<RealMatrix> overlap(d);
    for (std::size_t x = 0; x < d; ++x)
    {
        overlap[x] = xt::view(first.dS, x / 3, x % 3, xt::all(), xt::all());
        fock[x][0] = xt::view(common, x / 3, x % 3, xt::all(), xt::all());
        fock[x][1] = fock[x][0];
    }
    XCGridBasis basis;
    basis.build(grid, pack.shells, pack.n_ao_cart(), true);
    Kernel kernel(grid.points.size());
    const int workers = std::min(omp_get_max_threads(), std::max(1, static_cast<int>(basis.blocks.size())));
    std::vector<Directions> local(workers, Directions(d));
    for (auto& directions : local)
    {
        for (auto& pair : directions)
        {
            for (auto& matrix : pair)
                matrix = xt::zeros<double>(total.shape());
        }
    }
    std::vector<Matrix> partial(workers, xt::zeros<double>(h.shape()));
    std::vector<std::exception_ptr> failures(workers);
#pragma omp parallel for schedule(static) num_threads(workers)
    for (const auto& block : basis.blocks)
    {
        const int t = omp_get_thread_num();
        try
        {
            if (!block.ao.empty())
            {
                integrate_tile(pack, block, std::span(grid.points).subspan(block.g0, block.ng), becke, mo.p, kernel,
                               local[t], partial[t]);
            }
        }
        catch (...)
        {
            failures[t] = std::current_exception();
        }
    }
    for (int t = 0; t < workers; ++t)
    {
        if (failures[t])
            std::rethrow_exception(failures[t]);
        h += partial[t];
        for (std::size_t x = 0; x < d; ++x)
        {
            for (int s = 0; s < 2; ++s)
                fock[x][s] += local[t][x][s];
        }
    }
    add_relaxation(mo, jk, basis, kernel, overlap, fock, h, memory_mb);
    if (!xt::all(xt::isfinite(h)) || xt::amax(xt::abs(h - transpose(h)))() > 1e-8)
        throw std::runtime_error("LSDA Hessian: nonfinite or asymmetric coupled response");
    return 0.5 * (h + transpose(h));
}
} // namespace ATV::cpu::scf::internal
