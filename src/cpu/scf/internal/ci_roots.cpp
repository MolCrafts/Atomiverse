/// @file cpu/scf/internal/ci_roots.cpp
/// @brief Fixed-orbital determinant CI with spin resolution in degenerate subspaces.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::scf::internal
{
namespace
{
using linalg::internal::gemm;
using Matrix = xt::xtensor<double, 2>;
constexpr double spin_residual_squared = 1e-16;

double energy_precision(double energy)
{
    return 8 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(energy));
}

// Roundoff can mix eigenvectors by O(energy precision / gap), even when
// the eigenvalues are distinct. S^2 amplifies that mixing by at most 12:
// S >= 4 needs at least C(8,4)^2 determinants, beyond the dense CI limit.
// Group adjacent roots for spin resolution only. Ordering still uses the
// original eigenvalues and ties only at energy_precision.
bool resolve_together(double lower, double upper)
{
    return upper - lower <= 12 * energy_precision(lower) / std::sqrt(spin_residual_squared);
}

struct Spectrum
{
    std::vector<double> values;
    std::vector<double> vectors; // contiguous LAPACK columns
};

// Include a sentinel eigenvalue. If it belongs to the last requested group,
// retain the complete block so that a spin rotation never loses a partner.
Spectrum lowest(const Matrix& h, int count)
{
    const int n = static_cast<int>(h.shape(0));
    if (n == 0)
        return {};
    const int first = 1;
    const int lw = 64 * n;
    const int liw = 10 * n;
    const double zero = 0;
    std::vector<double> work(lw);
    std::vector<int> iwork(liw);
    std::vector<int> support(2 * h.shape(0));
    Spectrum result;
    result.values.resize(n);
    int last = std::min(n, count + 1);
    for (;;)
    {
        auto copy = h;
        result.vectors.resize(h.shape(0) * last);
        int found = 0;
        int info = 0;
        dsyevr_("V", "I", "L", &n, copy.data(), &n, &zero, &zero, &first, &last, &zero, &found, result.values.data(),
                result.vectors.data(), &n, support.data(), work.data(), &lw, iwork.data(), &liw, &info);
        if (info != 0 || found != last ||
            !std::all_of(result.values.begin(), result.values.begin() + last,
                         [](double e) { return std::isfinite(e); }))
            throw std::runtime_error("CI: symmetric eigensolve failed");
        if (last == n || !resolve_together(result.values[count - 1], result.values[count]))
            break;
        last = n;
    }
    result.values.resize(last);
    return result;
}

// Exchange of alpha and beta strings commutes with the spin-free Hamiltonian.
// For i<j the basis is (|ij> +/- |ji>)/sqrt(2). Only the even sector
// contains |ii>. Two half-size cubic reductions cost about D^3/4.
Spectrum parity_block(const Matrix& h, int strings, int parity, int count)
{
    const int d = strings * strings;
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < strings; ++i)
    {
        for (int j = i + (parity < 0 ? 1 : 0); j < strings; ++j)
            pairs.emplace_back(i * strings + j, j * strings + i);
    }
    const auto n = pairs.size();
    auto block = Matrix::from_shape({n, n});
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto [a, b] = pairs[i];
        for (std::size_t j = i; j < n; ++j)
        {
            const auto [u, v] = pairs[j];
            double element = h(a, u);
            if (a != b && u != v)
            {
                element += parity * h(a, v);
            }
            else if (a != b || u != v)
            {
                element *= std::numbers::sqrt2;
            }
            block(i, j) = block(j, i) = element;
        }
    }
    auto eigen = lowest(block, count);
    std::vector<double> expanded(eigen.values.size() * d);
    for (std::size_t r = 0; r < eigen.values.size(); ++r)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto [a, b] = pairs[i];
            const double value = eigen.vectors[r * n + i] / (a == b ? 1.0 : std::numbers::sqrt2);
            expanded[r * d + a] = value;
            expanded[r * d + b] = parity * value;
        }
    }
    eigen.vectors = std::move(expanded);
    return eigen;
}

Spectrum balanced_spectrum(const Matrix& h, int strings, int count)
{
    const auto even = parity_block(h, strings, 1, count);
    const auto odd = parity_block(h, strings, -1, count);
    const auto d = h.shape(0);
    std::size_t i = 0;
    std::size_t j = 0;
    Spectrum merged;
    while (i < even.values.size() || j < odd.values.size())
    {
        const bool take_even = j == odd.values.size() || (i < even.values.size() && even.values[i] <= odd.values[j]);
        const auto& sector = take_even ? even : odd;
        const auto r = take_even ? i++ : j++;
        if (merged.values.size() >= static_cast<std::size_t>(count) &&
            !resolve_together(merged.values.back(), sector.values[r]))
            break;
        merged.values.push_back(sector.values[r]);
        const auto* column = sector.vectors.data() + r * d;
        merged.vectors.insert(merged.vectors.end(), column, column + d);
    }
    return merged;
}

// In Ms=0, S^2 = S- S+. Apply the signed links and their transpose to
// every column, O(K D n_orb) work without constructing a dense spin matrix.
std::vector<double> spin_action(const Spectrum& roots, const std::vector<std::uint64_t>& strings, int orbitals,
                                int occupied)
{
    std::vector<double> action(roots.vectors.size());
    if (occupied == 0 || occupied == orbitals)
        return action;
    const auto plus = enumerate_strings(orbitals, occupied + 1);
    const auto minus = enumerate_strings(orbitals, occupied - 1);
    std::vector<std::size_t> alpha(1U << orbitals);
    std::vector<std::size_t> beta(1U << orbitals);
    for (std::size_t i = 0; i < plus.size(); ++i)
        alpha[plus[i]] = i;
    for (std::size_t i = 0; i < minus.size(); ++i)
        beta[minus[i]] = i;
    struct Link
    {
        std::size_t source, destination;
        int sign;
    };
    std::vector<Link> links;
    const auto d = strings.size() * strings.size();
    for (std::size_t i = 0; i < d; ++i)
    {
        const auto a = strings[i / strings.size()];
        const auto b = strings[i % strings.size()];
        for (int p : occ_list(b & ~a))
        {
            const auto bit = std::uint64_t{1} << p;
            // All alpha creators precede beta creators. Doubly occupied
            // orbitals below p contribute two to the parity.
            const int phase = occupied + std::popcount((a ^ b) & (bit - 1));
            links.push_back({i, alpha[a | bit] * minus.size() + beta[b ^ bit], phase % 2 ? -1 : 1});
        }
    }
    std::vector<double> raised(plus.size() * minus.size());
    for (std::size_t r = 0; r < roots.values.size(); ++r)
    {
        std::ranges::fill(raised, 0.);
        for (auto link : links)
            raised[link.destination] += link.sign * roots.vectors[r * d + link.source];
        for (auto link : links)
            action[r * d + link.source] += link.sign * raised[link.destination];
    }
    return action;
}

void resolve_spin(Spectrum& roots, std::vector<double>& spin, int d)
{
    const int n = static_cast<int>(roots.values.size());
    for (int start = 0, end = 0; start < n; start = end)
    {
        end = start + 1;
        while (end < n && resolve_together(roots.values[end - 1], roots.values[end]))
            ++end;
        const int k = end - start;
        if (k == 1)
            continue;
        const auto size = static_cast<std::size_t>(k);
        auto projected = Matrix::from_shape({size, size});
        auto* c = roots.vectors.data() + static_cast<std::size_t>(start) * d;
        auto* sc = spin.data() + static_cast<std::size_t>(start) * d;
        gemm('T', 'N', k, k, d, 1., c, d, sc, d, 0., projected.data(), k);
        auto rotation = lowest(projected, k);
        // The spin eigenvectors U are in the Hamiltonian eigenbasis. Resolve
        // U^T diag(E - E0) U within each spin sector, keeping small splittings
        // accurate by subtracting the common energy before the projection.
        const double base = roots.values[start];
        const double precision = energy_precision(base);
        if (roots.values[end - 1] - base > precision)
        {
            std::vector<double> energies(k);
            for (int first = 0, last = 0; first < k; first = last)
            {
                last = first + 1;
                while (last < k && std::round(rotation.values[last]) == std::round(rotation.values[first]))
                    ++last;
                const int width = last - first;
                auto* u = rotation.vectors.data() + first * size;
                for (int j = 0; j < width; ++j)
                {
                    for (int i = 0; i < k; ++i)
                        projected(j, i) = (roots.values[start + i] - base) * u[j * k + i];
                }
                const auto m = static_cast<std::size_t>(width);
                auto block = Matrix::from_shape({m, m});
                gemm('T', 'N', width, width, k, 1., u, k, projected.data(), k, 0., block.data(), width);
                const auto sector = lowest(block, width);
                gemm('N', 'N', k, width, width, 1., u, k, sector.vectors.data(), width, 0., projected.data(), k);
                std::copy_n(projected.data(), k * width, u);
                std::ranges::copy(sector.values, energies.begin() + first);
            }
            // First sort strictly by energy. Restore spin order only inside
            // numerical ties, without a non-transitive sort comparator.
            std::vector<int> order(k);
            std::iota(order.begin(), order.end(), 0);
            std::ranges::sort(order, {}, [&](int i) { return energies[i]; });
            for (int first = 0, last = 0; first < k; first = last)
            {
                last = first + 1;
                while (last < k && energies[order[last]] - energies[order[first]] <= precision)
                    ++last;
                std::sort(order.begin() + first, order.begin() + last);
            }
            // The original eigenvalues are already sorted. Match the spin
            // columns to them without rounding the energies a second time.
            for (int j = 0; j < k; ++j)
                std::copy_n(rotation.vectors.data() + order[j] * size, k, projected.data() + j * size);
            std::ranges::copy(projected, rotation.vectors.begin());
        }
        std::vector<double> rotated(size * d);
        for (double* columns : {c, sc})
        {
            gemm('N', 'N', d, k, k, 1., columns, d, rotation.vectors.data(), k, 0., rotated.data(), d);
            std::ranges::copy(rotated, columns);
        }
    }
}

int multiplicity(const double* c, const double* sc, int d)
{
    const double s2 = std::inner_product(c, c + d, sc, 0.);
    if (!std::isfinite(s2) || s2 < -1e-10)
        throw std::runtime_error("CI: invalid spin expectation");
    const int s = static_cast<int>(std::round((std::sqrt(1 + 4 * s2) - 1) / 2));
    double error = 0.;
    for (int i = 0; i < d; ++i)
    {
        const double diff = sc[i] - s * (s + 1) * c[i];
        error += diff * diff;
    }
    if (!(error <= spin_residual_squared))
        throw std::runtime_error("CI: root is not spin pure");
    return 2 * s + 1;
}

double check_roots(const Matrix& h, const Spectrum& roots)
{
    const int d = static_cast<int>(h.shape(0));
    const int k = static_cast<int>(roots.values.size());
    const auto* c = roots.vectors.data();
    std::vector<double> hc(roots.vectors.size());
    std::vector<double> gram(roots.values.size() * k);
    gemm('N', 'N', d, k, d, 1., h.data(), d, c, d, 0., hc.data(), d);
    gemm('T', 'N', k, k, d, 1., c, d, c, d, 0., gram.data(), k);
    double ground = 0.;
    for (int r = 0; r < k; ++r)
    {
        for (int j = 0; j <= r; ++j)
        {
            if (!(std::abs(gram[r * k + j] - (r == j ? 1. : 0.)) <= 1e-10))
                throw std::runtime_error("CI: roots are not orthonormal");
        }
        double residual = 0.;
        for (int i = r * d; i < (r + 1) * d; ++i)
        {
            const double value = hc[i] - roots.values[r] * c[i];
            residual += value * value;
        }
        residual = std::sqrt(residual / gram[r * k + r]);
        if (!(residual <= 1e-10))
            throw std::runtime_error("CI: root residual exceeds 1e-10 Ha");
        if (r == 0)
            ground = residual;
    }
    return ground;
}
} // namespace

CiSolution dense_ci_solve(const Matrix& h, const xt::xtensor<double, 4>& g, double v_shift, int n_alpha, int n_beta,
                          CiDiagnostics* diagnostics, CiRoots* roots, int n_states)
{
    const int orbitals = static_cast<int>(h.shape(0));
    const int d = static_cast<int>(ci_dimension(orbitals, n_alpha, n_beta, n_states));
    if ((roots && n_alpha != n_beta) || (!roots && n_states != 1))
        throw std::invalid_argument("CI: root output requires a spin-balanced sector and destination");
    CiSolution sol;
    sol.alphas = enumerate_strings(orbitals, n_alpha);
    sol.betas = n_alpha == n_beta ? sol.alphas : enumerate_strings(orbitals, n_beta);
    if (sol.alphas.size() * sol.betas.size() != static_cast<std::size_t>(d))
        throw std::logic_error("CI: incomplete determinant sector");
    // Each normalized column has these populations because every determinant does.
    for (auto a : sol.alphas)
    {
        if (std::popcount(a) != n_alpha)
            throw std::logic_error("CI: invalid alpha population");
    }
    for (auto b : sol.betas)
    {
        if (std::popcount(b) != n_beta)
            throw std::logic_error("CI: invalid beta population");
    }
    const auto matrix = ci_matrix(sol.alphas, sol.betas, h, g, 0.);
    auto eigen = n_alpha == n_beta ? balanced_spectrum(matrix, static_cast<int>(sol.alphas.size()), n_states)
                                   : lowest(matrix, 1);
    if (roots)
    {
        auto spin = spin_action(eigen, sol.alphas, orbitals, n_alpha);
        resolve_spin(eigen, spin, d);
        roots->multiplicities.resize(n_states);
        roots->energies.resize(n_states);
        for (int r = 0; r < n_states; ++r)
        {
            const auto offset = static_cast<std::size_t>(r) * d;
            roots->multiplicities[r] = multiplicity(eigen.vectors.data() + offset, spin.data() + offset, d);
            roots->energies[r] = eigen.values[r] + v_shift;
        }
    }
    const double residual = check_roots(matrix, eigen);
    if (diagnostics)
        *diagnostics = {residual, static_cast<double>(n_alpha), static_cast<double>(n_beta)};
    sol.energy = eigen.values.front() + v_shift;
    if (!std::isfinite(sol.energy))
        throw std::runtime_error("CI: invalid total energy");
    sol.c.resize({static_cast<std::size_t>(d)});
    std::copy_n(eigen.vectors.data(), d, sol.c.data());
    return sol;
}
} // namespace ATV::cpu::scf::internal
