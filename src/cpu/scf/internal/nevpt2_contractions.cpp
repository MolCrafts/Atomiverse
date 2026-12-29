/// Strong contraction in determinant space.
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal
{
namespace
{
using Mask = std::uint64_t;
using Matrix = xt::xtensor<double, 2>;

struct Pattern
{
    std::array<int, 3> orbitals{};
    double shift = 0;
};

/// @brief Spin sums per spatial occupation, with one row per model root.
struct SpinSums
{
    xt::xtensor<double, 3> gram;
    Matrix moments;
};

/// @brief Determinant of the reference in the common basis.
struct Ket
{
    Mask alpha, beta;
};

/// @brief Active strings of one electron count, with every core orbital filled.
struct Sector
{
    std::vector<Mask> alphas, betas;
    xt::xtensor<double, 2> dyall;                    ///< Dyall Hamiltonian minus the CAS energy [Ha].
    std::vector<std::vector<std::size_t>> connected; ///< Reference determinants that reach each row.
};

/// Patterns contracted at once.
constexpr std::size_t batch = 32;

/// @brief Reads one (i b|c d) matrix of the CASSCF block at a time. The expanded pair stays in cache instead of
///        a full quarter transform in memory.
class PairMatrices
{
  public:
    PairMatrices(std::span<const double> first, int orbitals, int ao, bool packed)
        : first_(first), ao_(ao), width_(packed ? ao * (ao + 1) / 2 : ao * ao), packed_(packed)
    {
        if (first.size() < static_cast<std::size_t>(orbitals) * ao * width_)
            throw std::invalid_argument("NEVPT2: incomplete CASSCF integral block");
        if (packed)
            scratch_.resize(static_cast<std::size_t>(ao) * ao);
    }
    [[nodiscard]] const double* operator()(int i, int b)
    {
        const auto* source = first_.data() + (static_cast<std::ptrdiff_t>(i) * ao_ + b) * width_;
        if (!packed_)
            return source;
        CasscfCycle::unpack_pairs(source, scratch_.data(), 1, ao_);
        return scratch_.data();
    }

  private:
    std::span<const double> first_;
    std::vector<double> scratch_;
    int ao_, width_;
    bool packed_;
};

/// @brief Mean-field potential of the inactive and the active density in the AO basis.
///
/// The remaining density index is contracted directly against (i b|c d): J accumulates in (c,d), K in (b,d).
Matrix mean_field_potential(PairMatrices& pairs, const Matrix& coefficients, const Matrix& dm, int core, int virt)
{
    const auto ao = static_cast<int>(coefficients.shape(0));
    Matrix potential = xt::zeros<double>({ao, ao});
    std::vector<double> weight(ao);
    for (int i = 0; i < virt; ++i)
    {
        for (int b = 0; b < ao; ++b)
        {
            weight[b] = i < core ? 2 * coefficients(b, i) : 0;
            if (i >= core)
            {
                for (int j = core; j < virt; ++j)
                    weight[b] += coefficients(b, j) * dm(i - core, j - core);
            }
        }
        for (int b = 0; b < ao; ++b)
        {
            const auto* matrix = pairs(i, b);
            for (int c = 0; c < ao; ++c)
            {
                const double* row = matrix + static_cast<std::ptrdiff_t>(c) * ao;
                for (int d = 0; d < ao; ++d)
                {
                    potential(c, d) += weight[b] * row[d];
                    potential(b, d) -= 0.5 * weight[c] * row[d];
                }
            }
        }
    }
    return potential;
}

/// @brief Fix the rotation inside each degenerate subspace of `vectors`.
/// @param frame AO coefficients of the block that `vectors` rotates.
void orient_degenerate(const auto& values, const Matrix& frame, auto& vectors)
{
    const int size = static_cast<int>(values.size());
    // Strong contraction takes a quotient per spatial pattern, so an
    // arbitrary rotation of degenerate eigenvectors can change the sum.
    // Orient each remaining subspace along a well-resolved AO projection.
    for (int first = 0; first < size;)
    {
        int last = first + 1;
        while (last < size && values(last) - values(first) <= 1e-10)
            ++last;
        for (int k = first; k + 1 < last; ++k)
        {
            Matrix block = xt::view(vectors, xt::all(), xt::range(k, last));
            const Matrix projected = xt::linalg::dot(frame, block);
            const auto norms = xt::eval(xt::sum(xt::square(projected), {1}));
            const auto pivot = xt::argmax(norms >= 0.25 * xt::amax(norms)())();
            // Householder reflection maps the pivot row to +/- e_1.
            xt::xtensor<double, 1> v = xt::view(projected, pivot, xt::all());
            v(0) += std::copysign(std::sqrt(norms(pivot)), v(0));
            v /= xt::linalg::norm(v);
            block -= 2.0 * xt::linalg::outer(xt::linalg::dot(block, v), v);
            xt::view(vectors, xt::all(), xt::range(k, last)) = block;
        }
        first = last;
    }
}

/// @brief Canonicalize only the inactive and the virtual block of the Fock matrix.
///
/// The active CI and integrals remain in the same basis, including at natural degeneracies.
/// @param[out] eps Energies of the rotated blocks [Ha], zero for active orbitals.
Matrix canonical_rotation(const Matrix& fock, const Matrix& coefficients, int core, int virt, std::vector<double>& eps)
{
    const int n = static_cast<int>(fock.shape(0));
    Matrix rotation = xt::eye<double>(n);
    eps.assign(n, 0.);
    for (auto [start, end] : {std::pair{0, core}, std::pair{virt, n}})
    {
        if (start == end)
            continue;
        const auto size = static_cast<std::size_t>(end - start);
        Matrix f = Matrix::from_shape({size, size});
        for (int p = start; p < end; ++p)
        {
            for (int q = start; q < end; ++q)
                f(p - start, q - start) = fock(p, q);
        }
        auto [values, vectors] = xt::linalg::eigh(f);
        orient_degenerate(values, Matrix(xt::view(coefficients, xt::all(), xt::range(start, end))), vectors);
        for (int p = start; p < end; ++p)
        {
            eps[p] = values(p - start);
            for (int q = start; q < end; ++q)
                rotation(q, p) = vectors(q - start, p - start);
        }
    }
    return rotation;
}

/// @brief (p i|q j) with i, j below `virt` in the canonical basis, in the order that ci_element reads.
///
/// In every <bra|H|CAS> the ket supplies both annihilation indices, so no other block is needed. The first
/// index of the CASCI intermediate still needs the core rotation.
xt::xtensor<double, 4> canonical_integrals(PairMatrices& pairs, const Matrix& coefficients, const Matrix& rotation,
                                           int virt)
{
    using linalg::internal::gemm;
    const int n = static_cast<int>(rotation.shape(0));
    const int ao = static_cast<int>(coefficients.shape(0));
    const Matrix canonical = xt::linalg::dot(coefficients, rotation);
    auto g = xt::empty<double>({n, virt, n, virt});
    std::vector<double> half(static_cast<std::size_t>(ao) * virt);
    std::vector<double> block(static_cast<std::size_t>(ao) * n * virt);
    std::vector<double> work(g.size());
    for (int i = 0; i < virt; ++i)
    {
        for (int b = 0; b < ao; ++b)
        {
            // (i b|c d) -> (i b|j d) -> (i b|q j)
            gemm('N', 'T', ao, virt, ao, 1, pairs(i, b), ao, canonical.data(), n, 0, half.data(), ao);
            gemm('T', 'T', virt, n, ao, 1, half.data(), ao, canonical.data(), n, 0,
                 block.data() + static_cast<std::ptrdiff_t>(b) * n * virt, virt);
        }
        gemm('N', 'T', n * virt, n, ao, 1, block.data(), n * virt, canonical.data(), n, 0,
             work.data() + static_cast<std::ptrdiff_t>(i) * n * n * virt, n * virt);
    }
    for (int p = 0; p < n; ++p)
    {
        gemm('N', 'T', n * virt, virt, virt, 1, work.data() + static_cast<std::ptrdiff_t>(p) * n * virt, n * n * virt,
             rotation.data(), n, 0, g.data() + static_cast<std::ptrdiff_t>(p) * virt * n * virt, n * virt);
    }
    return g;
}

/// @brief Energy of the class with two holes and two particles.
///
/// It leaves the active wavefunction unchanged. Sum ordered pairs analytically, including the exchange
/// interference for equal spins.
double sijrs_energy(const xt::xtensor<double, 4>& g, const std::vector<double>& eps, int core, int virt)
{
    const int n = static_cast<int>(eps.size());
    double energy = 0;
    for (int i = 0; i < core; ++i)
    {
        for (int j = 0; j < core; ++j)
        {
            for (int r = virt; r < n; ++r)
            {
                for (int s = virt; s < n; ++s)
                {
                    const double direct = g(r, i, s, j);
                    const double exchange = g(s, i, r, j);
                    const double norm = direct * (2 * direct - exchange);
                    if (norm != 0)
                        energy -= norm / (eps[r] + eps[s] - eps[i] - eps[j]);
                }
            }
        }
    }
    return energy;
}

/// @brief Every multiset of spatial holes and particles, with its orbital-energy shift.
std::vector<Pattern> enumerate_patterns(const std::vector<double>& eps, int core, int virt, int holes, int particles)
{
    const int n = static_cast<int>(eps.size());
    const int count = holes + particles;
    // Each pass appends one orbital to every pattern, so the order stays lexicographic.
    std::vector<Pattern> patterns(1);
    for (int k = 0; k < count; ++k)
    {
        const bool hole = k < holes;
        std::vector<Pattern> longer;
        for (const Pattern& pattern : patterns)
        {
            const int first = (k == 0 || k == holes) ? (hole ? 0 : virt) : pattern.orbitals[k - 1];
            for (int p = first; p < (hole ? core : n); ++p)
            {
                auto next = pattern;
                next.orbitals[k] = p;
                next.shift += hole ? -eps[p] : eps[p];
                longer.push_back(next);
            }
        }
        patterns = std::move(longer);
    }
    return patterns;
}

/// @brief List the reference determinants within a double excitation of each row of the sector.
void connect(Sector& sector, const std::vector<Ket>& reference, int particles)
{
    const auto dim = sector.alphas.size() * sector.betas.size();
    // Excitation rank counts occupied bra bits absent in the ket.
    // Core holes remove only shared bits. Each external particle
    // adds one, independent of its spin or spatial index.
    sector.connected.resize(dim);
    for (std::size_t d = 0; d < dim; ++d)
    {
        const Mask alpha = sector.alphas[d / sector.betas.size()];
        const Mask beta = sector.betas[d % sector.betas.size()];
        for (std::size_t j = 0; j < reference.size(); ++j)
        {
            const int rank =
                particles + std::popcount(alpha & ~reference[j].alpha) + std::popcount(beta & ~reference[j].beta);
            if (rank <= 2)
                sector.connected[d].push_back(j);
        }
    }
}

/// @brief Add norm and moment of the classes with three external indices, which create or remove one active electron.
void add_one_active(const std::vector<Pattern>& patterns, SpinSums& sums, const Matrix& roots, const Sector& sector,
                    const std::vector<Ket>& reference, const xt::xtensor<double, 4>& g, int core, int active, int holes,
                    int alpha_change)
{
    // Columns are a_u (Srsi) or a†_u (Sijr) acting on the CAS.
    // The external string contributes only a common phase.
    const auto dim = sector.connected.size();
    const auto n = roots.shape(0);
    Matrix links = xt::zeros<double>({dim, n * active});
    for (std::size_t d = 0; d < dim; ++d)
    {
        for (const auto j : sector.connected[d])
        {
            const auto& ket = reference[j];
            const Mask string = alpha_change ? ket.alpha : ket.beta;
            const Mask bra =
                alpha_change ? sector.alphas[d / sector.betas.size()] : sector.betas[d % sector.betas.size()];
            const Mask bit = bra ^ string;
            const double phase = std::popcount(string & (bit - 1)) % 2 ? -1 : 1;
            const int u = std::countr_zero(bit) - core;
            for (std::size_t a = 0; a < n; ++a)
                links(d, a * active + u) = phase * roots(a, j);
        }
    }
    const auto overlap = xt::linalg::dot(xt::transpose(links), links);
    const auto moment = xt::linalg::dot(xt::transpose(links), xt::linalg::dot(sector.dyall, links));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (patterns.size() > batch)
#endif
    for (std::size_t t = 0; t < patterns.size(); ++t)
    {
        const auto [i, j, r] = patterns[t].orbitals;
        std::array<double, 64> direct;
        std::array<double, 64> exchange;
        for (int u = 0; u < active; ++u)
        {
            direct[u] = holes == 2 ? g(r, i, core + u, j) : g(j, i, r, core + u);
            exchange[u] = holes == 2 ? g(r, j, core + u, i) : g(r, i, j, core + u);
        }
        // Opposite spins give D and X separately. Equal spins
        // give D-X. A repeated pair admits only one assignment.
        const bool repeated = holes == 2 ? i == j : j == r;
        for (int u = 0; u < active; ++u)
        {
            for (int v = 0; v < active; ++v)
            {
                double weight = direct[u] * direct[v];
                if (!repeated)
                {
                    weight += exchange[u] * exchange[v] + (direct[u] - exchange[u]) * (direct[v] - exchange[v]);
                }
                for (std::size_t a = 0; a < n; ++a)
                {
                    sums.moments(t, a) += weight * moment(a * active + u, a * active + v);
                    for (std::size_t b = a; b < n; ++b)
                        sums.gram(t, a, b) += weight * overlap(a * active + u, b * active + v);
                }
            }
        }
    }
}

/// @brief Add norm and moment of the classes with one or two external indices, over the distinct external spins.
void add_external_spins(const std::vector<Pattern>& patterns, SpinSums& sums, const Matrix& roots, const Sector& sector,
                        const std::vector<Ket>& reference, const Matrix& h, const xt::xtensor<double, 4>& g, int holes,
                        int count, int alpha_change)
{
    const auto dim = sector.connected.size();
    const auto n = roots.shape(0);
    for (unsigned spins = 0; spins < (1u << count); ++spins)
    {
        if (std::popcount(spins & ((1u << holes) - 1)) - std::popcount(spins >> holes) != alpha_change)
            continue;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (patterns.size() > batch)
#endif
        for (std::size_t offset = 0; offset < patterns.size(); offset += batch)
        // NOLINTNEXTLINE(openmp-exception-escape): only an allocation can throw, and the run cannot go on without memory
        {
            const auto rows = std::min(batch, patterns.size() - offset);
            Matrix vectors = xt::zeros<double>({rows * n, dim});
            for (std::size_t t = 0; t < rows; ++t)
            {
                const auto& indices = patterns[offset + t].orbitals;
                Mask flip[2] = {};
                bool duplicate = false;
                for (int k = 0; k < count; ++k)
                {
                    const unsigned spin = (spins >> k) & 1u;
                    // A repeated spatial index admits only the
                    // alpha/beta pair, counted in one order.
                    if (k && k != holes && indices[k] == indices[k - 1] && (spin || !((spins >> (k - 1)) & 1u)))
                        duplicate = true;
                    flip[spin] |= Mask{1} << indices[k];
                }
                if (duplicate)
                    continue;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    const Mask bra_a = sector.alphas[d / sector.betas.size()] ^ flip[1];
                    const Mask bra_b = sector.betas[d % sector.betas.size()] ^ flip[0];
                    for (const auto j : sector.connected[d])
                    {
                        const auto& ket = reference[j];
                        const double element = ci_element(bra_a, bra_b, ket.alpha, ket.beta, h, g, 0);
                        for (std::size_t a = 0; a < n; ++a)
                            vectors(t * n + a, d) += roots(a, j) * element;
                    }
                }
            }
            // BLAS sees contiguous determinant rows as columns. Apply the
            // symmetric sector Hamiltonian once for the entire root block.
            auto acted = Matrix::from_shape(vectors.shape());
            const int width = static_cast<int>(dim);
            linalg::internal::gemm('N', 'N', width, static_cast<int>(rows * n), width, 1, sector.dyall.data(), width,
                                   vectors.data(), width, 0, acted.data(), width);
            for (std::size_t t = 0; t < rows; ++t)
            {
                for (std::size_t a = 0; a < n; ++a)
                {
                    const auto start = (t * n + a) * dim;
                    const auto* x = vectors.data() + start;
                    sums.moments(offset + t, a) += std::inner_product(x, x + dim, acted.data() + start, 0.);
                    for (std::size_t b = a; b < n; ++b)
                    {
                        const auto* y = vectors.data() + (t * n + b) * dim;
                        sums.gram(offset + t, a, b) += std::inner_product(x, x + dim, y, 0.);
                    }
                }
            }
        }
    }
}
} // namespace

double nevpt2_correction(const Matrix& h0, std::span<const double> first, const CiSolution& ci, int core, int active,
                         double nuclear, const Matrix& coefficients, bool packed)
{
    Matrix dm;
    xt::xtensor<double, 4> dm2;
    make_rdm12(ci, active, dm, dm2);
    Matrix roots = xt::reshape_view(ci.c, {std::size_t{1}, ci.c.size()});
    return nevpt2_matrix(h0, first, ci, core, active, nuclear, coefficients, packed, dm, roots, {&ci.energy, 1})(0, 0);
}

Matrix nevpt2_matrix(const Matrix& h0, std::span<const double> first, const CiSolution& ci, int core, int active,
                     double nuclear, const Matrix& coefficients, bool packed, const Matrix& dm, const Matrix& roots,
                     std::span<const double> energies)
{
    const int n = static_cast<int>(h0.shape(0));
    const int virt = core + active;
    const auto states = energies.size();
    Matrix correction = xt::zeros<double>({states, states});
    if (!core && virt == n)
        return correction;
    if (n > 64)
        throw std::invalid_argument("NEVPT2: determinant strings support at most 64 spatial orbitals");

    PairMatrices pairs(first, virt, static_cast<int>(coefficients.shape(0)), packed);
    const Matrix fock = h0 + mo_hcore(mean_field_potential(pairs, coefficients, dm, core, virt), coefficients, n);
    std::vector<double> eps;
    const Matrix rotation = canonical_rotation(fock, coefficients, core, virt, eps);
    const auto h = mo_hcore(h0, rotation, n);
    const auto g = canonical_integrals(pairs, coefficients, rotation, virt);
    const double core_correction = sijrs_energy(g, eps, core, virt);
    for (std::size_t a = 0; a < states; ++a)
        correction(a, a) = core_correction;

    const Mask filled = (Mask{1} << core) - 1;
    const auto embed = [&](Mask string) { return filled | (string << core); };
    const auto embedded_strings = [&](int electrons) {
        auto strings = enumerate_strings(active, electrons);
        for (auto& x : strings)
            x = embed(x);
        return strings;
    };
    const int occupied = std::popcount(ci.alphas.front());
    std::vector<Ket> reference;
    reference.reserve(ci.c.size());
    for (std::size_t j = 0; j < ci.c.size(); ++j)
        reference.push_back({embed(ci.alphas[j / ci.betas.size()]), embed(ci.betas[j % ci.betas.size()])});
    // Each pair of hole and particle counts selects one of the seven
    // remaining classes. Enumerate spatial multisets once, then sum over
    // their distinct external spin occupations BEFORE taking the quotient.
    for (int holes = 0; holes <= 2; ++holes)
    {
        for (int particles = 0; particles <= 2; ++particles)
        {
            const int count = holes + particles;
            if (count == 0 || count == 4)
                continue;
            auto patterns = enumerate_patterns(eps, core, virt, holes, particles);
            if (patterns.empty())
                continue;
            SpinSums sums{xt::zeros<double>({patterns.size(), states, states}),
                          xt::zeros<double>({patterns.size(), states})};
            for (int alpha_change = -particles; alpha_change <= holes; ++alpha_change)
            {
                const int na = occupied + alpha_change;
                const int nb = occupied + holes - particles - alpha_change;
                if (na < 0 || nb < 0 || na > active || nb > active)
                    continue;
                // Sijr and Srsi create or remove just one active electron.
                if (count == 3 && alpha_change != 0 && alpha_change != holes - particles)
                    continue;
                ci_dimension(active, na, nb);
                Sector sector{embedded_strings(na), embedded_strings(nb), {}, {}};
                // With every core orbital filled, Slater-Condon includes the
                // frozen-core potential and constant in H_act - E_CAS.
                sector.dyall = ci_matrix(sector.alphas, sector.betas, h, g, nuclear - energies.front());
                connect(sector, reference, particles);
                if (count == 3)
                {
                    add_one_active(patterns, sums, roots, sector, reference, g, core, active, holes, alpha_change);
                }
                else
                {
                    add_external_spins(patterns, sums, roots, sector, reference, h, g, holes, count, alpha_change);
                }
            }
            for (std::size_t t = 0; t < patterns.size(); ++t)
            {
                add_dyall_pattern(correction, energies, patterns[t].shift,
                                  {sums.gram.data() + t * states * states, states * states},
                                  {sums.moments.data() + t * states, states});
            }
        }
    }
    if (!std::all_of(correction.begin(), correction.end(), [](double x) { return std::isfinite(x); }))
        throw std::runtime_error("NEVPT2: singular Dyall denominator");
    return correction;
}
} // namespace ATV::cpu::scf::internal
