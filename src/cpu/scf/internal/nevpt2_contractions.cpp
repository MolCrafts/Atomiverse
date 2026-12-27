/// Strong contraction in determinant space. See regressions/scf/multireference
/// for the relation to PySCF mrpt.nevpt2.NEVPT.kernel and _norm_to_energy.
#include "atomiverse/cpu/scf/internal/nevpt2_contractions.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_cycle.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/misc/xsort.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf::internal {
namespace {
using Mask = std::uint64_t;
using Matrix = xt::xtensor<double, 2>;

struct Pattern {
    std::array<int, 3> orbitals;
    double shift;
    double norm = 0, moment = 0;
};
} // namespace

double nevpt2_correction(const Matrix& h0, std::span<const double> first,
                         const CiSolution& ci, int core, int active,
                         double nuclear, const Matrix& coefficients,
                         bool packed) {
    const int n = static_cast<int>(h0.shape(0)), virt = core + active;
    if (!core && virt == n)
        return 0;
    if (n > 64)
        throw std::invalid_argument(
            "NEVPT2: determinant strings support at most 64 spatial orbitals");

    // Canonicalize only inactive and virtual blocks. The active CI and
    // integrals remain in the same basis, including at natural degeneracies.
    Matrix dm;
    xt::xtensor<double, 4> dm2;
    make_rdm12(ci, active, dm, dm2);
    // Contract the remaining density index directly against (i b|c d).
    // J accumulates in (c,d), K in (b,d), with the same spin-summed density.
    const int ao = static_cast<int>(coefficients.shape(0));
    const auto width = packed ? ao * (ao + 1) / 2 : ao * ao;
    if (first.size() < static_cast<std::size_t>(virt) * ao * width)
        throw std::invalid_argument("NEVPT2: incomplete CASSCF integral block");
    // Each pass consumes one (i b|c d) matrix at a time. Keep the
    // expanded pair in cache instead of writing the full quarter transform.
    std::vector<double> scratch(packed ? ao * ao : 0);
    const auto pair_block = [&](int i, int b) -> const double* {
        const auto* source = first.data() + (i * ao + b) * width;
        if (!packed)
            return source;
        CasscfCycle::unpack_pairs(source, scratch.data(), 1, ao);
        return scratch.data();
    };
    Matrix potential = xt::zeros<double>({ao, ao});
    std::vector<double> weight(ao);
    for (int i = 0; i < virt; ++i) {
        for (int b = 0; b < ao; ++b) {
            weight[b] = i < core ? 2 * coefficients(b, i) : 0;
            if (i >= core)
                for (int j = core; j < virt; ++j)
                    weight[b] += coefficients(b, j) * dm(i - core, j - core);
        }
        for (int b = 0; b < ao; ++b) {
            const auto* matrix = pair_block(i, b);
            for (int c = 0; c < ao; ++c) {
                const double* row = matrix + c * ao;
                for (int d = 0; d < ao; ++d) {
                    potential(c, d) += weight[b] * row[d];
                    potential(b, d) -= 0.5 * weight[c] * row[d];
                }
            }
        }
    }
    const Matrix fock = h0 + mo_hcore(potential, coefficients, n);
    Matrix rotation = xt::eye<double>(n);
    std::vector<double> eps(n);
    for (auto [start, end] : {std::pair{0, core}, std::pair{virt, n}}) {
        if (start == end)
            continue;
        const auto size = static_cast<std::size_t>(end - start);
        Matrix f = Matrix::from_shape({size, size});
        for (int p = start; p < end; ++p)
            for (int q = start; q < end; ++q)
                f(p - start, q - start) = fock(p, q);
        auto [values, vectors] = xt::linalg::eigh(f);
        // Strong contraction takes a quotient per spatial pattern, so an
        // arbitrary rotation of degenerate eigenvectors can change the sum.
        // Orient each remaining subspace along a well-resolved AO projection.
        for (int first = 0; first < end - start;) {
            int last = first + 1;
            while (last < end - start && values(last) - values(first) <= 1e-10)
                ++last;
            for (int k = first; k + 1 < last; ++k) {
                Matrix block = xt::view(vectors, xt::all(), xt::range(k, last));
                const Matrix projected =
                    xt::linalg::dot(Matrix(xt::view(coefficients, xt::all(),
                                                    xt::range(start, end))),
                                    block);
                const auto norms =
                    xt::eval(xt::sum(xt::square(projected), {1}));
                const auto pivot =
                    xt::argmax(norms >= 0.25 * xt::amax(norms)())();
                // Householder reflection maps the pivot row to +/- e_1.
                xt::xtensor<double, 1> v =
                    xt::view(projected, pivot, xt::all());
                v(0) += std::copysign(std::sqrt(norms(pivot)), v(0));
                v /= xt::linalg::norm(v);
                block -= 2.0 * xt::linalg::outer(xt::linalg::dot(block, v), v);
                xt::view(vectors, xt::all(), xt::range(k, last)) = block;
            }
            first = last;
        }
        for (int p = start; p < end; ++p) {
            eps[p] = values(p - start);
            for (int q = start; q < end; ++q)
                rotation(q, p) = vectors(q - start, p - start);
        }
    }
    const auto h = mo_hcore(h0, rotation, n);
    // In every <bra|H|CAS> the ket supplies both annihilation indices.
    // Keep only (p i|q j), i,j < virt, in the order ci_element reads.
    // The first index of the CASCI intermediate still needs the core rotation.
    using linalg::internal::gemm;
    const Matrix canonical = xt::linalg::dot(coefficients, rotation);
    auto g = xt::xtensor<double, 4>::from_shape({n, virt, n, virt});
    std::vector<double> half(ao * virt), block(ao * n * virt), work(g.size());
    for (int i = 0; i < virt; ++i) {
        for (int b = 0; b < ao; ++b) {
            // (i b|c d) -> (i b|j d) -> (i b|q j)
            gemm('N', 'T', ao, virt, ao, 1, pair_block(i, b), ao,
                 canonical.data(), n, 0, half.data(), ao);
            gemm('T', 'T', virt, n, ao, 1, half.data(), ao, canonical.data(), n,
                 0, block.data() + b * n * virt, virt);
        }
        gemm('N', 'T', n * virt, n, ao, 1, block.data(), n * virt,
             canonical.data(), n, 0, work.data() + i * n * n * virt, n * virt);
    }
    for (int p = 0; p < n; ++p)
        gemm('N', 'T', n * virt, virt, virt, 1, work.data() + p * n * virt,
             n * n * virt, rotation.data(), n, 0,
             g.data() + p * virt * n * virt, n * virt);
    double energy = 0;
    // Sijrs leaves the active wavefunction unchanged. Sum ordered pairs
    // analytically, including the exchange interference for equal spins.
    for (int i = 0; i < core; ++i)
        for (int j = 0; j < core; ++j)
            for (int r = virt; r < n; ++r)
                for (int s = virt; s < n; ++s) {
                    const double direct = g(r, i, s, j),
                                 exchange = g(s, i, r, j);
                    const double norm = direct * (2 * direct - exchange);
                    if (norm != 0)
                        energy -= norm / (eps[r] + eps[s] - eps[i] - eps[j]);
                }

    const Mask filled = (Mask{1} << core) - 1;
    const auto embed = [&](Mask string) { return filled | (string << core); };
    const int occupied = std::popcount(ci.alphas.front());
    struct Ket {
        Mask alpha, beta;
        double coefficient;
    };
    std::vector<Ket> reference;
    reference.reserve(ci.c.size());
    for (std::size_t j = 0; j < ci.c.size(); ++j)
        reference.push_back({embed(ci.alphas[j / ci.betas.size()]),
                             embed(ci.betas[j % ci.betas.size()]), ci.c(j)});
    // Each pair of hole and particle counts selects one of the seven
    // remaining classes. Enumerate spatial multisets once, then sum over
    // their distinct external spin occupations BEFORE taking the quotient.
    for (int holes = 0; holes <= 2; ++holes)
        for (int particles = 0; particles <= 2; ++particles) {
            const int count = holes + particles;
            if (count == 0 || count == 4)
                continue;
            std::vector<Pattern> patterns;
            auto enumerate = [&](auto&& self, int k, Pattern pattern) -> void {
                if (k == count) {
                    patterns.push_back(pattern);
                    return;
                }
                const bool hole = k < holes;
                const int first = (k == 0 || k == holes)
                                      ? (hole ? 0 : virt)
                                      : pattern.orbitals[k - 1];
                for (int p = first; p < (hole ? core : n); ++p) {
                    auto next = pattern;
                    next.orbitals[k] = p;
                    next.shift += hole ? -eps[p] : eps[p];
                    self(self, k + 1, next);
                }
            };
            enumerate(enumerate, 0, {});
            if (patterns.empty())
                continue;
            for (int alpha_change = -particles; alpha_change <= holes;
                 ++alpha_change) {
                const int na = occupied + alpha_change,
                          nb = occupied + holes - particles - alpha_change;
                if (na < 0 || nb < 0 || na > active || nb > active)
                    continue;
                // Sijr and Srsi create or remove just one active electron.
                if (count == 3 && alpha_change != 0
                    && alpha_change != holes - particles)
                    continue;
                ci_dimension(active, na, nb);
                auto a = enumerate_strings(active, na),
                     b = enumerate_strings(active, nb);
                for (auto& x : a)
                    x = embed(x);
                for (auto& x : b)
                    x = embed(x);
                // With every core orbital filled, Slater-Condon includes the
                // frozen-core potential and constant in H_act - E_CAS.
                const auto dyall = ci_matrix(a, b, h, g, nuclear - ci.energy);
                const auto dim = a.size() * b.size();
                // Excitation rank counts occupied bra bits absent in the ket.
                // Core holes remove only shared bits. Each external particle
                // adds one, independent of its spin or spatial index.
                std::vector<std::vector<std::size_t>> connected(dim);
                for (std::size_t d = 0; d < dim; ++d) {
                    const Mask alpha = a[d / b.size()], beta = b[d % b.size()];
                    for (std::size_t j = 0; j < reference.size(); ++j) {
                        const int rank =
                            particles
                            + std::popcount(alpha & ~reference[j].alpha)
                            + std::popcount(beta & ~reference[j].beta);
                        if (rank <= 2)
                            connected[d].push_back(j);
                    }
                }
                constexpr std::size_t batch = 32;
                if (count == 3) {
                    // Columns are a_u (Srsi) or a†_u (Sijr) acting on the CAS.
                    // The external string contributes only a common phase.
                    Matrix links = xt::zeros<double>(
                        {dim, static_cast<std::size_t>(active)});
                    for (std::size_t d = 0; d < dim; ++d) {
                        for (const auto j : connected[d]) {
                            const auto& ket = reference[j];
                            const Mask string =
                                alpha_change ? ket.alpha : ket.beta;
                            const Mask bra = alpha_change ? a[d / b.size()]
                                                          : b[d % b.size()];
                            const Mask bit = bra ^ string;
                            links(d, std::countr_zero(bit) - core) =
                                std::popcount(string & (bit - 1)) % 2
                                    ? -ket.coefficient
                                    : ket.coefficient;
                        }
                    }
                    const auto overlap =
                        xt::linalg::dot(xt::transpose(links), links);
                    const auto moment = xt::linalg::dot(
                        xt::transpose(links), xt::linalg::dot(dyall, links));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (patterns.size() > batch)
#endif
                    for (auto& pattern : patterns) {
                        const auto [i, j, r] = pattern.orbitals;
                        std::array<double, 64> direct, exchange;
                        for (int u = 0; u < active; ++u) {
                            direct[u] = holes == 2 ? g(r, i, core + u, j)
                                                   : g(j, i, r, core + u);
                            exchange[u] = holes == 2 ? g(r, j, core + u, i)
                                                     : g(r, i, j, core + u);
                        }
                        // Opposite spins give D and X separately. Equal spins
                        // give D-X. A repeated pair admits only one assignment.
                        const bool repeated = holes == 2 ? i == j : j == r;
                        for (int u = 0; u < active; ++u)
                            for (int v = 0; v < active; ++v) {
                                double weight = direct[u] * direct[v];
                                if (!repeated)
                                    weight += exchange[u] * exchange[v]
                                              + (direct[u] - exchange[u])
                                                    * (direct[v] - exchange[v]);
                                pattern.norm += weight * overlap(u, v);
                                pattern.moment += weight * moment(u, v);
                            }
                    }
                    continue;
                }
                for (unsigned spins = 0; spins < (1u << count); ++spins) {
                    if (std::popcount(spins & ((1u << holes) - 1))
                            - std::popcount(spins >> holes)
                        != alpha_change)
                        continue;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (patterns.size() > batch)
#endif
                    for (std::size_t offset = 0; offset < patterns.size();
                         offset += batch) {
                        const auto rows =
                            std::min(batch, patterns.size() - offset);
                        Matrix vectors = xt::zeros<double>({rows, dim});
                        for (std::size_t t = 0; t < rows; ++t) {
                            const auto& indices = patterns[offset + t].orbitals;
                            Mask flip[2] = {};
                            bool duplicate = false;
                            for (int k = 0; k < count; ++k) {
                                const unsigned spin = (spins >> k) & 1u;
                                // A repeated spatial index admits only the
                                // alpha/beta pair, counted in one order.
                                if (k && k != holes
                                    && indices[k] == indices[k - 1]
                                    && (spin || !((spins >> (k - 1)) & 1u)))
                                    duplicate = true;
                                flip[spin] |= Mask{1} << indices[k];
                            }
                            if (duplicate)
                                continue;
                            for (std::size_t d = 0; d < dim; ++d) {
                                const Mask bra_a = a[d / b.size()] ^ flip[1],
                                           bra_b = b[d % b.size()] ^ flip[0];
                                double value = 0;
                                for (const auto j : connected[d]) {
                                    const auto& ket = reference[j];
                                    value +=
                                        ket.coefficient
                                        * ci_element(bra_a, bra_b, ket.alpha,
                                                     ket.beta, h, g, 0);
                                }
                                vectors(t, d) = value;
                            }
                        }
                        const auto acted = xt::linalg::dot(vectors, dyall);
                        for (std::size_t t = 0; t < rows; ++t)
                            for (std::size_t d = 0; d < dim; ++d) {
                                patterns[offset + t].norm +=
                                    vectors(t, d) * vectors(t, d);
                                patterns[offset + t].moment +=
                                    vectors(t, d) * acted(t, d);
                            }
                    }
                }
            }
            for (const auto& p : patterns)
                if (p.norm > 1e-14)
                    energy -= p.norm / (p.shift + p.moment / p.norm);
        }
    if (!std::isfinite(energy))
        throw std::runtime_error("NEVPT2: singular Dyall denominator");
    return energy;
}
} // namespace ATV::cpu::scf::internal
