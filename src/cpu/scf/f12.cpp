#include "atomiverse/cpu/scf/f12.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/f12_integrals.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "internal/exact_jk_contraction.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf
{
namespace
{
RealMatrix occupied_cartesian(const RHF& rhf)
{
    if (!rhf.has_result() || !rhf.converged() || rhf.periodic())
        throw std::runtime_error("F12Pairs requires a converged molecular RHF calc_energy(frame)");
    const auto state = rhf.result_handle();
    const auto& det = *state.result;
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& f = det.occupations(spin);
    const auto& c = det.coefficients(spin);
    const auto& transform = *state.c2s;
    const auto n = state.shells->size();
    if (!det.restricted() || det.generalized() || std::ranges::none_of(f, [](double x) { return x == 1.; }) ||
        std::ranges::any_of(f, [](double x) { return x != 0. && x != 1.; }))
        throw std::invalid_argument("F12Pairs requires occupied orbitals with integer RHF occupations");
    if (n == 0 || c.shape(1) != f.size() || c.shape(1) > c.shape(0) ||
        (transform.size() ? transform.shape(0) != n || transform.shape(1) != c.shape(0) : c.shape(0) != n))
        throw std::invalid_argument("F12Pairs: inconsistent AO dimensions");
    auto occupied = internal::gather_occupied_columns(det, spin);
    if (transform.size())
        occupied = xt::linalg::dot(transform, occupied);
    return occupied;
}

// In Fourier space the ratios to Coulomb are k²/(k²+ζ²) <= 1 and
// 2ζk²/(k²+ζ²)² <= 1/(2ζ). Thus the Coulomb Schwarz bound covers both
// after scaling. The four coefficient column 1-norms bound the complete
// accumulated error on each transformed element, including permutations.
double screening_threshold(const RealMatrix& c, double zeta)
{
    double norm = 0.;
    for (std::size_t j = 0; j < c.shape(1); ++j)
    {
        double column = 0.;
        for (std::size_t i = 0; i < c.shape(0); ++i)
            column += std::abs(c(i, j));
        norm = std::max(norm, column);
    }
    return 1e-14 * std::min(1., 2. * zeta) / std::pow(norm, 4);
}

struct ShellProducts
{
    native::ShellBlock a, b;
    internal::F12Pair expansion;
    std::vector<std::size_t> indices;

    ShellProducts(const native::ShellBlock& left, const native::ShellBlock& right) : a(left), b(right), expansion(a, b)
    {
        indices.reserve(static_cast<std::size_t>(a.n_cart) * b.n_cart);
        for (int i = 0; i < a.n_cart; ++i)
        {
            for (int j = 0; j < b.n_cart; ++j)
                indices.push_back(internal::exact_jk_detail::pair_index(a.ao_start + i, b.ao_start + j));
        }
    }
};

std::size_t packed_size(std::size_t n)
{
    if (n == 0 || n > std::numeric_limits<int>::max() || n > std::vector<double>().max_size() / n / n / n)
        throw std::overflow_error("F12Pairs: Cartesian tensor exceeds the addressable range");
    return n * (n + 1) / 2;
}

// Only one leg can be auxiliary in the linear projector. Order those
// products last so the ket always belongs to the orbital basis.
struct Operators
{
    xt::xtensor<double, 2> slater, yukawa, coulomb, twice;

    Operators(const std::vector<native::Shell>& shells, std::size_t n, double zeta, double threshold)
    {
        const auto mp = packed_size(shells.size());
        const auto np = packed_size(n);
        slater = xt::zeros<double>({mp, np});
        yukawa = xt::zeros<double>({np, np});
        if (mp != np)
        {
            coulomb = xt::zeros<double>({mp, np});
            twice = xt::zeros<double>({np, np});
        }
        const auto blocks = blocks_from_shells(shells);
        std::vector<ShellProducts> pairs;
        for (const auto& a : blocks)
        {
            for (const auto& b : blocks)
            {
                if (b.ao_start <= a.ao_start && static_cast<std::size_t>(b.ao_start) < n)
                    pairs.emplace_back(a, b);
            }
        }
        const auto split =
            std::ranges::find_if(pairs, [n](const auto& p) { return static_cast<std::size_t>(p.a.ao_start) >= n; });
        const auto count = static_cast<std::size_t>(split - pairs.begin());
        std::sort(pairs.begin(), split,
                  [](const auto& a, const auto& b) { return a.indices.size() < b.indices.size(); });
#pragma omp parallel
        // NOLINTNEXTLINE(openmp-exception-escape): only per-thread quartet scratch allocates
        {
            internal::F12SeedCache cache;
            std::vector<internal::F12Value> buffer;
            std::vector<internal::F12Value> kinetic;
            std::vector<double> eri;
#pragma omp for schedule(dynamic)
            for (std::size_t i = 0; i < pairs.size(); ++i)
            {
                for (std::size_t j = 0; j < std::min(i + 1, count); ++j)
                {
                    const auto& bra = pairs[i];
                    const auto& ket = pairs[j];
                    if (bra.expansion.schwarz() * ket.expansion.schwarz() < threshold)
                        continue;
                    bra.expansion.block(ket.expansion, zeta, cache, buffer);
                    if (mp != np)
                    {
                        eri.assign(buffer.size(), 0.);
                        native::eri_block(bra.a, bra.b, ket.a, ket.b, eri.data());
                        if (i < count)
                            bra.expansion.block(ket.expansion, 2. * zeta, cache, kinetic);
                    }
                    store(bra, ket, buffer, eri, kinetic);
                }
            }
        }
    }

    void store(const ShellProducts& bra, const ShellProducts& ket, const std::vector<internal::F12Value>& buffer,
               const std::vector<double>& eri, const std::vector<internal::F12Value>& kinetic)
    {
        std::size_t k = 0;
        for (auto ab : bra.indices)
        {
            for (auto cd : ket.indices)
            {
                slater(ab, cd) = buffer[k].slater;
                if (!eri.empty())
                    coulomb(ab, cd) = eri[k];
                if (ab < yukawa.shape(0))
                {
                    slater(cd, ab) = buffer[k].slater;
                    yukawa(ab, cd) = yukawa(cd, ab) = buffer[k].yukawa;
                    if (!eri.empty())
                    {
                        coulomb(cd, ab) = eri[k];
                        twice(ab, cd) = twice(cd, ab) = kinetic[k].slater;
                    }
                }
                ++k;
            }
        }
    }
};

// Remove the entire orbital space from the auxiliary functions, then
// canonically orthogonalize the Schur complement of the orbital overlap.
RealMatrix extended_orbitals(const ShellList& combined, const RealMatrix& mo)
{
    using xt::view, xt::range, xt::all, xt::linalg::dot;
    const auto n = mo.shape(0);
    const auto m = combined.shells.size();
    const auto overlap = internal::IntegralWorkspace::overlap(combined);
    const RealMatrix cross = view(overlap, range(0, n), range(n, m));
    const RealMatrix projection = dot(mo, dot(xt::transpose(mo), cross));
    const RealMatrix gram = view(overlap, range(n, m), range(n, m)) - dot(xt::transpose(cross), projection);
    auto [w, u] = xt::linalg::eigh(gram);
    const auto drop = std::ranges::upper_bound(w, 1e-8) - w.begin();
    if (drop == static_cast<std::ptrdiff_t>(w.size()))
        throw std::invalid_argument("F12Pairs: auxiliary basis has no independent complement");
    const auto cols = m - drop;
    RealMatrix full = xt::zeros<double>({m, cols});
    view(full, range(0, n), range(0, n)) = mo;
    RealMatrix c = view(u, all(), range(drop, w.size()));
    for (std::size_t j = 0; j < c.shape(1); ++j)
        view(c, all(), j) /= std::sqrt(w(j + drop));
    view(full, range(n, m), range(n, cols)) = c;
    view(full, range(0, n), range(n, cols)) = -dot(projection, c);
    return full;
}
} // namespace

F12Pairs::F12Pairs(const RHF& rhf, double zeta) : rhf_(rhf), zeta_(zeta)
{
    if (!(zeta > 0.) || !std::isfinite(zeta))
        throw std::invalid_argument("F12Pairs: zeta must be finite and positive in inverse Bohr");
}

F12PairResult F12Pairs::run() const
{
    const auto c = occupied_cartesian(rhf_);
    const Operators op(*rhf_.result_handle().shells, c.shape(0), zeta_, screening_threshold(c, zeta_));
    return {internal::ao2mo_packed(op.slater, c, c, c, c), internal::ao2mo_packed(op.yukawa, c, c, c, c)};
}

F12PairTerms F12Pairs::pair_terms(BasisSet auxiliary) const
{
    const auto c = occupied_cartesian(rhf_);
    const auto state = rhf_.result_handle();
    constexpr auto spin = SlaterDeterminant::Spin::alpha;
    const auto& mo = state.result->coefficients(spin);
    const auto& occupations = state.result->occupations(spin);
    const auto n = c.shape(0);
    if (state.c2s->size() || mo.shape(1) != n || !rhf_.ghost_atoms().empty() ||
        angular_convention(auxiliary) != basis_data::AngularConvention::Cartesian)
        throw std::invalid_argument("F12Pairs: pair terms require full-rank Cartesian bases without ghosts");
    AtomList atoms;
    atoms.atoms = rhf_.integral_view_().elemental_atoms();
    ShellList combined(atoms, auxiliary, true);
    combined.shells.insert(combined.shells.begin(), state.shells->begin(), state.shells->end());
    const auto m = combined.shells.size();
    packed_size(m);
    combined.n_basis = static_cast<int>(m);
    const auto full = extended_orbitals(combined, mo);
    const auto o = c.shape(1);
    RealMatrix padded = xt::zeros<double>({m, o});
    xt::view(padded, xt::range(0, n), xt::all()) = c;

    const Operators op(combined.shells, n, zeta_, screening_threshold(full, zeta_));
    const auto y = internal::ao2mo_packed(op.yukawa, c, c, c, c);
    const auto t = internal::ao2mo_packed(op.twice, c, c, c, c);
    const auto r = internal::ao2mo_packed(op.slater, padded, full, c, mo);
    const auto v = internal::ao2mo_packed(op.coulomb, padded, full, c, mo);
    F12PairTerms terms{};
    for (std::size_t i = 0; i < o; ++i)
    {
        for (std::size_t j = 0; j < o; ++j)
        {
            terms.yukawa -= (5. * y(i, i, j, j) - y(i, j, j, i)) / (4. * zeta_);
            terms.kinetic += (7. * t(i, i, j, j) + t(i, j, j, i)) / 32.;
            // After summing ordered pairs, interchanging electrons gives
            // the same mixed-space trace. Count that projector twice.
            for (std::size_t p = 0; p < n; ++p)
            {
                const auto end = occupations(p) == 1. ? full.shape(1) : n;
                for (std::size_t q = 0; q < end; ++q)
                {
                    const double x = r(i, p, j, q) * (5. * v(i, p, j, q) - v(j, p, i, q)) / (4. * zeta_);
                    if (q < n)
                    {
                        terms.orbital += x;
                    }
                    else
                    {
                        terms.complement += 2. * x;
                    }
                }
            }
        }
    }
    return terms;
}
} // namespace ATV::cpu::scf
