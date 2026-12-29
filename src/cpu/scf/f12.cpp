#include "atomiverse/cpu/scf/f12.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/f12_integrals.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "internal/exact_jk_contraction.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf
{
namespace
{
RealMatrix occupied_cartesian(const MeanFieldOutputs& state)
{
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
    internal::F12Pair expansion;
    std::vector<std::size_t> indices;

    ShellProducts(const native::ShellBlock& a, const native::ShellBlock& b) : expansion(a, b)
    {
        indices.reserve(static_cast<std::size_t>(a.n_cart) * b.n_cart);
        for (int i = 0; i < a.n_cart; ++i)
        {
            for (int j = 0; j < b.n_cart; ++j)
                indices.push_back(internal::exact_jk_detail::pair_index(a.ao_start + i, b.ao_start + j));
        }
    }
};
} // namespace

F12Pairs::F12Pairs(const RHF& rhf, double zeta) : rhf_(rhf), zeta_(zeta)
{
    if (!(zeta > 0.) || !std::isfinite(zeta))
        throw std::invalid_argument("F12Pairs: zeta must be finite and positive in inverse Bohr");
}

F12PairResult F12Pairs::run() const
{
    if (!rhf_.has_result() || !rhf_.converged() || rhf_.periodic())
        throw std::runtime_error("F12Pairs requires a converged molecular RHF calc_energy(frame)");
    const auto state = rhf_.result_handle();
    const auto n = state.shells->size();
    // Every allocation is bounded by n^4 doubles, including the MO result.
    if (n == 0 || n > std::numeric_limits<int>::max() || n > std::vector<double>().max_size() / n / n / n)
        throw std::overflow_error("F12Pairs: Cartesian tensor exceeds the addressable range");
    const auto c = occupied_cartesian(state);
    const auto blocks = blocks_from_shells(*state.shells);
    std::vector<ShellProducts> pairs;
    for (const auto& a : blocks)
    {
        for (const auto& b : blocks)
        {
            if (b.ao_start <= a.ao_start)
                pairs.emplace_back(a, b);
        }
    }
    std::ranges::sort(pairs, {}, [](const auto& pair) { return pair.indices.size(); });
    const double threshold = screening_threshold(c, zeta_);
    const auto np = n * (n + 1) / 2;
    RealMatrix slater = xt::zeros<double>({np, np});
    RealMatrix yukawa = xt::zeros<double>({np, np});
#pragma omp parallel
    // NOLINTNEXTLINE(openmp-exception-escape): only the per-thread quartet buffer allocates
    {
        std::vector<internal::F12Value> buffer;
#pragma omp for schedule(dynamic)
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto& bra = pairs[i];
            for (std::size_t j = 0; j <= i; ++j)
            {
                const auto& ket = pairs[j];
                if (bra.expansion.schwarz() * ket.expansion.schwarz() < threshold)
                    continue;
                bra.expansion.block(ket.expansion, zeta_, buffer);
                std::size_t k = 0;
                for (auto ab : bra.indices)
                {
                    for (auto cd : ket.indices)
                    {
                        const auto value = buffer[k++];
                        slater(ab, cd) = slater(cd, ab) = value.slater;
                        yukawa(ab, cd) = yukawa(cd, ab) = value.yukawa;
                    }
                }
            }
        }
    }
    return {internal::ao2mo_packed(slater, c), internal::ao2mo_packed(yukawa, c)};
}
} // namespace ATV::cpu::scf
