/// @file cpu/scf/internal/two_electron_fock_derivative.cpp
/// @brief Fixed-density nuclear derivatives of the Coulomb and exchange matrices.

#include "atomiverse/core/log.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "derivative_basis.h"
#include "exact_jk_contraction.h"

#include <algorithm>
#include <array>
#include <exception>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace ATV::cpu::scf
{
namespace
{
using Density = xt::xtensor<double, 2>;
using Derivative = xt::xtensor<double, 4>;

// A canonical shell quartet covers each AO orbit once after removing
// within-block ties. Accumulate all distinct permutations with the same
// J/K contractions as the energy. Both densities and outputs are symmetric.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): shell and AO pair triangles
void contract(const internal::IntegralView& pack, const Density& pa, const Density* pb, double exchange, Derivative& fa,
              Derivative* fb)
{
    using namespace internal::exact_jk_detail;
    const auto start = LogClock::now();
    const int n = pack.n_ao_cart();
    const int natm = static_cast<int>(pack.atoms.size());
    const ShellBlockPairList list{pack, exchange == 0. ? 1e-15 : 0.};
    const native::internal::RysDerivativePairs derivatives{list};
    const int pairs = static_cast<int>(list.pairs.size());
    Density total;
    if (pb)
        total = pa + *pb;
    const double* p = pb ? total.data() : pa.data();
    const int threads = omp_get_max_threads();
    std::vector<std::exception_ptr> failures(threads);
    std::vector<Derivative> alpha(threads, xt::zeros<double>({natm, 3, n, n}));
    std::vector<Derivative> beta;
    if (pb)
        beta = alpha;
#pragma omp parallel
    {
        const int thread = omp_get_thread_num();
        std::vector<double> tile;
#pragma omp for schedule(dynamic)
        for (int left = 0; left < pairs; ++left)
        {
            try
            {
                const auto& bra = list.pairs[left];
                const auto& a = list.blocks[bra.si];
                const auto& b = list.blocks[bra.sj];
                for (int right = 0; right <= left; ++right)
                {
                    const auto& ket = list.pairs[right];
                    const auto& c = list.blocks[ket.si];
                    const auto& d = list.blocks[ket.sj];
                    const std::array atoms{pack.shell_atom[a.ao_start], pack.shell_atom[b.ao_start],
                                           pack.shell_atom[c.ao_start], pack.shell_atom[d.ao_start]};
                    if (atoms[0] == atoms[1] && atoms[0] == atoms[2] && atoms[0] == atoms[3])
                        continue;
                    const auto size = static_cast<std::size_t>(a.n_cart) * b.n_cart * c.n_cart * d.n_cart;
                    tile.assign(9 * size, 0.);
                    derivatives.accumulate_abc(left, right, tile.data(), tile.data() + 3 * size,
                                               tile.data() + 6 * size);
                    // Translation gives dD = -dA-dB-dC. Sum coincident centers
                    // before scattering so the cancellation is local to the tile.
                    for (int center = 0; center < 4; ++center)
                    {
                        const int atom = atoms[center];
                        if (std::find(atoms.begin(), atoms.begin() + center, atom) != atoms.begin() + center)
                            continue;
                        const int wa = static_cast<int>(atoms[0] == atom) - static_cast<int>(atoms[3] == atom);
                        const int wb = static_cast<int>(atoms[1] == atom) - static_cast<int>(atoms[3] == atom);
                        const int wc = static_cast<int>(atoms[2] == atom) - static_cast<int>(atoms[3] == atom);
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            auto* out = alpha[thread].data() + static_cast<std::size_t>(3 * atom + axis) * n * n;
                            auto* spin =
                                pb ? beta[thread].data() + static_cast<std::size_t>(3 * atom + axis) * n * n : nullptr;
                            auto index = axis * size;
                            for (int i = a.ao_start; i < a.ao_start + a.n_cart; ++i)
                            {
                                for (int j = b.ao_start; j < b.ao_start + b.n_cart; ++j)
                                {
                                    for (int k = c.ao_start; k < c.ao_start + c.n_cart; ++k)
                                    {
                                        for (int l = d.ao_start; l < d.ao_start + d.n_cart; ++l, ++index)
                                        {
                                            if (j > i || l > k || (left == right && (k > i || (k == i && l > j))))
                                                continue;
                                            const double v = wa * tile[index] + wb * tile[index + 3 * size] +
                                                             wc * tile[index + 6 * size];
                                            contract_j_n<1>(n, 1, p, out, i, j, k, l, v);
                                            if (exchange == 0.)
                                                continue;
                                            contract_k_n<1>(n, 1, pa.data(), out, &exchange, i, j, k, l, v);
                                            if (pb)
                                            {
                                                contract_j_n<1>(n, 1, p, spin, i, j, k, l, v);
                                                contract_k_n<1>(n, 1, pb->data(), spin, &exchange, i, j, k, l, v);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            catch (...)
            {
                failures[thread] = std::current_exception();
            }
        }
    }
    for (const auto& failure : failures)
    {
        if (failure)
            std::rethrow_exception(failure);
    }
    const auto add = [&](Derivative& target, std::vector<Derivative>& increments) {
        for (int t = 1; t < threads; ++t)
            increments.front() += increments[t];
        if (pack.spherical())
        {
            target += internal::deriv_to_spherical(increments.front(), pack.c2s);
        }
        else
        {
            target += increments.front();
        }
    };
    add(fa, alpha);
    if (fb)
        add(*fb, beta);
    ATV_DEBUG("[hessian] two_e fock-derivative done ms={:.1f}", elapsed_ms(start));
}
} // namespace

void accumulate_two_electron_fock_derivative(Derivative& dF, const internal::IntegralView& integrals,
                                             const Density& P_total, double alpha_hf)
{
    if (alpha_hf < 0.0 || alpha_hf > 1.0 + 1e-14)
        throw std::invalid_argument("accumulate_two_electron_fock_derivative: alpha_hf outside [0, 1]");
    Density storage;
    contract(integrals, internal::cartesian_density(integrals, P_total, storage), nullptr, -0.5 * alpha_hf, dF,
             nullptr);
}

void accumulate_two_electron_fock_derivative_uhf(Derivative& dFa, Derivative& dFb,
                                                 const internal::IntegralView& integrals, const Density& Pa,
                                                 const Density& Pb)
{
    Density ca;
    Density cb;
    const auto& pa = internal::cartesian_density(integrals, Pa, ca);
    const auto& pb = internal::cartesian_density(integrals, Pb, cb);
    contract(integrals, pa, &pb, -1., dFa, &dFb);
}
} // namespace ATV::cpu::scf
