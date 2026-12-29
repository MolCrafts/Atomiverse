/// @file cpu/scf/internal/fitted_gradient.cpp
/// @brief Stationary derivative of the Coulomb-metric J and K fit.
#include "atomiverse/cpu/scf/internal/density_fitting.h"

#include "dummy_s.h"

#include <omp.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/scf/internal/rys_eri_derivatives.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"

namespace ATV::cpu::scf::internal
{
namespace
{
using linalg::internal::gemm;

// For a unit-occupation channel, h_P = Cᵀ B_P C and X = Wᵀ h.
// Pack sqrt(2) times off-diagonal pairs so one SYRK counts both orders.
// Work O(m n² o + m² o²) for m auxiliaries, n AOs and o occupied MOs.
// Only the occupied pairs survive the panel loop, never an AO derivative tensor.
struct OccupiedPairs
{
    RealMatrix C;
    RealMatrix X;
};

OccupiedPairs transform_pairs(const IntegralView& ints, const RealMatrix& occupied, const RealMatrix& B,
                              const RealMatrix& W)
{
    const int n = ints.n_ao_cart();
    const int m = static_cast<int>(W.shape(0));
    const int o = static_cast<int>(occupied.shape(1));
    const int count = o * (o + 1) / 2;
    RealMatrix C = occupied;
    if (ints.spherical())
        C = xt::linalg::dot(ints.c2s, occupied);
    auto X = RealMatrix::from_shape({static_cast<std::size_t>(m), static_cast<std::size_t>(count)});
#pragma omp parallel
    {
        constexpr int panel = 32;
        std::vector<double> half(static_cast<std::size_t>(n) * o * panel);
        std::vector<double> h(static_cast<std::size_t>(o) * o * panel);
#pragma omp for schedule(static)
        for (int p = 0; p < m; p += panel)
        {
            const int k = std::min(panel, m - p);
            gemm('T', 'N', n * k, o, n, 1.0, B.data() + static_cast<std::size_t>(p) * n * n, n, C.data(), n, 0.0,
                 half.data(), n * k);
            gemm('T', 'N', o, k * o, n, 1.0, C.data(), n, half.data(), n, 0.0, h.data(), o);
            int pair = 0;
            for (int i = 0; i < o; ++i)
            {
                for (int j = 0; j <= i; ++j, ++pair)
                {
                    for (int u = 0; u < k; ++u)
                    {
                        X(p + u, pair) =
                            (i == j ? 1.0 : std::numbers::sqrt2) * h[(static_cast<std::size_t>(i) * k + u) * o + j];
                    }
                }
            }
        }
    }
    const double one = 1.0;
    dtrmm_("L", "L", "T", "N", &m, &count, &one, W.data(), &m, X.data(), &m);
    return {std::move(C), std::move(X)};
}
// One worker owns the transient weights and the Rys derivative buffers.
class ShellPanel
{
    std::vector<double> spherical;
    std::vector<double> weights;
    std::vector<double> block;
    std::vector<double> half;
    std::vector<double> deriv;

  public:
    void metric(std::size_t ip, const std::vector<native::ShellBlock>& aux, const std::vector<int>& atom_of,
                const std::vector<int>& offsets, const std::vector<RealMatrix>& transforms,
                const RealMatrix& metric_weight, xt::xtensor<double, 2>& grad)
    {
        const DummyS dummy;
        const auto& P = aux[ip];
        const auto unit = dummy.block(P.center);
        const int atom = atom_of[P.ao_start];
        const int p0 = offsets[ip];
        const int ns = 2 * P.l + 1;
        const int nc = P.n_cart;
        const auto& U = transforms[ip];
        const int m = static_cast<int>(metric_weight.shape(0));
        // Only off-atom blocks move. The reflected half cancels 1/2.
        for (std::size_t iq = 0; iq < ip; ++iq)
        {
            const auto& Q = aux[iq];
            const int other = atom_of[Q.ao_start];
            if (atom == other)
                continue;
            const int nq = 2 * Q.l + 1;
            const int size = nc * Q.n_cart;
            half.resize(static_cast<std::size_t>(nc) * nq);
            weights.resize(size);
            gemm('N', 'N', nc, nq, ns, 1.0, U.data(), nc, &metric_weight(p0, offsets[iq]), m, 0.0, half.data(), nc);
            gemm('N', 'T', Q.n_cart, nc, nq, 1.0, transforms[iq].data(), Q.n_cart, half.data(), nc, 0.0, weights.data(),
                 Q.n_cart);
            deriv.assign(static_cast<std::size_t>(3) * size, 0.0);
            native::rys_eri_block_deriv(P, unit, Q, dummy.block(Q.center), 0, deriv.data());
            for (int d = 0; d < 3; ++d)
            {
                double value = 0;
                for (int i = 0; i < size; ++i)
                    value += weights[i] * deriv[d * size + i];
                grad(atom, d) += value;
                grad(other, d) -= value;
            }
        }
    }

    void ao_weights(const std::vector<OccupiedPairs>& spins, const std::vector<double>& q, double multiplicity, int n,
                    int p0, const RealMatrix& U)
    {
        const int ns = static_cast<int>(U.shape(1));
        const int nc = static_cast<int>(U.shape(0));
        // dE₂/dT_P = Σσ Cσ (q_P I − Xσ,P) Cσᵀ. Transform one
        // auxiliary shell at a time to the Cartesian kernel order.
        const int nn = n * n;
        spherical.assign(static_cast<std::size_t>(nn) * ns, 0.0);
        for (const auto& [C, X] : spins)
        {
            const int o = static_cast<int>(C.shape(1));
            block.resize(static_cast<std::size_t>(o) * o);
            half.resize(static_cast<std::size_t>(n) * o);
            for (int u = 0; u < ns; ++u)
            {
                int pair = 0;
                for (int i = 0; i < o; ++i)
                {
                    for (int j = 0; j <= i; ++j, ++pair)
                    {
                        block[i * o + j] = block[j * o + i] =
                            i == j ? q[p0 + u] - X(p0 + u, pair) : -X(p0 + u, pair) / std::numbers::sqrt2;
                    }
                }
                gemm('N', 'N', n, o, o, multiplicity, C.data(), n, block.data(), o, 0.0, half.data(), n);
                gemm('N', 'T', n, n, o, 1.0, half.data(), n, C.data(), n, 1.0,
                     spherical.data() + static_cast<std::size_t>(u) * nn, n);
            }
        }
        weights.resize(static_cast<std::size_t>(nn) * nc);
        gemm('N', 'T', nc, nn, ns, 1.0, U.data(), nc, spherical.data(), nn, 0.0, weights.data(), nc);
    }

    void contract(const ShellBlockPairList& shells, const native::internal::RysDerivativePairs& derivatives, int left,
                  int right, const std::vector<int>& shell_atom, int atom, int n, xt::xtensor<double, 2>& grad)
    {
        const auto& bra = shells.pairs[left];
        const auto& ket = shells.pairs[right];
        const auto& A = shells.blocks[bra.si];
        const auto& B = shells.blocks[bra.sj];
        const auto& P = shells.blocks[ket.si];
        const int a = shell_atom[A.ao_start];
        const int b = shell_atom[B.ao_start];
        if (a == b && b == atom)
            return;
        const double factor = bra.si == bra.sj ? 1.0 : 2.0;
        const int nc = P.n_cart;
        const int width = B.n_cart * nc;
        const int size = A.n_cart * width;
        // If two centers move together, translation invariance leaves
        // only the derivative on the lone center.
        const int lone = a == b ? 2 : a == atom ? 1 : b == atom ? 0 : -1;
        const int axes = lone < 0 ? 9 : 3;
        deriv.assign(static_cast<std::size_t>(axes) * size, 0.0);
        if (lone < 0)
        {
            const auto stride = static_cast<std::size_t>(3) * size;
            derivatives.accumulate_abc(left, right, deriv.data(), deriv.data() + stride, deriv.data() + 2 * stride);
        }
        else
        {
            native::rys_eri_block_deriv(A, B, P, shells.blocks[ket.sj], lone, deriv.data());
        }
        const int owners[] = {a, b, atom};
        for (int axis = 0; axis < axes; ++axis)
        {
            double sum = 0;
            for (int ia = 0; ia < A.n_cart; ++ia)
            {
                const auto* w = weights.data() + (static_cast<std::size_t>(A.ao_start + ia) * n + B.ao_start) * nc;
                const auto* row =
                    deriv.data() + static_cast<std::size_t>(axis) * size + static_cast<std::size_t>(ia) * width;
                for (int t = 0; t < width; ++t)
                    sum += w[t] * row[t];
            }
            sum *= factor;
            if (lone < 0)
            {
                grad(owners[axis / 3], axis % 3) += sum;
            }
            else
            {
                grad(owners[lone], axis) += sum;
                grad(owners[(lone + 1) % 3], axis) -= sum;
            }
        }
    }
};
} // namespace

xt::xtensor<double, 2> DensityFitting::jk_gradient(const IntegralView& ints, const RealMatrix& alpha,
                                                   const RealMatrix* beta) const
{
    const int n = n_ao_;
    const int m = n_aux_;
    if (ints.n_ao_cart() != n || ints.shell_atom.size() != ints.shells.size() ||
        static_cast<int>(alpha.shape(0)) != ints.n_basis ||
        (beta && beta->size() && static_cast<int>(beta->shape(0)) != ints.n_basis))
        throw std::invalid_argument("DensityFitting::jk_gradient: inconsistent AO dimensions");

    // E₂ = (||Σσ tr hσ||² − Σσ ||hσ||²)/2. Differentiating V⁻¹ gives
    // dE₂/dV = (Σσ Xσ Xσᵀ − q qᵀ)/2, q = Σσ tr Xσ.
    // Only J couples different spins. A null beta repeats alpha twice.
    const double multiplicity = beta ? 1.0 : 2.0;
    std::vector<OccupiedPairs> spins;
    spins.push_back(transform_pairs(ints, alpha, B_, W_));
    if (beta && beta->size())
        spins.push_back(transform_pairs(ints, *beta, B_, W_));
    std::vector<double> q(m);
    RealMatrix metric_weight = xt::zeros<double>({m, m});
    for (const auto& [C, X] : spins)
    {
        const int o = static_cast<int>(C.shape(1));
        for (int i = 0; i < o; ++i)
        {
            for (int p = 0; p < m; ++p)
                q[p] += multiplicity * X(p, i * (i + 3) / 2);
        }
        linalg::internal::syrk_lower('N', m, static_cast<int>(X.shape(1)), multiplicity, X.data(), m, 1.0,
                                     metric_weight.data(), m);
    }
    linalg::internal::syrk_lower('N', m, 1, -1.0, q.data(), m, 1.0, metric_weight.data(), m);
    const auto aux = blocks_from_shells(aux_list_.shells);
    const DummyS dummy;
    // Cache the orbital products and (P,1) products once for all panels.
    // The dummy and both shell lists outlive the borrowed block descriptors.
    ShellBlockPairList shells;
    shells.blocks = blocks_from_shells(ints.shells);
    shells.blocks.reserve(shells.blocks.size() + 2 * aux.size());
    shells.pairs.reserve(pairs_.size() + aux.size());
    for (std::size_t k = 0; k < pairs_.size(); ++k)
        shells.pairs.push_back({pairs_[k].first, pairs_[k].second, q_pair_[k]});
    for (std::size_t ip = 0; ip < aux.size(); ++ip)
    {
        const int unit = static_cast<int>(shells.blocks.size());
        shells.blocks.push_back(dummy.block(aux[ip].center));
        shells.blocks.push_back(aux[ip]);
        shells.pairs.push_back({unit + 1, unit, q_aux_[ip]});
    }
    const native::internal::RysDerivativePairs derivatives{shells};
    const auto natoms = ints.atoms.size();
    std::vector<xt::xtensor<double, 2>> partial(omp_get_max_threads());
    for (auto& g : partial)
        g = xt::zeros<double>({natoms, std::size_t{3}});
    std::vector<std::exception_ptr> failures(partial.size());
#pragma omp parallel
    {
        auto& grad = partial[omp_get_thread_num()];

        ShellPanel panel;
#pragma omp for schedule(dynamic)
        for (std::size_t ip = 0; ip < aux.size(); ++ip)
        {
            try
            {
                const auto& P = aux[ip];
                const int right = static_cast<int>(pairs_.size() + ip);
                const int atom = aux_list_.atom_of[P.ao_start];
                const int p0 = aux_sph_start_[ip];
                const auto& U = aux_c2s_[ip];
                panel.metric(ip, aux, aux_list_.atom_of, aux_sph_start_, aux_c2s_, metric_weight, grad);
                panel.ao_weights(spins, q, multiplicity, n, p0, U);
                for (std::size_t k = 0; k < pairs_.size(); ++k)
                {
                    if (shells.pairs[k].schwarz * shells.pairs[right].schwarz < kSchwarzThr)
                        continue;
                    panel.contract(shells, derivatives, static_cast<int>(k), right, ints.shell_atom, atom, n, grad);
                }
            }
            catch (...)
            {
                failures[omp_get_thread_num()] = std::current_exception();
            }
        }
    }
    xt::xtensor<double, 2> result = xt::zeros<double>({natoms, std::size_t{3}});
    for (std::size_t i = 0; i < partial.size(); ++i)
    {
        if (failures[i])
            std::rethrow_exception(failures[i]);
        result += partial[i];
    }
    return result;
}

} // namespace ATV::cpu::scf::internal
