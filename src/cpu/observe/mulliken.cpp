/// @file cpu/observe/mulliken.cpp
/// @brief Mulliken populations in the determinant's working AO basis.

#include "atomiverse/cpu/observe/mulliken.h"
#include "atomiverse/cpu/observe/internal/mulliken.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu {
namespace {

using scf::internal::IntegralView;

std::vector<int> working_owners(const IntegralView& pack) {
    if (pack.shell_atom.size() != pack.shells.size()
        || pack.shells.size() != static_cast<std::size_t>(pack.n_ao_cart())
        || std::any_of(
            pack.shell_atom.begin(), pack.shell_atom.end(), [&](int atom) {
                return atom < 0
                       || static_cast<std::size_t>(atom) >= pack.atoms.size();
            }))
        throw std::invalid_argument("Mulliken: invalid Cartesian AO ownership");
    if (!pack.spherical())
        return pack.shell_atom;

    std::vector<int> owners;
    owners.reserve(pack.n_basis);
    for (const auto& block : scf::blocks_from_shells(pack.shells)) {
        const int atom = pack.shell_atom[block.ao_start];
        if (block.ao_start + block.n_cart > pack.n_basis_cart
            || !std::all_of(pack.shell_atom.begin() + block.ao_start,
                            pack.shell_atom.begin() + block.ao_start
                                + block.n_cart,
                            [atom](int a) { return a == atom; }))
            throw std::invalid_argument(
                "Mulliken: inconsistent shell ownership");
        owners.insert(owners.end(), 2 * block.l + 1, atom);
    }
    if (owners.size() != static_cast<std::size_t>(pack.n_basis))
        throw std::invalid_argument("Mulliken: incomplete spherical AO map");
    return owners;
}

// Symmetric densities and overlap let both layouts consume contiguous
// rows (or columns). Only diag(DS) is needed, with a 1e-8 e population gate.
template <bool paired, typename Matrix>
auto populations(const IntegralView& pack, const Matrix& alpha,
                 const Matrix& beta) {
    const auto n = static_cast<std::size_t>(pack.n_basis);
    if (pack.n_basis <= 0 || pack.S.shape()[0] != n || pack.S.shape()[1] != n
        || alpha.shape() != pack.S.shape() || beta.shape() != pack.S.shape())
        throw std::invalid_argument(
            "Mulliken: incompatible density or overlap dimensions");
    const auto owners = working_owners(pack);
    std::vector<double> a(pack.atoms.size()), b(paired ? pack.atoms.size() : 0);
    for (std::size_t mu = 0; mu < n; ++mu) {
        double pa = 0, pb = 0;
#pragma omp simd reduction(+ : pa, pb)
        for (std::size_t nu = 0; nu < n; ++nu) {
            const auto i = mu * n + nu;
            const double s = pack.S.data()[i];
            pa += alpha.data()[i] * s;
            if constexpr (paired)
                pb += beta.data()[i] * s;
        }
        a[owners[mu]] += pa;
        if constexpr (paired)
            b[owners[mu]] += pb;
    }
    return std::pair{std::move(a), std::move(b)};
}

} // namespace

std::vector<double> mulliken_charge(const IntegralView& pack,
                                    const xt::xtensor<double, 2>& P) {
    auto q = populations<false>(pack, P, P).first;
    for (std::size_t i = 0; i < q.size(); ++i)
        q[i] = pack.atoms[i].Z - q[i];
    return q;
}

std::vector<double> mulliken_spin(const IntegralView& pack,
                                  const xt::xtensor<double, 2>& P_alpha,
                                  const xt::xtensor<double, 2>& P_beta) {
    auto [a, b] = populations<true>(pack, P_alpha, P_beta);
    for (std::size_t i = 0; i < a.size(); ++i)
        a[i] -= b[i];
    return a;
}

template <typename Method>
internal::Mulliken::Mulliken(const Method& method) {
    if (!method.has_result() || !method.converged()
        || !std::isfinite(method.energy()))
        throw std::runtime_error(
            "Mulliken analysis requires a converged solve");
    const auto pack = method.integral_view_();
    const auto& det = method.determinant();
    using Spin = scf::SlaterDeterminant::Spin;
    const auto alpha = det.density(Spin::alpha);
    if (det.restricted()) {
        charges = populations<false>(pack, alpha, alpha).first;
        spins.resize(charges.size());
        for (std::size_t i = 0; i < charges.size(); ++i)
            charges[i] = pack.atoms[i].Z - 2 * charges[i];
    } else {
        auto [a, b] = populations<true>(pack, alpha, det.density(Spin::beta));
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double spin = a[i] - b[i];
            a[i] = pack.atoms[i].Z - (a[i] + b[i]);
            b[i] = spin;
        }
        charges = std::move(a);
        spins = std::move(b);
    }
}

template internal::Mulliken::Mulliken(const scf::RHF&);
template internal::Mulliken::Mulliken(const scf::UHF&);
} // namespace ATV::cpu
