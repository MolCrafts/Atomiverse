/// @file cpu/observe/mulliken.cpp
/// @brief Mulliken populations in the determinant's working AO basis.

#include "atomiverse/cpu/observe/mulliken.h"
#include "atomiverse/cpu/observe/internal/mulliken.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"

#include "atomiverse/cpu/linalg/internal/blas.h"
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

std::vector<double> internal::mulliken_ao(const IntegralView& pack,
                                          const scf::SlaterDeterminant& det,
                                          scf::SlaterDeterminant::Spin spin) {
    const auto& c = det.coefficients(spin);
    const auto& f = det.occupations(spin);
    const int n = pack.n_basis;
    if (n <= 0 || c.shape()[0] != static_cast<std::size_t>(n)
        || pack.S.shape()[0] != c.shape()[0]
        || pack.S.shape()[1] != c.shape()[0])
        throw std::invalid_argument(
            "Mulliken: incompatible orbitals or overlap");

    // Equal occupations give a single GEMM for Aufbau and disjoint panels
    // for MOM. Never read unoccupied columns, even for an empty spin channel.
    struct Panel {
        const double* data;
        int width;
        double weight;
    };
    std::vector<Panel> panels;
    for (std::size_t first = 0; first < f.size();) {
        auto end = first + 1;
        while (end < f.size() && f(end) == f(first))
            ++end;
        if (f(first) > 0)
            panels.push_back({c.data() + first * n,
                              static_cast<int>(end - first), f(first)});
        first = end;
    }

    // Contract each density tile while hot. Each worker owns complete AO
    // rows, with no shared atom updates. The population tolerance is 1e-8 e.
    constexpr int tile = 32;
    std::vector<double> ao(n);
    if (panels.empty())
        return ao;
#pragma omp parallel for if (n > tile) schedule(static)
    for (int row = 0; row < n; row += tile) {
        double d[tile * tile];
        const int height = std::min(tile, n - row);
        for (int col = 0; col < n; col += tile) {
            const int width = std::min(tile, n - col);
            const double* overlap = pack.S.data() + std::size_t(row) * n + col;
            bool nonzero = false;
            for (int i = 0; i < height && !nonzero; ++i)
                for (int j = 0; j < width; ++j)
                    nonzero |= overlap[i * n + j] != 0.0;
            if (!nonzero)
                continue;
            double beta = 0;
            for (const auto& panel : panels) {
                linalg::internal::gemm('N', 'T', width, height, panel.width,
                                       panel.weight, panel.data + col, n,
                                       panel.data + row, n, beta, d, tile);
                beta = 1;
            }
            for (int i = 0; i < height; ++i) {
                double sum = 0;
#pragma omp simd reduction(+ : sum)
                for (int j = 0; j < width; ++j)
                    sum += d[i * tile + j] * overlap[i * n + j];
                ao[row + i] += sum;
            }
        }
    }
    return ao;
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
    const auto owners = working_owners(pack);
    const auto alpha = mulliken_ao(pack, det, Spin::alpha);
    const auto beta = det.restricted() ? std::vector<double>{}
                                       : mulliken_ao(pack, det, Spin::beta);
    for (const auto& atom : pack.atoms)
        charges.push_back(atom.Z);
    spins.resize(charges.size());
    for (std::size_t i = 0; i < owners.size(); ++i) {
        const double b = det.restricted() ? alpha[i] : beta[i];
        charges[owners[i]] -= alpha[i] + b;
        spins[owners[i]] += alpha[i] - b;
    }
}

template internal::Mulliken::Mulliken(const scf::RHF&);
template internal::Mulliken::Mulliken(const scf::UHF&);
} // namespace ATV::cpu
