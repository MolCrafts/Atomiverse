#include "atomiverse/cpu/scf/npa.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <type_traits>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/linalg/eigensolve.h"
#include "atomiverse/cpu/scf/internal/cart2sph.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf {
namespace internal {
namespace {
using Spin = SlaterDeterminant::Spin;
using xt::linalg::dot;
constexpr std::array output_columns{kNpaPopulation, kNpaCharge, kNpaSpin};

// All-electron shell counts (s,p,d,f) by inclusive upper Z, grouped
// from PySCF 2.15.1 data/elements.py N_CORE[_VALENCE]_SHELLS
// (Copyright 2014-2020 The PySCF Developers, Apache-2.0).
struct ShellCounts {
    int last;
    std::array<int, 4> core, minimal;
};
constexpr ShellCounts counts[] = {
    {2, {0, 0, 0, 0}, {1, 0, 0, 0}},   {4, {1, 0, 0, 0}, {2, 0, 0, 0}},
    {10, {1, 0, 0, 0}, {2, 1, 0, 0}},  {12, {2, 1, 0, 0}, {3, 1, 0, 0}},
    {18, {2, 1, 0, 0}, {3, 2, 0, 0}},  {20, {3, 2, 0, 0}, {4, 2, 0, 0}},
    {30, {3, 2, 0, 0}, {4, 2, 1, 0}},  {36, {3, 2, 1, 0}, {4, 3, 1, 0}},
    {38, {4, 3, 1, 0}, {5, 3, 1, 0}},  {45, {4, 3, 1, 0}, {5, 3, 2, 0}},
    {46, {4, 3, 1, 0}, {4, 3, 2, 0}},  {48, {4, 3, 1, 0}, {5, 3, 2, 0}},
    {54, {4, 3, 2, 0}, {5, 4, 2, 0}},  {56, {5, 4, 2, 0}, {6, 4, 2, 0}},
    {57, {5, 4, 2, 0}, {6, 4, 3, 0}},  {58, {5, 4, 2, 0}, {6, 4, 3, 1}},
    {63, {5, 4, 2, 0}, {6, 4, 2, 1}},  {65, {5, 4, 2, 0}, {6, 4, 3, 1}},
    {70, {5, 4, 2, 0}, {6, 4, 2, 1}},  {80, {5, 4, 2, 1}, {6, 4, 3, 1}},
    {86, {5, 4, 3, 1}, {6, 5, 3, 1}},  {88, {6, 5, 3, 1}, {7, 5, 3, 1}},
    {90, {6, 5, 3, 1}, {7, 5, 4, 1}},  {93, {6, 5, 3, 1}, {7, 5, 4, 2}},
    {95, {6, 5, 3, 1}, {7, 5, 3, 2}},  {97, {6, 5, 3, 1}, {7, 5, 4, 2}},
    {102, {6, 5, 3, 1}, {7, 5, 3, 2}}, {112, {6, 5, 3, 2}, {7, 5, 4, 2}},
    {116, {6, 5, 4, 2}, {7, 6, 4, 2}}, {118, {6, 3, 4, 2}, {7, 6, 4, 2}},
};

// PySCF lo.nao._cart_averge_wt. The Cartesian integral path uses
// libcint radial normalization, including for d and f.
} // namespace
const RealMatrix& NpaBasis::angular_weights(int l) {
    static const auto weights = [] {
        CartToSph tables;
        std::array<RealMatrix, kMaxLOrbital + 1> result;
        for (int j = 0; j <= kMaxLOrbital; ++j) {
            const auto& t = tables.matrix(j);
            result[j] = dot(t, xt::transpose(t));
        }
        return result;
    }();
    return weights.at(l);
}

namespace {
// Incorporate sqrt(f) into each occupied column once. SF (SF)^T
// is the spin contribution to SDS, including fractional occupations.
RealMatrix occupied_overlap(const RealMatrix& s, const SlaterDeterminant& det,
                            Spin spin) {
    const auto& f = det.occupations(spin);
    const auto& c = det.coefficients(spin);
    if (c.shape(0) != s.shape(0))
        throw std::invalid_argument(
            "NPA: determinant and overlap dimensions differ");
    const auto nocc =
        std::count_if(f.begin(), f.end(), [](double w) { return w > 0; });
    RealMatrix occupied =
        RealMatrix::from_shape({c.shape(0), static_cast<size_t>(nocc)});
    if (!nocc)
        return occupied;
    int col = 0;
    for (size_t j = 0; j < f.size(); ++j)
        if (f(j) > 0)
            xt::view(occupied, xt::all(), col++) =
                std::sqrt(f(j)) * xt::view(c, xt::all(), j);
    return dot(s, occupied);
}

// Symmetric inverse square root with PySCF lo.orth.lowdin's cutoff.
// Losing any direction would invalidate the per-atom trace.
RealMatrix orthogonalize(const RealMatrix& x, const RealMatrix& s) {
    const RealMatrix gram = dot(xt::transpose(x), dot(s, x));
    auto [e, u] = xt::linalg::eigh(gram);
    RealMatrix scaled = u;
    for (size_t j = 0; j < e.size(); ++j) {
        if (!(e(j) > NpaBasis::rank_cutoff))
            throw std::runtime_error("NPA: rank-deficient weighted overlap");
        xt::view(scaled, xt::all(), j) /= std::sqrt(e(j));
    }
    return dot(x, dot(scaled, xt::transpose(u)));
}
} // namespace

NpaGroup& NpaBasis::group(GroupIndex& index, int atom, int l) {
    const int z = species.at(atom);
    if (l < 0 || l > kMaxLOrbital || l >= int(counts[0].core.size()) || z < 1
        || z > counts[std::size(counts) - 1].last)
        throw std::invalid_argument(
            "NPA: unsupported element or angular momentum");
    // One-based indices survive reallocation and leave zero for unseen groups.
    auto& id = index.at(atom)[l];
    if (id)
        return groups[id - 1];
    const auto* row = std::lower_bound(
        std::begin(counts), std::end(counts), z,
        [](const ShellCounts& r, int value) { return r.last < value; });
    groups.push_back({atom, l, row->core[l], row->minimal[l], {}});
    id = static_cast<int>(groups.size());
    return groups.back();
}

void NpaBasis::update(const IntegralView& ints) {
    if (ints.has_ecp)
        throw std::invalid_argument("NPA: ECP cores are unsupported");
    // The borrowed method's basis is immutable. Its shell order depends
    // only on the ordered species, never on coordinates.
    NpaBasis next;
    next.spherical = ints.spherical();
    for (const auto& atom : ints.atoms)
        next.species.push_back(atom.Z);
    if (!next.species.empty() && species == next.species
        && dimension == ints.n_basis && spherical == next.spherical)
        return;
    if (next.species.empty() || ints.shell_atom.size() != ints.shells.size())
        throw std::invalid_argument("NPA: incomplete shell ownership");
    GroupIndex index(next.species.size());
    auto& ao = next.dimension;
    for (const auto& b : blocks_from_shells(ints.shells)) {
        const int a = ints.shell_atom.at(b.ao_start);
        const int l = b.l;
        auto& group = next.group(index, a, l);
        const int d = next.spherical ? 2 * l + 1 : b.n_cart;
        auto& indices = group.radial.emplace_back(d, -1);
        if (next.spherical)
            std::iota(indices.begin(), indices.end(), ao);
        for (int k = 0; k < b.n_cart; ++k) {
            const auto& sh = ints.shells.at(b.ao_start + k);
            if (sh.l != l || ints.shell_atom.at(b.ao_start + k) != a
                || sh.cart < 0 || sh.cart >= b.n_cart)
                throw std::invalid_argument(
                    "NPA: inconsistent shell components");
            if (!next.spherical) {
                if (indices[sh.cart] != -1)
                    throw std::invalid_argument(
                        "NPA: duplicate Cartesian component");
                indices[sh.cart] = ao + k;
            }
        }
        ao += d;
    }
    if (ao != ints.n_basis)
        throw std::invalid_argument("NPA: shell dimension mismatch");
    *this = std::move(next);
}

std::vector<std::array<double, 2>>
NpaBasis::populations(const RealMatrix& s, const SlaterDeterminant& det) const {
    const int n = dimension;
    if (n <= 0 || s.shape(0) != size_t(n) || s.shape(1) != size_t(n))
        throw std::invalid_argument("NPA: invalid overlap dimensions");
    const RealMatrix alpha = occupied_overlap(s, det, Spin::alpha);
    const RealMatrix beta =
        det.restricted() ? RealMatrix{} : occupied_overlap(s, det, Spin::beta);
    // Keep the small radial eigenvectors until the three projected
    // spaces are filled. No dense pre-NAO matrix or AO projector.
    struct RadialColumn {
        const NpaGroup& group;
        RealVector coefficients;
    };
    std::array<std::vector<RadialColumn>, 3> spaces;
    for (const auto& group : groups) {
        const auto& [atom, l, core, minimal, radial] = group;
        const int r = static_cast<int>(radial.size());
        const int d = spherical ? 2 * l + 1 : n_cart_of(l);
        const auto& weights = angular_weights(l);
        RealMatrix p = xt::zeros<double>({r, r}), metric = p;
        for (int i = 0; i < r; ++i)
            for (int j = 0; j <= i; ++j) {
                for (int m = 0; m < d; ++m)
                    for (int k = 0; k < d; ++k) {
                        const double w =
                            (spherical ? double(m == k) : weights(m, k))
                            / (2 * l + 1);
                        if (!w)
                            continue;
                        const int a = radial[i][m], b = radial[j][k];
                        const auto entry = [&](const RealMatrix& sf) {
                            double value = 0;
                            for (size_t t = 0; t < sf.shape(1); ++t)
                                value += sf(a, t) * sf(b, t);
                            return value;
                        };
                        p(i, j) +=
                            w
                            * (det.restricted() ? 2 * entry(alpha)
                                                : entry(alpha) + entry(beta));
                        metric(i, j) += w * s(a, b);
                    }
                p(j, i) = p(i, j);
                metric(j, i) = metric(i, j);
            }
        auto [occ, v] = linalg::diagonalize_fock_generalized(p, metric);
        for (int cut : {core, minimal})
            if (cut > 0 && cut < r
                && occ(r - cut) - occ(r - cut - 1) <= occupation_tolerance)
                throw std::runtime_error(
                    "NPA: ambiguous occupation at shell partition");
        for (int j = 0; j < r; ++j) {
            const int space = group.space(j);
            // Scale before projection: (I-CC^T S) B W = V W.
            const double scale = space == 1 ? occ(r - 1 - j) : 1;
            spaces[space].push_back(
                {group, scale * xt::view(v, xt::all(), r - 1 - j)});
        }
    }
    RealMatrix c = xt::zeros<double>({n, n});
    std::vector<int> atoms;
    atoms.reserve(n);
    for (const auto& space : spaces) {
        if (space.empty())
            continue;
        const auto first = atoms.size();
        size_t width = 0;
        for (const auto& col : space)
            width += col.group.radial.front().size();
        RealMatrix x = xt::zeros<double>({size_t(n), width});
        for (const auto& [group, coeff] : space) {
            const auto& radial = group.radial;
            for (size_t m = 0; m < radial.front().size(); ++m) {
                for (size_t i = 0; i < radial.size(); ++i)
                    x(radial[i][m], atoms.size() - first) = coeff(i);
                atoms.push_back(group.atom);
            }
        }
        if (first) {
            const auto previous = xt::view(c, xt::all(), xt::range(0, first));
            x -= dot(previous, dot(xt::transpose(previous), dot(s, x)));
        }
        xt::view(c, xt::all(), xt::range(first, atoms.size())) =
            orthogonalize(x, s);
    }
    const RealMatrix error =
        dot(xt::transpose(c), dot(s, c)) - xt::eye<double>(n);
    if (!(xt::linalg::norm(error) < orthogonality_tolerance))
        throw std::runtime_error("NPA: nonorthogonal natural orbitals");
    // Restoration rotates within each atom and leaves each spin trace invariant.
    std::vector<std::array<double, 2>> result(species.size());
    for (int spin = 0; spin < 2; ++spin) {
        if (spin && det.restricted()) {
            for (auto& pair : result)
                pair[1] = pair[0];
            break;
        }
        const auto& sf = spin ? beta : alpha;
        if (!sf.size())
            continue;
        const RealMatrix y = dot(xt::transpose(c), sf);
        for (size_t j = 0; j < y.shape(1); ++j)
            for (int i = 0; i < n; ++i)
                result[atoms[i]][spin] += y(i, j) * y(i, j);
    }
    return result;
}
} // namespace internal

template <class Method>
void NPA<Method>::run(Frame& frame) {
    if (!method_.ghost_atoms.empty() || !method_.ecp.empty())
        throw std::invalid_argument(
            "NPA: use an all-electron basis without ghosts");
    if constexpr (std::is_same_v<Method, RHF>)
        if (method_.periodic)
            throw std::invalid_argument("NPA: molecular RHF required");
    internal::NpaBasis::validate_columns(frame);
    method_.run(frame);
    if (!method_.has_result())
        throw std::runtime_error("NPA: reference did not converge");
    const auto ints = method_.integral_view_();
    basis_.update(ints);
    const auto& det = method_.determinant();
    const auto values = basis_.populations(ints.S, det);
    using Spin = SlaterDeterminant::Spin;
    const int polarization =
        det.n_electrons(Spin::alpha) - det.n_electrons(Spin::beta);
    internal::NpaBasis::publish(frame, basis_.species, values, ints.n_electrons,
                                method_.charge, polarization);
}
void internal::NpaBasis::validate_columns(Frame& frame) {
    for (auto key : output_columns)
        if (frame.has(key.block, key.key) && frame.span(key).cols() != 1)
            throw std::invalid_argument("NPA: output columns must be scalar");
}
void internal::NpaBasis::publish(
    Frame& frame, const std::vector<int>& species,
    const std::vector<std::array<double, 2>>& values, int expected, int net,
    int polarization) {
    if (values.size() != size_t(frame.nlocal()))
        throw std::runtime_error("NPA: atom count mismatch");
    double electrons = 0, charge = 0, spin = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto [a, b] = values[i];
        electrons += a + b;
        charge += species[i] - (a + b);
        spin += a - b;
    }
    if (!(std::abs(electrons - expected) <= 1e-10
          && std::abs(charge - net) <= 1e-10
          && std::abs(spin - polarization) <= 1e-10))
        throw std::runtime_error("NPA: population conservation failed");
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto target =
        units::has_frame_units(frame)
            ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                               units::reduced_reference(frame))
            : native;
    const units::Conversion convert(native.charge(), target.charge());
    for (auto key : output_columns)
        if (!frame.has(key.block, key.key))
            frame.block(key.block).insert(key.key,
                                          {key.dtype, 1, ColGroup::Core, 0,
                                           kColWriteBack, kDynamicFieldId});
    auto pop = frame.span(kNpaPopulation), q = frame.span(kNpaCharge),
         m = frame.span(kNpaSpin);
    for (size_t i = 0; i < values.size(); ++i) {
        const auto [a, b] = values[i];
        pop[i] = a + b;
        q[i] = convert(species[i] - (a + b));
        m[i] = a - b;
    }
}
template class NPA<RHF>;
template class NPA<UHF>;
} // namespace ATV::cpu::scf
