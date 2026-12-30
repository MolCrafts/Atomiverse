/// @file cpu/scf/dmet.cpp
/// @brief Interacting-bath DMET, Wouters et al., JCTC 12, 2706 (2016).
#include "atomiverse/cpu/scf/internal/dmet.h"

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/casscf_fock.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

namespace ATV::cpu::scf
{
namespace internal
{
SchmidtSpace schmidt_space(const RealMatrix& occupied, std::span<const int> fragment)
{
    const auto n = occupied.shape(0);
    std::vector<bool> inside(n);
    for (int row : fragment)
        inside.at(row) = true;
    std::vector<int> environment;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (!inside[i])
            environment.push_back(static_cast<int>(i));
    }

    // The squared singular values are per-spin occupations, in descending
    // order. The thin left vectors already have unit norm on the environment.
    constexpr double tau = 1e-12;
    RealMatrix left;
    int core = 0;
    int bath = 0;
    if (!environment.empty())
    {
        RealMatrix rows = xt::view(occupied, xt::keep(environment), xt::all());
        auto [vectors, values, right] = xt::linalg::svd(rows, false);
        left = std::move(vectors);
        for (double sigma : values)
        {
            const double weight = sigma * sigma;
            if (weight >= 1 - tau)
            {
                ++core;
            }
            else if (weight > tau)
            {
                ++bath;
            }
        }
    }
    const int size = static_cast<int>(fragment.size());
    if (bath > size)
        throw std::runtime_error("DMET: Schmidt rank exceeds fragment dimension");
    const int active = size + bath;
    xt::xtensor<double, 2> columns = xt::zeros<double>({n, static_cast<std::size_t>(core + active)});
    for (int i = 0; i < size; ++i)
        columns(fragment[i], core + i) = 1;
    for (std::size_t i = 0; i < environment.size(); ++i)
    {
        for (int j = 0; j < core; ++j)
            columns(environment[i], j) = left(i, j);
        for (int j = 0; j < bath; ++j)
            columns(environment[i], core + size + j) = left(i, core + j);
    }
    return {std::move(columns), core, active};
}

double Impurity::share(int fragment_size, const xt::xtensor<double, 2>& one, const xt::xtensor<double, 4>& two) const
{
    // Real RDM and integral symmetries make equal index sharing a prefix
    // contraction. Split the core-active interaction equally between partners.
    const auto a = one.shape(0);
    const auto pairs = fragment_size * a;
    double energy = 0;
    for (std::size_t i = 0; i < pairs; ++i)
        energy += (bare.flat(i) + effective.flat(i)) * one.flat(i);
    return 0.5 * std::inner_product(eri.begin(), eri.begin() + pairs * a * a, two.begin(), energy);
}

Impurity hubbard_impurity(const SchmidtSpace& space, const xt::xtensor<double, 2>& hopping, double u)
{
    const auto& [columns, core, active] = space;
    const int n = static_cast<int>(columns.shape(0));
    const xt::xtensor<double, 2> A = xt::view(columns, xt::all(), xt::range(core, core + active));
    Impurity model;
    model.bare = mo_hcore(hopping, A, active);
    model.effective = model.bare;
    // P(i,pq) = A_ip A_iq. The only nonzero site ERIs are (ii|ii)=U,
    // hence V_core(ii) = U sum_k C_ik^2 and g = U P^T P.
    xt::xtensor<double, 2> products = xt::empty<double>({n, active * active});
    for (int i = 0; i < n; ++i)
    {
        double density = 0;
        for (int k = 0; k < core; ++k)
            density += columns(i, k) * columns(i, k);
        for (int p = 0; p < active; ++p)
        {
            for (int q = 0; q < active; ++q)
            {
                const double pair = A(i, p) * A(i, q);
                products(i, p * active + q) = pair;
                model.effective(p, q) += u * density * pair;
            }
        }
    }
    auto g = xt::linalg::dot(xt::transpose(products), products);
    g *= u;
    g.reshape({active, active, active, active});
    model.eri = std::move(g);
    return model;
}

namespace
{
using Fragments = std::map<int, std::vector<int>>;

Fragments fragments(const Frame& frame, std::span<const int> owners)
{
    constexpr auto message = "DMET: set exactly one positive atoms.group_mask bit on every atom";
    if (!frame.has("atoms", kAtomGroupMask.key))
        throw std::invalid_argument(message);
    const auto masks = frame.span(kAtomGroupMask);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (masks[i] <= 0 || !std::has_single_bit(static_cast<unsigned>(masks[i])))
            throw std::invalid_argument(message);
    }
    Fragments groups;
    for (std::size_t p = 0; p < owners.size(); ++p)
        groups[masks[owners[p]]].push_back(static_cast<int>(p));
    return groups;
}

template <class Project>
DMETResult embed(Frame& frame, const Fragments& groups, const RealMatrix& occupied, double nuclear, Project project)
{
    DMETResult result;
    for (const auto& [id, fragment] : groups)
    {
        const auto space = schmidt_space(occupied, fragment);
        const int electrons = static_cast<int>(occupied.shape(1)) - space.core;
        ci_dimension(space.active, electrons, electrons);
        const auto model = project(space);
        CiDiagnostics check{};
        const auto state = dense_ci_solve(model.effective, model.eri, 0, electrons, electrons, &check);
        if (!(std::isfinite(state.energy) && check.residual <= 1e-11 && std::abs(check.alpha - electrons) <= 1e-10 &&
              std::abs(check.beta - electrons) <= 1e-10))
            throw std::runtime_error("DMET: invalid impurity ground state");
        xt::xtensor<double, 2> one;
        xt::xtensor<double, 4> two;
        make_rdm12(state, space.active, one, two);
        const int size = static_cast<int>(fragment.size());
        const double share = model.share(size, one, two);
        result.fragment_ids.push_back(id);
        result.fragment_energies.push_back(share);
        result.bath_counts.push_back(space.active - size);
        result.core_counts.push_back(space.core);
        result.max_residual = std::max(result.max_residual, check.residual);
        result.e_tot += share;
    }
    result.e_tot += nuclear;
    if (!std::isfinite(result.e_tot))
        throw std::runtime_error("DMET: nonfinite energy");
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = result.e_tot * units::kHartreeInEv;
    return result;
}
} // namespace

DMETResult molecular_dmet(Frame& frame, const IntegralView& ints, const RealMatrix& lowdin, const RealMatrix& occupied,
                          const ExactJK* cache)
{
    std::vector<int> owners;
    for (const auto& block : blocks_from_shells(ints.shells))
    {
        const int owner = ints.shell_atom.at(block.ao_start);
        if (owner < 0 || owner >= frame.nlocal())
            throw std::invalid_argument("DMET: invalid shell owner");
        owners.insert(owners.end(), ints.spherical() ? 2 * block.l + 1 : block.n_cart, owner);
    }
    if (owners.size() != ints.S.shape(0))
        throw std::invalid_argument("DMET: inconsistent working basis");
    const auto groups = fragments(frame, owners);
    // The fragment alone is a lower bound on the active dimension, even with no bath.
    for (const auto& [id, fragment] : groups)
        ci_dimension(static_cast<int>(fragment.size()), 0, 0);
    const RealMatrix q = xt::linalg::dot(xt::transpose(lowdin), xt::linalg::dot(ints.S, occupied));
    std::optional<ExactJK> refined;
    xt::xtensor<double, 4> dense;
    std::optional<CasscfIntegrals> work;
    return embed(frame, groups, q, ints.V_nuc, [&](const SchmidtSpace& space) {
        const auto& [columns, core, active] = space;
        const int m = core + active;
        const xt::xtensor<double, 2> C = xt::linalg::dot(lowdin, columns);
        if (!work)
        {
            // Refine the screened RHF pairs once, after the first valid CI dimension.
            // Tighten the cutoff by the square root of the Cartesian tensor size.
            if (cache)
            {
                const double n = ints.n_ao_cart();
                refined.emplace(ints, *cache, 1e-16 / (n * n));
            }
            else if (!ints.ERI.size())
            {
                dense = ints.eri_working();
            }
        }
        // Cached rows are owned by the transform. Keep only one expansion across fragment sizes.
        if (!work || work->coulomb().shape(0) != static_cast<std::size_t>(m) ||
            work->coulomb().shape(2) != static_cast<std::size_t>(active))
        {
            work.emplace(dense.size() ? dense : ints.ERI, m, active, refined ? &*refined : nullptr, ints.n_basis);
        }
        auto& mo = *work;
        mo.transform(ints.Hcore, C, core);
        Impurity model;
        model.effective = xt::view(mo.inactive(), xt::range(core, m), xt::range(core, m));
        model.bare = core ? mo_hcore(ints.Hcore, xt::view(C, xt::all(), xt::range(core, m)), active) : model.effective;
        model.eri = xt::view(mo.coulomb(), xt::range(core, m), xt::range(core, m), xt::all(), xt::all());
        return model;
    });
}
} // namespace internal

HubbardDMET::HubbardDMET(double t, double u) : t_(t), u_(u)
{
    if (!(t > 0 && std::isfinite(t) && std::isfinite(u)))
        throw std::invalid_argument("HubbardDMET: supply finite t > 0 and finite u in Hartree");
}

DMETResult HubbardDMET::calc_energy(Frame& frame) const
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    const int n = frame.nlocal();
    if (n < 2 || n % 2 != 0 || !frame.has_bonded())
        throw std::invalid_argument("HubbardDMET: supply an even number of sites and one bond per edge");
    std::vector<int> owners(n);
    std::iota(owners.begin(), owners.end(), 0);
    const auto groups = internal::fragments(frame, owners);
    const auto& index = frame.meta.get(kTagIndex);
    const auto count = frame.span(kAtom_num_bond);
    const auto partners = frame.span(kAtom_bond_atom);
    xt::xtensor<double, 2> h = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int k = 0; k < count[i]; ++k)
        {
            const auto row = index.find(partners(i, k));
            if (row == index.end() || row->second < 0 || row->second >= n)
                throw std::invalid_argument("HubbardDMET: supply a local bond partner with a valid tag");
            const int j = row->second;
            if (i == j || h(i, j) != 0)
                throw std::invalid_argument("HubbardDMET: supply each undirected edge once without self bonds");
            h(i, j) = h(j, i) = -t_;
        }
    }
    const auto [energies, vectors] = xt::linalg::eigh(h);
    const int half = n / 2;
    if (!(energies(half) - energies(half - 1) > 1e-12 * t_))
        throw std::invalid_argument("HubbardDMET: supply a gapped half-filled hopping spectrum");
    const RealMatrix occupied = xt::view(vectors, xt::all(), xt::range(0, half));
    return internal::embed(frame, groups, occupied, 0, [&](const internal::SchmidtSpace& space) {
        return internal::hubbard_impurity(space, h, u_);
    });
}
} // namespace ATV::cpu::scf
