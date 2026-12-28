/// @file cpu/potentials/dihedral_charmm.cpp
/// @brief CPU DihedralCharmm — V = K(1 + cos(nφ − δ)).

#include "atomiverse/cpu/potentials/dihedral_charmm.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace ATV::cpu
{
DihedralCharmm::DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n,
                               const std::vector<double>& delta, std::vector<double> weights,
                               const std::vector<LJTypeCoeff>& lj14)
    : DihedralCharmm(K, n, delta)
{
    set_.endpoint_ = ATV::internal::Charmm14(K.size(), std::move(weights), lj14);
}

DihedralCharmm::DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n,
                               const std::vector<double>& delta)
    : set_(charmm_torsion_terms(K, n, delta), md::PeriodicTorsionSet::Topology::Dihedral, "DihedralCharmm")
{
}

void DihedralCharmm::check_endpoints(const Frame& f, const std::vector<const ATV::internal::Charmm14*>& terms)
{
    if (!f.has("atoms", kAtom_type.key) || !f.has("atoms", kAtom_charge.key) || !f.has_bonded() ||
        f.meta.get(kMaxSpecial) <= 0)
    {
        throw std::invalid_argument("DihedralCharmm: provide types, charges, "
                                    "bonds and build_special_list()");
    }
    const auto tags = std::as_const(f).span(kAtom_tag);
    std::unordered_map<TagInt, int> rows;
    const int n = f.nlocal();
    for (int i = 0; i < n; ++i)
    {
        if (!rows.emplace(tags[i], i).second)
            throw std::invalid_argument("DihedralCharmm: expected unique tags");
    }
    auto row = [&](TagInt tag) {
        auto it = rows.find(tag);
        if (it == rows.end())
            throw std::invalid_argument("DihedralCharmm: provide complete bonded topology");
        return it->second;
    };
    ATV::internal::CharmmGraph graph(n);
    const auto nb = f.span(kAtom_num_bond);
    const auto bonds = f.span(kAtom_bond_atom);
    for (int i = 0; i < n; ++i)
    {
        for (int m = 0; m < nb[i]; ++m)
            graph.bond(i, row(bonds(i, m)));
    }
    const auto nd = f.span(kAtom_num_dihedral);
    const auto atoms = f.span(kAtom_dihedral_atom);
    const auto types = f.span(kAtom_dihedral_type);
    const auto atom_types = f.span(kAtom_type);
    const auto counts = f.span(kAtom_nspecial);
    const auto partners = f.span(kAtom_special);
    const int width = static_cast<int>(f.meta.get(kMaxSpecial));
    for (int j = 0; j < n; ++j)
    {
        for (int m = 0; m < nd[j]; ++m)
        {
            for (const auto* p : terms)
            {
                graph.check(*p, types(j, m), row(atoms(j, 3 * m)), j, row(atoms(j, 3 * m + 1)),
                            row(atoms(j, 3 * m + 2)), atom_types.data(), tags.data(), counts.data(), partners.data(),
                            width);
            }
        }
    }
}

void DihedralCharmm::build(const BuildContext& ctx)
{
    // The dihedral's 1-4 terms belong with the pair, so both must sit on one
    // rRESPA level.
    if (const auto* respa = ctx.runtime.md.respa;
        respa && (respa->level(ATV::md::RespaTerm::dihedral) != respa->level(ATV::md::RespaTerm::pair)))
    {
        throw std::invalid_argument("Dihedral style charmm must be set to same r-RESPA level as "
                                    "'pair'");
    }
    set_.build(ctx);
}

void DihedralCharmm::compute(const LaunchContext& ctx) { set_.compute(ctx); }

void DihedralCharmm::destroy(const DestroyContext& /*ctx*/) { set_.destroy(); }

} // namespace ATV::cpu
