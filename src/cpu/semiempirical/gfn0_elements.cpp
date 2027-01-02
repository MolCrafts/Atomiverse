/// @file src/cpu/semiempirical/gfn0_elements.cpp
/// @brief GFN0 element contractions and atom-specific shell levels.
#include "gfn0_basis.h"
#include "gfn0_workspace.h"

#include <algorithm>

namespace ATV::cpu::semiempirical
{
void GFN0::Basis::prepare_elements(std::size_t n)
{
    numbers.reserve(n);
    elements.reserve(n);
    shells.reserve(3 * n);
    shell_offsets.resize(n + 1);
    for (std::size_t i = 0; i < basis_data::kGfn0NElements; ++i)
    {
        const auto& e = basis_data::kGfn0Elements[i];
        auto& row = contractions[i];
        for (int j = 0; j < e.n_shell; ++j)
        {
            auto& sh = row[j].shell;
            sh.l = e.ang[j];
            sh.nao = 2 * sh.l + 1;
            sh.rad = e.rad_ang;
            sh.shpoly = 0.01 * e.shell_poly[sh.l];
            internal::basis::fill_shell_prims(sh, e, j, e.valence[j] ? nullptr : &row[0].shell);
            // R² > 80/min(alpha) + 80/min(beta) excludes all primitive pairs.
            row[j].extent =
                internal::kGfn0OverlapExponent / std::ranges::min_element(sh.prim, {}, &internal::basis::Prim::a)->a;
        }
    }
}

// Rebuild the atom offsets on every launch. The species can change without a rebuild.
internal::Gfn0Filling GFN0::Basis::resolve_shells(int charge, int multiplicity)
{
    const auto n_elec = internal::resolve_elements(numbers, charge, elements);
    shells.clear();
    nao = 0;
    for (int i = 0; i < static_cast<int>(elements.size()); ++i)
    {
        shell_offsets[i] = shells.size();
        const auto& e = *elements[i];
        const auto& row = contractions[elements[i] - basis_data::kGfn0Elements];
        for (int j = 0; j < e.n_shell; ++j)
        {
            shells.push_back(
                {&row[j], i, nao, e.ang[j], e.valence[j], e.zeta[j], e.self_e[j], -e.k_cn[j], -e.k_q_shell[j]});
            nao += row[j].shell.nao;
        }
    }
    shell_offsets[elements.size()] = shells.size();
    return {n_elec, multiplicity - 1, nao};
}

void GFN0::Basis::shift_levels(std::span<const double> charges)
{
    for (auto& sh : shells)
    {
        const double q = charges[sh.atom];
        const double quadratic = elements[sh.atom]->k_q_atom * q;
        sh.level += sh.dcn * cn[sh.atom] + (sh.dq - quadratic) * q;
        sh.dq -= 2 * quadratic;
    }
}

} // namespace ATV::cpu::semiempirical
