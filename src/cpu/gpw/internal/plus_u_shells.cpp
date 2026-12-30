/// @file src/cpu/gpw/internal/plus_u_shells.cpp
/// @brief Correlated shells of a geometry (see header).
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"

#include <algorithm>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/gpw_parameters.h"

namespace ATV::cpu::gpw::internal
{

PlusUShells plus_u_shells(const std::vector<GpwAtom>& atoms, const std::vector<PlusU>& plus_u)
{
    PlusUShells shells;
    shells.z_of_atom.reserve(atoms.size());
    for (std::size_t a = 0; a < atoms.size(); ++a)
    {
        const GpwAtom& atom = atoms[a];
        shells.z_of_atom.push_back(atom.z);
        for (std::size_t f = 0; f < atom.basis.size(); ++f)
        {
            AoShellTag tag;
            tag.atom = static_cast<int>(a);
            tag.l = f < atom.basis_l.size() ? atom.basis_l[f] : -1;
            shells.tags.push_back(tag);
        }
    }
    for (const PlusU& entry : plus_u)
    {
        if (!(entry.u_minus_j_ev > 0.0) || entry.l < 0)
            continue;
        shells.z_keys.push_back(static_cast<int>(entry.element));
        shells.slots.push_back({entry.l, entry.u_minus_j_ev / units::kHartreeInEv});
    }
    return shells;
}

bool has_physical_fillings(const linalg::RealMatrix& occupation)
{
    constexpr double kExcess = 0.5;
    const xt::xtensor<double, 1> fillings = xt::linalg::eigvalsh(occupation);
    const auto [low, high] = std::ranges::minmax(fillings);
    return low >= -kExcess && high <= 1.0 + kExcess;
}

bool has_physical_fillings(const PlusUShells& shells, const linalg::RealMatrix& potential)
{
    for (std::size_t atom = 0; atom < shells.z_of_atom.size(); ++atom)
    {
        for (std::size_t k = 0; k < shells.slots.size(); ++k)
        {
            if (shells.z_keys[k] != shells.z_of_atom[atom])
                continue;
            const auto idx = ao_indices_for_shell(shells.tags, static_cast<int>(atom), shells.slots[k].l);
            if (idx.empty())
                continue;
            const linalg::RealMatrix shell = xt::view(potential, xt::keep(idx), xt::keep(idx));
            if (!has_physical_fillings(0.5 * xt::eye<double>(idx.size()) - shell / shells.slots[k].U_ha))
                return false;
        }
    }
    return true;
}

void warn_unphysical_fillings()
{
    ATV_WARN(
        "GPW: a DFT+U shell has fillings far outside 0 to 1, where the +U energy has no physical meaning. Its basis "
        "functions overlap those of the neighbors too much; apply set_plus_u to a localized shell (d or f), or use "
        "a smaller U or a more compact basis");
}

} // namespace ATV::cpu::gpw::internal
