/// @file src/cpu/gpw/internal/plus_u_shells.cpp
/// @brief Correlated shells of a geometry (see header).
#include "atomiverse/cpu/gpw/internal/plus_u_shells.h"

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

} // namespace ATV::cpu::gpw::internal
