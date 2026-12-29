/// @file cpu/vibration/supercell.cpp
/// @brief Expand a unit-cell Frame into an \(n_a\times n_b\times n_c\) supercell.

#include "atomiverse/cpu/vibration/supercell.h"

#include <limits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/pw_species.h"

namespace ATV::cpu::vib
{

int internal::supercell_atoms(int n_unit, int na, int nb, int nc)
{
    if (na < 1 || nb < 1 || nc < 1)
        throw std::invalid_argument("Phonon: supercell factors na,nb,nc must be ≥ 1");
    if (n_unit <= 0)
        throw std::invalid_argument("Phonon: unit cell has no atoms");
    if (n_unit > std::numeric_limits<int>::max() / 6 / na / nb / nc)
        throw std::invalid_argument("Phonon: supercell exceeds the displacement index range");
    return n_unit * na * nb * nc;
}

cpu::Frame expand_supercell(const cpu::Frame& unit, int na, int nb, int nc)
{
    const int n_unit = unit.nlocal();
    const int n_sc = internal::supercell_atoms(n_unit, na, nb, nc);
    cpu::Frame sc(n_sc);

    const Mat3& cell = unit.box.cell();
    // Columns of cell are lattice vectors a, b, c [Å].
    const double ax = cell(0, 0);
    const double ay = cell(1, 0);
    const double az = cell(2, 0);
    const double bx = cell(0, 1);
    const double by = cell(1, 1);
    const double bz = cell(2, 1);
    const double cx = cell(0, 2);
    const double cy = cell(1, 2);
    const double cz = cell(2, 2);

    Mat3 sc_cell;
    sc_cell(0, 0) = ax * na;
    sc_cell(1, 0) = ay * na;
    sc_cell(2, 0) = az * na;
    sc_cell(0, 1) = bx * nb;
    sc_cell(1, 1) = by * nb;
    sc_cell(2, 1) = bz * nb;
    sc_cell(0, 2) = cx * nc;
    sc_cell(1, 2) = cy * nc;
    sc_cell(2, 2) = cz * nc;
    sc.box.set_cell(sc_cell);

    const auto ux = unit.span(kAtom_x);
    const auto uy = unit.span(kAtom_y);
    const auto uz = unit.span(kAtom_z);
    // Each identity column the unit cell carries is replicated; one it
    // leaves out stays out of the supercell too.
    const bool has_type = unit.has("atoms", kAtom_type.key);
    const bool has_species = unit.has("atoms", kAtom_atomic_number.key);
    const bool has_slots = unit.has("atoms", kAtomPwSpecies.key);
    if (!has_type)
        sc.block("atoms").erase(kAtom_type.key);
    if (!has_species)
        sc.block("atoms").erase(kAtom_atomic_number.key);
    if (has_slots)
        sc.block("atoms").insert(kAtomPwSpecies.key, unit.block("atoms").columns().at(kAtomPwSpecies.key).spec());
    const int* ut = has_type ? unit.span(kAtom_type).data() : nullptr;
    const int* uz_species = has_species ? unit.span(kAtom_atomic_number).data() : nullptr;
    const int* unit_slots = has_slots ? unit.span(kAtomPwSpecies).data() : nullptr;
    const auto um = unit.span(kAtom_mass);

    auto sx = sc.span(kAtom_x);
    auto sy = sc.span(kAtom_y);
    auto sz = sc.span(kAtom_z);
    int* st = has_type ? sc.span(kAtom_type).data() : nullptr;
    int* sz_species = has_species ? sc.span(kAtom_atomic_number).data() : nullptr;
    int* sc_slots = has_slots ? sc.span(kAtomPwSpecies).data() : nullptr;
    auto sm = sc.span(kAtom_mass);
    auto stag = sc.span(kAtom_tag);

    int out = 0;
    for (int ia = 0; ia < na; ++ia)
    {
        for (int ib = 0; ib < nb; ++ib)
        {
            for (int ic = 0; ic < nc; ++ic)
            {
                const double ox = ia * ax + ib * bx + ic * cx;
                const double oy = ia * ay + ib * by + ic * cy;
                const double oz = ia * az + ib * bz + ic * cz;
                for (int i = 0; i < n_unit; ++i)
                {
                    sx[out] = static_cast<StorageReal>(static_cast<double>(ux[i]) + ox);
                    sy[out] = static_cast<StorageReal>(static_cast<double>(uy[i]) + oy);
                    sz[out] = static_cast<StorageReal>(static_cast<double>(uz[i]) + oz);
                    if (st)
                        st[out] = ut[i];
                    if (sz_species)
                        sz_species[out] = uz_species[i];
                    if (sc_slots)
                        sc_slots[out] = unit_slots[i];
                    sm[out] = um[i];
                    stag[out] = static_cast<TagInt>(out) + 1;
                    ++out;
                }
            }
        }
    }
    return sc;
}

} // namespace ATV::cpu::vib
