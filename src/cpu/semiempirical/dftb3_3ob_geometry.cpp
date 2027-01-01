#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"

namespace ATV::cpu::semiempirical::internal
{
double Dftb3Density::prepare_geometry(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives,
                                      const DftbImages* images, const PairList* molecule)
{
    const auto z = f.span(kAtom_atomic_number);
    correction = nullptr;
    if (bind_atoms(f, method.charge()) != occ || offset.back() != m)
        throw std::invalid_argument("DFTB3: rebuild after changing basis size or occupancy");
    if (spin)
    {
        if (!molecule || molecule->inum != n)
            throw std::runtime_error("DFTB3: register a full NeighborList covering the entire molecule");
        bind_spin(spin->layout, method);
    }
    h0.fill(0.);
    s.fill(0.);
    const auto source_x = f.span(kAtom_x);
    const auto source_y = f.span(kAtom_y);
    const auto source_z = f.span(kAtom_z);
    for (int a = 0; a < n; ++a)
    {
        du[a] = derivatives[z[a]];
        x[a] = source_x[a] * to_angstrom * units::kAngstromInBohr;
        y[a] = source_y[a] * to_angstrom * units::kAngstromInBohr;
        bz[a] = source_z[a] * to_angstrom * units::kAngstromInBohr;
    }
    double rep = 0;
    for (int a = 0; a < n; ++a)
    {
        for (int i = offset[a]; i < offset[a + 1]; ++i)
        {
            const int orbital = i - offset[a];
            h0(i, i) = orbital == 0 ? el[a]->e_s : orbital < 4 ? el[a]->e_p : el[a]->e_d;
            s(i, i) = 1;
        }
    }
    const bool diagonal = method.third_order() == DftbThirdOrder::diagonal;
    if (lattice)
    {
        const Box box(f.box.cell() * (to_angstrom * units::kAngstromInBohr), f.box.periodic());
        rep = lattice->refresh(box, species, offset, u, du, x, y, bz, h0, s, kernel, method.hydrogen_damping(), images,
                               mesh ? &*mesh : nullptr, diagonal);
    }
    else
    {
        for (int a = 0; a < n; ++a)
        {
            auto direct = [&](int b) {
                const double dx = x[b] - x[a];
                const double dy = y[b] - y[a];
                const double dz = bz[b] - bz[a];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                dist[a * species.size() + b] = dist[b * species.size() + a] = r;
                if (!std::isfinite(r))
                    throw std::invalid_argument("DFTB3: nonfinite distance");
                if (r > sk_cutoff_3ob(z[a], z[b]))
                    return;
                fill_sk_block_3ob(*el[a], *el[b], z[a], z[b], dx, dy, dz, r, h0, s, offset[a], offset[b]);
                rep += rep_3ob(pair_3ob(z[a], z[b]), r);
            };
            if (molecule)
            {
                molecular_bonds_3ob(*molecule, a, direct);
            }
            else
            {
                for (int b : kernel.cluster_neighbors(a))
                {
                    if (b > a)
                        direct(b);
                }
            }
        }
        kernel.refresh(u, du, dist, species, method.hydrogen_damping(), diagonal);
    }
    if (!mesh)
        eigen->factor(s);
    return rep;
}
} // namespace ATV::cpu::semiempirical::internal
