/// @file Frozen local Hartree energy, from the same 64-water periodic
/// projection as the public Python check. CP2K 2026.2 GAPW PBE DZVP-ALL,
/// ALL, FORCE_PAW, GC_SIMPLE 160, Lebedev 302, LMAXN0 2, 600/60 Ry,
/// EPS_SCF 1e-8. O on a 4x4x4 lattice (3.1 Å), H offsets (-.02,.78,-.58)
/// and (-.11,-.74,-.62) Å. The local sum is additive over periodic images.
/// Compare calculate_rho_atom and calculate_rho0_atom followed by the four
/// Vh_1c_atom_energy terms, excluding SCF, smooth grids and KS derivatives.
#include "../core/perf.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gapw_augmentation.h"

#include <cmath>
#include <stdexcept>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/io/xnpy.hpp>

namespace
{
using namespace atv_perf;
using namespace ATV;
using G = cpu::gpw::GapwAugmentation;

ATV_PERF_CASE(s, {"gpw.gapw-augmentation-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Frozen one-center Hartree correction on periodic water",
                  {"energy"},
                  0.1,
                  1e-5})
{
    const int copies = s.size(128);
    if (copies <= 0 || copies > 4096)
        throw UsageError("Set --size to 1..4096 copies of the periodic cell");
    const auto data = xt::load_npy<double>(source_path("tests/data/reference/gapw_bulk.npy"));
    std::size_t pos = 0;
    const auto next = [&] { return data.at(pos++); };
    const auto integer = [&] { return static_cast<int>(next()); };
    const double reference = next();
    const double alpha = next();
    const int nk = integer();
    const int atoms = integer();
    if (nk != 2 || atoms != 192)
        throw std::runtime_error("Expected a 64-water projection");
    std::vector<cpu::gpw::GapwKind> kinds;
    std::vector<int> counts(nk);
    for (int k = 0; k < nk; ++k)
    {
        const int z = integer();
        const double az = next();
        const int shells = integer();
        auto& kind = kinds.emplace_back(cpu::gpw::GapwKind{z, {}, static_cast<double>(z), az, alpha, 2});
        for (int shell = 0; shell < shells; ++shell)
        {
            const int ell = integer();
            kind.shells.emplace_back(ell, next());
            counts[k] += 2 * ell + 1;
        }
    }
    G method(kinds);
    const auto first = pos;
    // One kind index and eight independent pins precede each pair of triangles.
    const auto rows = static_cast<int>((data.size() - first - 9 * static_cast<std::size_t>(atoms)) / 2);
    cpu::Frame frame(atoms * copies);
    auto& block = frame.blocks.emplace("gapw", cpu::Block(rows * copies)).first->second;
    const auto insert = [&](auto key) { block.insert(key.key, {.dtype = key.dtype}); };
    insert(G::tag);
    insert(G::row);
    insert(G::column);
    insert(G::hard);
    insert(G::soft);
    const auto tags = frame.span(kAtom_tag);
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto owner = frame.span(G::tag);
    const auto ii = frame.span(G::row);
    const auto jj = frame.span(G::column);
    const auto h = frame.span(G::hard);
    const auto soft = frame.span(G::soft);
    int r = 0;
    for (int cell = 0; cell < copies; ++cell)
    {
        pos = first;
        for (int atom = 0; atom < atoms; ++atom)
        {
            const int kind = integer() - 1;
            const int n = counts.at(kind);
            const int index = cell * atoms + atom;
            tags[index] = index + 1;
            numbers[index] = kinds.at(kind).atomic_number;
            pos += 8;
            const int pairs = n * (n + 1) / 2;
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j <= i; ++j, ++r)
                {
                    owner[r] = tags[index];
                    ii[r] = i;
                    jj[r] = j;
                    h[r] = next();
                    soft[r] = data.at(pos + pairs - 1);
                }
            }
            pos += pairs;
        }
    }
    double energy = 0;
    const auto call = [&] { energy = method.calc_energy(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("energy_ha", energy, "Ha");
    s.check_oracle("energy_per_cell", energy / copies, reference, 1e-5, 0, "Ha",
                   "CP2K 2026.2 GAPW local Eh per 64 waters");
}
} // namespace
