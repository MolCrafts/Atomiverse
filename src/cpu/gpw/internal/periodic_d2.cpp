/// @file cpu/gpw/internal/periodic_d2.cpp
/// @brief CP2K v2026.2 qs_dispersion_d2.F, calculate_dispersion_d2_pairpot.
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"

#include <algorithm>
#include <limits>

#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"

namespace ATV::cpu::gpw::internal {

pw::internal::DispersionTerm periodic_d2(const Frame& frame,
                                         const ATV::pw::D2& model) {
    const int n = frame.nlocal();
    const pw::internal::D2Species tables(frame, model);
    pw::internal::DispersionTerm term;
    term.forces_ha_bohr.resize(n);
    if (!model.scale || model.cutoff_bohr <= 0.001)
        return term;

    const pw::internal::DispersionGeometry geometry(frame, model.cutoff_bohr,
                                                    0);
    const auto& positions = geometry.positions;
    const auto& shifts = geometry.shifts;
    const double cutoff2 = model.cutoff_bohr * model.cutoff_bohr;
    const Vec3 lengths =
        frame.box.to_cartesian({1, 1, 1}) * units::kAngstromInBohr;

    // Only positive translations: the negative partner is the same
    // interaction with endpoints reversed. Keep just the halo that can
    // reach the primary cell. Rows retain the exact translation for the
    // double-precision distance test even with reduced Frame storage.
    struct Image {
        int atom;
        int shift;
    };
    std::vector<Image> rows;
    for (int s = int(shifts.size() / 2); s < int(shifts.size()); ++s) {
        for (int j = 0; j < n; ++j) {
            const auto p = positions[j] + shifts[s];
            double gap2 = 0;
            for (int a = 0; a < 3; ++a) {
                const double gap = p[a] - std::clamp(p[a], 0., lengths[a]);
                gap2 += gap * gap;
            }
            if (gap2 <= cutoff2)
                rows.push_back({j, s});
        }
    }
    if (rows.size() > std::numeric_limits<int>::max())
        throw std::length_error("GPW D2: too many image rows");
    Frame images(n);
    images.box = Box::orthorhombic(lengths[0], lengths[1], lengths[2]);
    images.grow(int(rows.size()));
    images.set_nghost(int(rows.size()) - n);
    auto x = images.span(kAtom_x);
    auto y = images.span(kAtom_y);
    auto z = images.span(kAtom_z);
    for (int k = 0; k < int(rows.size()); ++k) {
        const auto [j, s] = rows[k];
        const auto p = positions[j] + shifts[s];
        x[k] = p[0];
        y[k] = p[1];
        z[k] = p[2];
    }
    // CellList uses a strict cutoff. Pad the search for storage rounding
    // and bound the bin count in dilute cells with very short cutoffs.
    const double extent =
        std::max({lengths[0], lengths[1], lengths[2], model.cutoff_bohr});
    const double reach = std::max(
        model.cutoff_bohr
            + 16 * std::numeric_limits<StorageReal>::epsilon() * extent,
        extent / std::cbrt(8.0 * n));
    md::CellList cells(reach, 0);
    cells.init(images, reach);
    cells.build(images);
    const auto list = cells.build_full(images);
    constexpr int row[] = {0, 1, 2, 0, 0, 1}, col[] = {0, 1, 2, 1, 2, 2};
    // Every atom of one species has the same self shell. Evaluate it
    // at one representative and multiply the energy and virial only.
    std::vector<int> representative(tables.count), population(tables.count);
    for (int i = 0; i < n; ++i) {
        representative[tables.species[i]] = i;
        ++population[tables.species[i]];
    }
    for (int i = 0; i < n; ++i) {
        Vec3 force{};
        const auto* pairs =
            tables.pairs.data() + tables.species[i] * tables.count;
        for (int k = 0; k < list.numneigh[i]; ++k) {
            const int index = list.neighbors[list.firstneigh[i] + k];
            if (index <= i)
                continue; // central cell only
            const auto [j, s] = rows[index];
            if (i == j && representative[tables.species[i]] != i)
                continue;
            const auto d = (positions[j] - positions[i]) + shifts[s];
            const double r2 = d.norm_squared();
            if (r2 <= 1e-6 || r2 > cutoff2)
                continue;
            const auto kernel =
                ATV::pw::internal::d2::pair(pairs[tables.species[j]], r2);
            const int weight = i == j ? population[tables.species[i]] : 1;
            term.energy_ha += weight * kernel.energy;
            const auto f = d * (2.0 * weight * kernel.derivative);
            if (i != j)
                for (int a = 0; a < 3; ++a) {
                    force[a] += f[a];
                    term.forces_ha_bohr[j][a] -= f[a];
                }
            for (int a = 0; a < 6; ++a)
                term.virial_ha[a] -= f[row[a]] * d[col[a]];
        }
        for (int a = 0; a < 3; ++a)
            term.forces_ha_bohr[i][a] += force[a];
    }
    return term;
}
} // namespace ATV::cpu::gpw::internal
