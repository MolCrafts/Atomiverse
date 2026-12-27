/// @file cpu/gpw/internal/periodic_d2.cpp
/// @brief CP2K v2026.2 qs_dispersion_d2.F, calculate_dispersion_d2_pairpot.
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"

#include <algorithm>
#include <limits>

#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/planewave/internal/periodic_d2.h"

namespace ATV::cpu::gpw::internal {

D2Geometry::D2Geometry(const Frame& frame, double cutoff_bohr, double epsilon)
    : lengths(frame.box.to_cartesian({1, 1, 1})), positions(frame.nlocal()) {
    // Fractional round trips and converting endpoints separately can move
    // an exact cutoff pair outside the sphere. Convert only displacements.
    for (int i = 0; i < frame.nlocal(); ++i) {
        auto& r = positions[i];
        r = {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i],
             frame.span(kAtom_z)[i]};
        frame.box.wrap_into(r[0], r[1], r[2], nullptr);
    }
    const double cutoff = cutoff_bohr * units::kBohrInAngstrom;
    const double extent =
        std::max({lengths[0], lengths[1], lengths[2], cutoff});
    // Pad only the candidate search and bound the bin count in dilute cells.
    width = std::max(cutoff + 16 * epsilon * extent,
                     extent / std::cbrt(8.0 * frame.nlocal()));

    int bound[3], count = 1;
    for (int a = 0; a < 3; ++a) {
        const double m = std::ceil(cutoff / lengths[a]);
        if (!(m > 0
              && (2 * m + 1) * count < std::numeric_limits<int>::max() / 2))
            throw std::length_error("GPW D2: image bounds exceeded");
        bound[a] = int(m);
        count *= 2 * bound[a] + 1;
    }
    shifts.reserve(count / 2 + 1);
    for (int x = 0; x <= bound[0]; ++x)
        for (int y = x ? -bound[1] : 0; y <= bound[1]; ++y)
            for (int z = x || y ? -bound[2] : 0; z <= bound[2]; ++z)
                shifts.push_back(
                    {x * lengths[0], y * lengths[1], z * lengths[2]});
}

D2Images::D2Images(const Frame& frame, double cutoff)
    : geometry(frame, cutoff, std::numeric_limits<StorageReal>::epsilon()) {
    const int n = frame.nlocal();
    const auto& [lengths, positions, shifts, reach] = geometry;
    // Central rows precede ghosts. Negative translations are obtained
    // by reversing the endpoints of a positive translation.
    for (int s = 0; s < int(shifts.size()); ++s) {
        for (int j = 0; j < n; ++j) {
            const auto p = positions[j] + shifts[s];
            double gap2 = 0;
            for (int a = 0; a < 3; ++a) {
                const double gap = p[a] - std::clamp(p[a], 0., lengths[a]);
                gap2 += gap * gap;
            }
            if (gap2 <= reach * reach)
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
    md::CellList cells(reach, 0);
    cells.init(images, reach);
    cells.build(images);
    list = cells.build_full(images);
}

void validate_d2(const pw::internal::DispersionTerm& term) {
    // Finite atomic units can still overflow the electronic Frame.
    const auto finite_ev = [](double x) {
        return std::isfinite(x * units::kHartreeInEv);
    };
    const auto finite_force = [](const auto& row) {
        return std::all_of(row.begin(), row.end(), [](double x) {
            return std::isfinite(
                AccReal(x * units::kHartreePerBohrInEvPerAngstrom));
        });
    };
    if (!finite_ev(term.energy_ha)
        || !std::all_of(term.virial_ha.begin(), term.virial_ha.end(), finite_ev)
        || !std::all_of(term.forces_ha_bohr.begin(), term.forces_ha_bohr.end(),
                        finite_force))
        throw std::runtime_error("GPW D2: nonfinite energy, force or virial");
}

pw::internal::DispersionTerm periodic_d2(const Frame& frame,
                                         const ATV::pw::D2& model) {
    const int n = frame.nlocal();
    const pw::internal::D2Species tables(frame, model);
    pw::internal::DispersionTerm term;
    term.forces_ha_bohr.resize(n);
    if (!model.scale || model.cutoff_bohr <= 0.001)
        return term;

    const D2Images images(frame, model.cutoff_bohr);
    const auto& positions = images.geometry.positions;
    const auto& shifts = images.geometry.shifts;
    const auto& rows = images.rows;
    const auto& list = images.list;
    const double cutoff2 = model.cutoff_bohr * model.cutoff_bohr;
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
            const auto d = ((positions[j] - positions[i]) + shifts[s])
                           * units::kAngstromInBohr;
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
    validate_d2(term);
    return term;
}
} // namespace ATV::cpu::gpw::internal
