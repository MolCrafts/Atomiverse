#include "atomiverse/cpu/observe/internal/hirshfeld.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/units/frame.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <omp.h>
#include <stdexcept>

namespace ATV::cpu {
internal::HirshfeldGrid::HirshfeldGrid(const Frame& frame, const DensityGrid& g,
                                       std::span<const double> beta) {
    auto& [origin, step, volume, ny, nz] = geometry;
    ny = g.ny;
    nz = g.nz;
    const int dims[] = {g.nx, g.ny, g.nz};
    const double start[] = {g.ox, g.oy, g.oz};
    const double length[] = {g.lx, g.ly, g.lz};
    std::size_t count = 1;
    for (int d = 0; d < 3; ++d) {
        if (dims[d] <= 0 || count > g.rho.size() / dims[d])
            throw std::invalid_argument(
                "hirshfeld: invalid density dimensions");
        count *= dims[d];
        origin[d] = start[d] * units::kAngstromInBohr;
        step[d] = (length[d] / dims[d]) * units::kAngstromInBohr;
        if (!(step[d] > 0) || !std::isfinite(origin[d] + step[d] * dims[d]))
            throw std::invalid_argument(
                "hirshfeld: invalid density grid bounds");
    }
    volume = step[0] * step[1] * step[2];
    if (count != g.rho.size() || !(volume > 0) || !std::isfinite(volume))
        throw std::invalid_argument(
            "hirshfeld: inconsistent grid size or voxel volume");

    if (!frame.has("atoms", kAtom_atomic_number.key))
        throw std::invalid_argument(
            "hirshfeld: supply atoms with kAtom_atomic_number");
    const auto native = units::PhysicalUnits::from_style("electronic");
    const auto source =
        units::has_frame_units(frame)
            ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                               units::reduced_reference(frame))
            : native;
    const units::Conversion to_angstrom(source.length(), native.length());
    charge = units::Conversion(native.charge(), source.charge());
    const auto x = frame.span(kAtom_x), y = frame.span(kAtom_y),
               z = frame.span(kAtom_z);
    const auto species = frame.span(kAtom_atomic_number);
    if (frame.nlocal() <= 0 || frame.nlocal() > frame.block("atoms").rows()
        || x.cols() != 1 || y.cols() != 1 || z.cols() != 1
        || species.cols() != 1)
        throw std::invalid_argument("hirshfeld: expected one position and "
                                    "atomic number per local atom");
    atoms.reserve(frame.nlocal());
    for (int i = 0; i < frame.nlocal(); ++i) {
        const int Z = species[i];
        if (Z < 1 || Z > 118 || static_cast<std::size_t>(Z) >= beta.size()
            || !(beta[Z] > 0) || !std::isfinite(beta[Z]))
            throw std::invalid_argument("hirshfeld: supply a positive finite "
                                        "beta for each atomic number");
        const double pos[] = {to_angstrom(x[i]) * units::kAngstromInBohr,
                              to_angstrom(y[i]) * units::kAngstromInBohr,
                              to_angstrom(z[i]) * units::kAngstromInBohr};
        // Bound the exponent at the farthest corner before parallel evaluation.
        double r2 = 0;
        for (int d = 0; d < 3; ++d) {
            const double end = origin[d] + step[d] * (dims[d] - 1);
            const double delta =
                std::max(std::abs(origin[d] - pos[d]), std::abs(end - pos[d]));
            r2 += delta * delta;
        }
        if (!std::isfinite(beta[Z] * r2))
            throw std::invalid_argument(
                "hirshfeld: nonfinite position or Gaussian exponent overflow");
        atoms.push_back(
            {pos[0], pos[1], pos[2], beta[Z],
             std::log(Z)
                 + 1.5 * (std::log(beta[Z]) - std::log(std::numbers::pi)),
             Z});
    }
}

void internal::HirshfeldGrid::validate_result(bool invalid_density,
                                              std::span<const double> charges) {
    if (invalid_density)
        throw std::invalid_argument(
            "hirshfeld: supply finite nonnegative electron density");
    for (double q : charges)
        if (!std::isfinite(q))
            throw std::overflow_error("hirshfeld: nonfinite charge");
}

std::vector<double> hirshfeld_charge(const Frame& frame, const DensityGrid& g,
                                     std::span<const double> beta) {
    const internal::HirshfeldGrid grid(frame, g, beta);
    const auto& atoms = grid.atoms;
    // Plain names: Apple clang cannot capture a structured binding in OpenMP.
    const auto& origin = grid.geometry.origin;
    const auto& step = grid.geometry.step;
    const double volume = grid.geometry.volume;
    const int ny = grid.geometry.ny, nz = grid.geometry.nz;
    const auto n = atoms.size();
    const auto rows = g.rho.size() / nz;
    const int workers =
        static_cast<int>(std::min<std::size_t>(rows, omp_get_max_threads()));
    std::vector<std::vector<double>> sums(workers, std::vector<double>(n));
    bool invalid = false;
#pragma omp parallel num_threads(workers) reduction(|| : invalid)
    {
        auto& local = sums[omp_get_thread_num()];
        std::vector<double> xy(n), weights(n);
#pragma omp for schedule(static)
        for (std::size_t row = 0; row < rows; ++row) {
            const double x = origin[0] + (row / ny) * step[0];
            const double y = origin[1] + (row % ny) * step[1];
            for (std::size_t a = 0; a < n; ++a) {
                const auto& atom = atoms[a];
                const double dx = x - atom.x, dy = y - atom.y;
                xy[a] = atom.log_norm - atom.beta * (dx * dx + dy * dy);
            }
            for (int k = 0; k < nz; ++k) {
                const double rho = g.rho[row * nz + k];
                if (rho == 0)
                    continue;
                if (!std::isfinite(rho) || rho < 0) {
                    invalid = true;
                    continue;
                }
                const double z = origin[2] + k * step[2];
                double peak = -std::numeric_limits<double>::infinity();
                for (std::size_t a = 0; a < n; ++a) {
                    const double dz = z - atoms[a].z;
                    weights[a] = xy[a] - atoms[a].beta * (dz * dz);
                    peak = std::max(peak, weights[a]);
                }
                double denominator = 0;
                for (double& w : weights) {
                    w = std::exp(w - peak);
                    denominator += w;
                }
                const double scale = rho * volume / denominator;
                for (std::size_t a = 0; a < n; ++a)
                    local[a] += weights[a] * scale;
            }
        }
    }
    std::vector<double> q(n);
    for (std::size_t a = 0; a < n; ++a) {
        double population = 0;
        for (const auto& local : sums)
            population += local[a];
        q[a] = grid.charge(atoms[a].nuclear_charge - population);
    }
    internal::HirshfeldGrid::validate_result(invalid, q);
    return q;
}
} // namespace ATV::cpu
