/// @file cpu/record/cube.cpp
/// @brief Gaussian cube-format I/O.

#include "atomiverse/cpu/record/cube.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/observe/density.h"
#include "atomiverse/cpu/units/frame.h"
#include "cube_grid.h"

namespace ATV::cpu::recorder
{

long CubeGrid::n_points() const
{
    const auto points = internal::sample_count(dims);
    if (!std::in_range<long>(points))
        throw std::invalid_argument("cube grid: sample count exceeds the index range");
    return static_cast<long>(points);
}

CubeGrid bounding_box_grid(const std::vector<scf::native::Shell>& shells, double padding, double spacing)
{
    if (shells.empty())
        throw std::runtime_error("bounding_box_grid: empty shell list");
    if (!std::isfinite(spacing) || spacing <= 0.0)
        throw std::invalid_argument("bounding_box_grid: supply finite positive spacing");
    if (!std::isfinite(padding))
        throw std::invalid_argument("bounding_box_grid: supply finite padding");

    internal::validate_centers(shells);
    CubeGrid grid{};
    for (int d = 0; d < 3; ++d)
    {
        const auto [lo, hi] = std::ranges::minmax_element(shells, {}, [d](const auto& s) { return s.center[d]; });
        grid.origin[d] = lo->center[d] - padding;
        const double extent = (hi->center[d] - lo->center[d]) + 2 * padding;
        const double intervals = std::ceil(extent / spacing);
        if (!std::isfinite(intervals) || intervals >= std::numeric_limits<int>::max())
            throw std::invalid_argument("bounding_box_grid: reduce the bounds or increase the spacing");
        grid.dims[d] = static_cast<int>(std::max(1.0, intervals)) + 1;
        grid.spacing[d] = spacing;
    }
    internal::checked_points(grid);
    return grid;
}

void write_cube(const std::string& filename, const std::string& title1, const std::string& title2, const Frame& frame,
                const CubeGrid& grid, const std::vector<double>& values)
{
    if (values.size() != internal::checked_points(grid))
        throw std::invalid_argument("write_cube: values.size() != grid.n_points()");
    for (double value : values)
    {
        if (!std::isfinite(value))
            throw std::invalid_argument("write_cube: supply finite samples");
    }

    // Resolve every header field before opening the destination for replacement.
    const int natm = frame.nlocal();
    const StorageReal* px = frame.span(kAtom_x);
    const StorageReal* py = frame.span(kAtom_y);
    const StorageReal* pz = frame.span(kAtom_z);
    const LocalInt* type = frame.span(kAtom_atomic_number);
    const auto profile =
        units::has_frame_units(frame)
            ? units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame))
            : units::PhysicalUnits::from_style("electronic");
    const units::Conversion length(profile.length(),
                                   units::Unit{units::length_dimension, 1.e-10 * units::kBohrInAngstrom, 0});
    for (int i = 0; i < natm; ++i)
    {
        if (!std::isfinite(length(px[i])) || !std::isfinite(length(py[i])) || !std::isfinite(length(pz[i])))
            throw std::invalid_argument("write_cube: supply finite atom coordinates in Bohr");
    }

    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(filename.c_str(), "w"), &std::fclose);
    if (!file)
        throw std::runtime_error("write_cube: cannot open " + filename);
    std::FILE* fp = file.get();

    std::fprintf(fp, "%s\n", title1.c_str());
    std::fprintf(fp, "%s\n", title2.c_str());

    // Header: n_atoms, origin[3].  Negative n_atoms flags "no additional scalar
    // field header"; positive is the standard cube convention used by most
    // visualizers.
    std::fprintf(fp, "%5d %24.16e %24.16e %24.16e\n", natm, grid.origin[0], grid.origin[1], grid.origin[2]);
    // Grid axes: N, dx, dy, dz per line (diagonal axes in our convention).
    std::fprintf(fp, "%5d %24.16e %24.16e %24.16e\n", grid.dims[0], grid.spacing[0], 0.0, 0.0);
    std::fprintf(fp, "%5d %24.16e %24.16e %24.16e\n", grid.dims[1], 0.0, grid.spacing[1], 0.0);
    std::fprintf(fp, "%5d %24.16e %24.16e %24.16e\n", grid.dims[2], 0.0, 0.0, grid.spacing[2]);

    // Atom block: Z, charge (placeholder = Z), x, y, z (Bohr).
    for (int i = 0; i < natm; ++i)
    {
        const int Z = static_cast<int>(type[i]);
        const double xb = length(static_cast<double>(px[i]));
        const double yb = length(static_cast<double>(py[i]));
        const double zb = length(static_cast<double>(pz[i]));
        std::fprintf(fp, "%5d %12.6f %24.16e %24.16e %24.16e\n", Z, static_cast<double>(Z), xb, yb, zb);
    }

    // Values: iz is the fastest-running axis. Format: 6 values per line,
    // scientific notation.
    const int nx = grid.dims[0];
    const int ny = grid.dims[1];
    const int nz = grid.dims[2];
    for (int ix = 0; ix < nx; ++ix)
    {
        for (int iy = 0; iy < ny; ++iy)
        {
            int col = 0;
            for (int iz = 0; iz < nz; ++iz)
            {
                long idx = (static_cast<long>(ix) * ny + iy) * nz + iz;
                std::fprintf(fp, " %12.5e", values[idx]);
                ++col;
                if (col == 6)
                {
                    std::fputc('\n', fp);
                    col = 0;
                }
            }
            if (col != 0)
                std::fputc('\n', fp);
        }
    }
    const bool failed = std::ferror(fp) != 0;
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the last write error is only known from an explicit close.
    const int close_status = std::fclose(file.release());
    if (failed || close_status != 0)
        throw std::runtime_error("write_cube: could not finish " + filename);
}

void write_cube(const std::string& filename, const std::string& title1, const std::string& title2, const Frame& frame,
                const DensityGrid& density)
{
    const int dims[] = {density.nx, density.ny, density.nz};
    const double origins[] = {density.ox, density.oy, density.oz};
    const double extents[] = {density.lx, density.ly, density.lz};
    CubeGrid grid{};
    for (int d = 0; d < 3; ++d)
    {
        if (dims[d] <= 0 || !std::isfinite(extents[d]) || extents[d] <= 0.0)
            throw std::invalid_argument("write_cube: invalid DensityGrid geometry");
        grid.dims[d] = dims[d];
        grid.origin[d] = origins[d] * units::kAngstromInBohr;
        // eval_density_grid samples [origin, origin + extent), so the spacing
        // is extent / N; N - 1 would move every non-origin sample.
        grid.spacing[d] = extents[d] / dims[d] * units::kAngstromInBohr;
    }
    write_cube(filename, title1, title2, frame, grid, density.rho);
}

} // namespace ATV::cpu::recorder
