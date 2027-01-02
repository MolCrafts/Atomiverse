#pragma once

#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/observe/density.h"
#include "atomiverse/cpu/record/cube.h"
#include "atomiverse/cpu/scf/mean_field_method.h"
#include "molpy_frame_bridge.h"
#include "owned_buffer.h"
#include "scf_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <nanobind/stl/filesystem.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ATV::python
{

// The cube atom block must describe the sampled geometry even after the
// caller moves the atoms, runs another solve or releases the original Frame.
struct MolecularDensity
{
    cpu::Frame geometry;
    cpu::DensityGrid grid;
};

inline std::array<int, 3> density_dimensions(const auto& shape)
{
    if (shape.size() != 3)
        throw std::invalid_argument("density shape must be (nx, ny, nz)");
    std::array<int, 3> dims{};
    std::size_t count = 1;
    for (std::size_t d = 0; d < dims.size(); ++d)
    {
        const auto extent = shape[d];
        if (extent <= 0 || !std::in_range<int>(extent) || count > std::vector<double>().max_size() / extent)
            throw std::invalid_argument("invalid density dimensions: supply three positive sizes that fit in memory");
        dims[d] = static_cast<int>(extent);
        count *= extent;
    }
    return dims;
}

inline MolecularDensity sample_density(const nb::object& frame, const cpu::scf::MeanFieldOutputs& outputs,
                                       const std::vector<int>& shape, double padding)
{
    const auto [nx, ny, nz] = density_dimensions(shape);
    if (padding < 0 || !std::isfinite(2 * padding))
        throw std::invalid_argument("density_grid: supply nonnegative padding with finite extents in Angstrom");
    auto work = cpu::from_molpy(*borrow_molpy_frame(frame), "electronic");
    const cpu::internal::OpenPositions open(work);
    const cpu::scf::AtomList atoms(work);
    const cpu::scf::ShellList raw(atoms, cpu::scf::BasisSet::STO3G);
    if (!std::ranges::equal(*outputs.shells, raw.shells, same_molecular_shell))
        throw std::invalid_argument("density_grid: use the geometry, species and atom order of the converged solve");

    auto density = outputs.result->density_total();
    if (density.shape(0) != raw.shells.size() || density.shape(1) != raw.shells.size())
        throw std::invalid_argument("density_grid: expected a Cartesian STO-3G density");
    // UHF normalizes each contraction. Express P in the sampler's raw
    // STO-3G convention, scaling both AO indices by the contraction ratio.
    for (std::size_t i = 0; i < raw.shells.size(); ++i)
    {
        const double scale = (*outputs.shells)[i].coeff[0] / raw.shells[i].coeff[0];
        if (scale != 1.0)
        {
            for (std::size_t j = 0; j < raw.shells.size(); ++j)
            {
                density(i, j) *= scale;
                density(j, i) *= scale;
            }
        }
    }

    const auto positions = [&work](const auto& key) {
        const auto* data = work.span(key).data();
        return std::vector<double>(data, data + work.nlocal());
    };
    nb::gil_scoped_release release;
    return {work, cpu::eval_density_grid(atoms.basis_z, positions(kAtom_x), positions(kAtom_y), positions(kAtom_z),
                                         density.data(), raw.n_basis, nx, ny, nz, padding)};
}

inline void bind_density_grid(nb::module_& m)
{
    using Grid = MolecularDensity;
    using Array = nb::ndarray<nb::numpy, double, nb::ndim<3>>;
    nb::class_<Grid>(m, "DensityGrid", "Independent molecular density and geometry from one converged solve.")
        .def_prop_ro(
            "origin", [](const Grid& g) { return nb::make_tuple(g.grid.ox, g.grid.oy, g.grid.oz); },
            "Lower corner (x, y, z) in Å.")
        .def_prop_ro(
            "lengths", [](const Grid& g) { return nb::make_tuple(g.grid.lx, g.grid.ly, g.grid.lz); },
            "Box extents in Å. Divide by rho.shape to get the sample spacing.")
        .def_prop_ro(
            "rho",
            [](const Grid& g) {
                const auto& grid = g.grid;
                return to_owned_array<Array, double>(grid.rho, {static_cast<std::size_t>(grid.nx),
                                                                static_cast<std::size_t>(grid.ny),
                                                                static_cast<std::size_t>(grid.nz)});
            },
            nb::rv_policy::move, "Spin-summed density in e/Bohr³ as an independent C-order (nx, ny, nz) float64 array.")
        .def(
            "write_cube",
            [](const Grid& g, const std::filesystem::path& path) {
                nb::gil_scoped_release release;
                cpu::recorder::write_cube(path.string(), "Electron density from Atomiverse SCF", "rho in e/Bohr^3",
                                          g.geometry, g.grid);
            },
            nb::arg("path"), "Write the original samples and nuclei to a cube file. Header coordinates are in Bohr.");
}

} // namespace ATV::python
