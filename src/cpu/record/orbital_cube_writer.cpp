/// @file cpu/record/orbital_cube_writer.cpp
/// @brief Molecular-orbital cube writer implementation.

#include "atomiverse/cpu/record/orbital_cube_writer.h"
#include "cube_grid.h"

#include <algorithm>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/basis_eval.h"
#include "cube_basis.h"

namespace ATV::cpu::recorder
{

OrbitalCubeWriter::OrbitalCubeWriter(scf::MeanFieldOutputs handle, std::string filename, int mo_index, OrbitalSpin spin,
                                     double padding, double spacing, int stride)
    : handle_(std::move(handle)), filename_(std::move(filename)), mo_index_(mo_index), spin_(spin), auto_grid_(true),
      padding_(padding), spacing_(spacing), stride_(stride < 1 ? 1 : stride)
{
    if (!handle_.result || !handle_.shells || !handle_.ready)
        throw std::invalid_argument("OrbitalCubeWriter: null MeanFieldOutputs");
}

OrbitalCubeWriter::OrbitalCubeWriter(scf::MeanFieldOutputs handle, std::string filename, int mo_index, OrbitalSpin spin,
                                     CubeGrid grid, int stride)
    : handle_(std::move(handle)), filename_(std::move(filename)), mo_index_(mo_index), spin_(spin), auto_grid_(false),
      grid_(grid), padding_(0), spacing_(0), stride_(stride < 1 ? 1 : stride)
{
    if (!handle_.result || !handle_.shells || !handle_.ready)
        throw std::invalid_argument("OrbitalCubeWriter: null MeanFieldOutputs");
    internal::checked_points(grid_);
}

// Step = completed iterations: setup writes the initial state (step 0),
// iteration s writes step s + 1 when on stride, an early stop writes the final
// state, and no step is written twice — so the file left behind is the final
// state's.

void OrbitalCubeWriter::setup_output(const cpu::LaunchContext& ctx)
{
    if ((ctx.step % stride_) != 0)
        return;
    write_(ctx, ctx.step);
}

void OrbitalCubeWriter::launch(const cpu::LaunchContext& ctx)
{
    const BigInt step = loop_output_step(ctx);
    if ((step % stride_) != 0)
        return;
    write_(ctx, step);
}

void OrbitalCubeWriter::final_output(const cpu::LaunchContext& ctx) { write_(ctx, ctx.step); }

void OrbitalCubeWriter::write_(const cpu::LaunchContext& ctx, BigInt step)
{
    if (step == last_step_)
        return;
    if (ctx.runtime.mpi_rank != 0)
        return;
    if (!*handle_.ready)
        return;

    const auto& shells = *handle_.shells;
    if (!auto_grid_)
        internal::validate_centers(shells);
    const scf::SlaterDeterminant& det = *handle_.result;
    const int n_basis = static_cast<int>(shells.size());

    const auto& C = det.coefficients(spin_ == OrbitalSpin::Alpha ? scf::SlaterDeterminant::Spin::alpha
                                                                 : scf::SlaterDeterminant::Spin::beta);
    if (C.size() == 0)
        throw std::runtime_error("OrbitalCubeWriter: empty MO matrix for requested spin");
    const int n_mo = static_cast<int>(C.shape()[1]);
    if (mo_index_ < 0 || mo_index_ >= n_mo)
        throw std::runtime_error("OrbitalCubeWriter: mo_index out of range");

    // Select just one MO. Real spinors stack the two spatial components.
    const auto n_ao = C.shape()[0] / (det.generalized() ? 2 : 1);
    const auto* transform = internal::cube_transform(handle_, n_ao);
    const auto offset = det.generalized() && spin_ == OrbitalSpin::Beta ? n_ao : 0;
    scf::RealVector orbital = xt::view(C, xt::range(offset, offset + n_ao), mo_index_);
    if (transform)
        orbital = xt::linalg::dot(*transform, orbital);

    CubeGrid grid = auto_grid_ ? bounding_box_grid(shells, padding_, spacing_) : grid_;

    std::vector<double> values;
    values.resize(static_cast<size_t>(grid.n_points()), 0.0);

    const int nx = grid.dims[0];
    const int ny = grid.dims[1];
    const int nz = grid.dims[2];

    for (int ix = 0; ix < nx; ++ix)
    {
        double rx = grid.origin[0] + ix * grid.spacing[0];
        for (int iy = 0; iy < ny; ++iy)
        {
            double ry = grid.origin[1] + iy * grid.spacing[1];
            for (int iz = 0; iz < nz; ++iz)
            {
                double rz = grid.origin[2] + iz * grid.spacing[2];
                double psi = 0.0;
                for (int mu = 0; mu < n_basis; ++mu)
                    psi += orbital(mu) * scf::eval_basis(shells[mu], rx, ry, rz);
                long idx = (static_cast<long>(ix) * ny + iy) * nz + iz;
                values[idx] = psi;
            }
        }
    }

    // Global phase of an MO is arbitrary. Many viewers (MolVis included)
    // load a single-field cube as channel "density" and draw only the
    // *positive* isosurface by default. If the SCF phase leaves the
    // largest lobe negative, the default surface is empty. Flip so the
    // peak magnitude is positive — still a valid eigenfunction.
    double v_min = values[0];
    double v_max = values[0];
    for (double v : values)
    {
        v_min = std::min(v, v_min);
        v_max = std::max(v, v_max);
    }
    if (-v_min > v_max)
    {
        for (double& v : values)
            v = -v;
    }

    write_cube(filename_, "Molecular orbital from Atomiverse SCF",
               std::string("MO index=") + std::to_string(mo_index_) +
                   " spin=" + (spin_ == OrbitalSpin::Alpha ? "alpha" : "beta"),
               ctx.frame, grid, values);
    last_step_ = step;
    ++n_writes_;
}

} // namespace ATV::cpu::recorder
