/// @file cpu/record/pressure_series_recorder.cpp
/// @brief Sample the reduced MD tensors after end-of-step deformation.

#include "atomiverse/cpu/record/pressure_series_recorder.h"

#include <cmath>
#include <spdlog/fmt/fmt.h>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/record/pressure_series.h"

namespace ATV::cpu::md
{

PressureSeries::PressureSeries(std::string path, int every, double epsilon_ev, int direction)
    : path_(std::move(path)), every_(every), epsilon_ev_(epsilon_ev), direction_(direction)
{
    if (path_.empty())
        throw std::invalid_argument("PressureSeries: path is empty");
    if (every_ < 1)
        throw std::invalid_argument("PressureSeries: every must be >= 1");
    if (!(epsilon_ev_ > 0) || !std::isfinite(epsilon_ev_))
        throw std::invalid_argument("PressureSeries: epsilon must be finite and positive");
    if (direction_ < 0 || direction_ > 5)
        throw std::invalid_argument("PressureSeries: direction must be 0..5");
}

std::array<double, 9> PressureSeries::cell_(const cpu::Frame& frame) const
{
    const auto& h = frame.box.cell();
    std::array<double, 9> cell{};
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            const double value = h(i, j) * length_scale_;
            if (!std::isfinite(value) || (i > j && value != 0) || (i == j && value <= 0))
            {
                throw std::invalid_argument(
                    "PressureSeries: supply a finite upper-triangular cell with positive edges");
            }
            cell[3 * i + j] = value;
        }
    }
    return cell;
}

void PressureSeries::build(const cpu::BuildContext& ctx)
{
    if (ctx.runtime.mpi_size == 1 && ctx.frame.nlocal() == 0)
        throw std::invalid_argument("PressureSeries: frame has no atoms");
    if (ctx.runtime.mpi_rank != 0)
        return;
    const auto& run = ctx.runtime.units;
    length_scale_ = energy_scale_ = 1;
    if (run.style != units::Style::lj || run.reference())
    {
        constexpr auto metal = units::PhysicalUnits::from_style(units::Style::metal);
        length_scale_ = units::convert(1., run.physical().length(), metal.length());
        energy_scale_ = units::convert(1., run.physical().energy(), metal.energy());
    }
    reference_ = cell_(ctx.frame);
    last_step_.reset();
    file_.open(path_);
    if (!file_)
        throw std::runtime_error("PressureSeries: cannot open " + path_);
    file_ << kPressureSeriesHeader << "# units_style=" << run.name();
    if (const auto& ref = run.reference())
    {
        file_ << fmt::format(" units_lj_identity={:?} units_lj_mass_kg={} units_lj_length_m={} units_lj_energy_j={}",
                             ref->identity, ref->mass_kg, ref->length_m, ref->energy_j);
    }
    file_ << '\n';
    if (!file_.flush())
        throw std::runtime_error("PressureSeries: cannot write header to " + path_);
}

void PressureSeries::setup_output(const cpu::LaunchContext& ctx)
{
    if (ctx.step % every_ == 0 && ctx.step != last_step_)
        write_(ctx, ctx.step);
}

void PressureSeries::launch(const cpu::LaunchContext& ctx)
{
    // The runtime gates the zero-based iteration at every - 1.
    write_(ctx, cpu::loop_output_step(ctx));
}

void PressureSeries::write_(const cpu::LaunchContext& ctx, BigInt step)
{
    if (ctx.runtime.mpi_rank != 0)
        return;
    const auto& frame = ctx.frame;
    const auto cell = cell_(frame);
    auto stress = frame.meta.get(kStress);
    auto kinetic = frame.meta.get(kStressKinetic);
    for (int i = 0; i < 6; ++i)
    {
        stress[i] *= energy_scale_;
        kinetic[i] *= energy_scale_;
    }
    PressureSeriesRow row;
    std::string error;
    if (!pressure_series_row(stress.data(), kinetic.data(), cell.data(), reference_.data(), direction_, epsilon_ev_,
                             step, row, error))
        throw std::runtime_error(error);
    write_pressure_series_row(file_, row);
    if (!file_.flush())
        throw std::runtime_error("PressureSeries: cannot write row to " + path_);
    last_step_ = step;
}

void PressureSeries::destroy(const cpu::DestroyContext& /*ctx*/)
{
    if (file_.is_open())
    {
        file_.close();
        if (!file_)
            ATV_ERROR("PressureSeries: closing '{}' failed", path_);
    }
}

} // namespace ATV::cpu::md
