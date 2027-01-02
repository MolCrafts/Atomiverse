/// @file src/cuda/semiempirical/semiempirical.cu
/// @brief Standalone Frame entries and result units of cuda::Semiempirical.
#include "atomiverse/cuda/component/semiempirical.cuh"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "result_units.cuh"

namespace ATV::cuda
{

void Semiempirical::clear_results_()
{
    energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    charges_.clear();
}

void Semiempirical::accept_results_(const BuildContext& ctx)
{
    energy_scale_ = semiempirical::internal::energy_per_ev(ctx.runtime);
}

ATV::electronic::EnergyResult Semiempirical::result_() const
{
    return {energy_ * units::kEvInHartree, true, scc_iterations_};
}

ATV::electronic::EnergyResult Semiempirical::calc_energy(cpu::Frame& frame)
{
    evaluate_alone_(frame, false);
    return result_();
}

ATV::electronic::EnergyResult Semiempirical::calc_energy(const cpu::Frame& frame)
{
    cpu::Frame scratch(frame);
    return calc_energy(scratch);
}

void Semiempirical::calc_forces(cpu::Frame& frame) { evaluate_alone_(frame, true); }

void Semiempirical::register_standalone_neighbors(Evaluate& pass, cpu::Frame& frame)
{
    const auto* consumer = as_neighbor_consumer();
    if (!consumer)
        return;

    const auto run = units::for_frame(pass.units(), frame);
    // Short-range tables declare their reach. Molecular methods need every partner.
    if (const double cutoff = consumer->neighbor_cutoff(); cutoff > 0)
    {
        pass.set_neighbor(NeighborList{run.length_from_angstrom(cutoff)});
        return;
    }
    if (frame.nlocal() <= 0)
        return;

    // The unwrapped bounding diagonal covers every molecular pair. Pad
    // the strict cutoff in the driver's length unit, independent of the skin.
    cpu::internal::OpenPositions positions(frame);
    double diameter = 0.;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto* column = frame.span(key).data();
        const auto [lo, hi] = std::minmax_element(column, column + frame.nlocal());
        diameter = std::hypot(diameter, static_cast<double>(*hi) - *lo);
    }
    if (!frame.box.is_orthorhombic())
    {
        // Rounding each fractional component into [-1/2, 1/2] can lengthen a
        // displacement in a skew cell. The centered bounds are symmetric.
        const auto bounds = frame.box.cartesian_bounds({-0.5, -0.5, -0.5}, {0.5, 0.5, 0.5});
        diameter = std::max<double>(diameter, bounds.second.norm());
    }
    const double padding = run.length_from_angstrom(.01);
    const double cutoff = diameter * 1.001 + padding;
    NeighborList list{cutoff, padding};
    list.set_rebuild_on_request(true);
    pass.set_neighbor(std::move(list));
}

void Semiempirical::evaluate_alone_(cpu::Frame& frame, bool forces)
{
    clear_results_();
    const std::string profile{units::has_frame_units(frame) ? units::frame_profile(frame) : "metal"};
    const bool converted = profile != "metal";
    const auto reference = converted ? units::reduced_reference(frame) : std::optional<units::ReducedReference>{};
    // Evaluate can report a failed solve after it has written to its Frame.
    auto work = converted ? units::convert(frame, "metal") : frame;
    standalone_forces_.assign(forces ? 3 * frame.nlocal() : 0, std::numeric_limits<double>::quiet_NaN());
    try
    {
        Evaluate eval(forces, false);
        eval.set_units("metal");
        register_standalone_neighbors(eval, work);
        eval.on(ATV::evaluate::Phase::evaluate).add_ref(*this);
        eval.build();
        eval.run(work);
    }
    catch (...)
    {
        clear_results_();
        standalone_forces_.clear();
        throw;
    }
    const auto columns = {kAtom_fx, kAtom_fy, kAtom_fz};
    if (forces)
    {
        int axis = 0;
        for (auto key : columns)
        {
            for (int i = 0; i < frame.nlocal(); ++i)
                work.span(key)[i] = standalone_forces_[3 * i + axis];
            ++axis;
        }
    }
    standalone_forces_.clear();
    if (converted)
    {
        work = units::convert(std::move(work), profile, reference);
        energy_scale_ = semiempirical::internal::energy_per_ev(frame);
    }
    frame.meta.get(kEnergy) = last_energy();
    frame.meta.get(kEnergyElectronic) = last_energy();
    std::ranges::copy(charges_, frame.span(kAtom_charge).data());
    if (forces)
    {
        for (auto key : columns)
            std::copy_n(work.span(key).data(), frame.nlocal(), frame.span(key).data());
    }
}

} // namespace ATV::cuda
