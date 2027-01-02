/// @file src/cpu/semiempirical/semiempirical.cpp
/// @brief Standalone Frame entries and result units of cpu::Semiempirical.
#include "atomiverse/cpu/component/semiempirical.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/units/frame.h"
#include "result_units.h"

namespace ATV::cpu
{

namespace semiempirical::internal
{

double energy_per_ev(const Frame& frame)
{
    if (!units::has_frame_units(frame))
        return 1;
    const auto run = units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
    const auto native = units::PhysicalUnits::from_style("electronic");
    return units::convert(1., native.energy(), run.energy());
}

double pressure_per_ev_a3(const Frame& frame)
{
    if (!units::has_frame_units(frame))
        return 1;
    const auto run = units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
    const auto native = units::PhysicalUnits::from_style("electronic");
    return units::convert(1., native.pressure(), run.pressure());
}

} // namespace semiempirical::internal

void Semiempirical::clear_results_()
{
    energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    charges_.clear();
}

void Semiempirical::accept_results_(const Frame& frame)
{
    energy_scale_ = semiempirical::internal::energy_per_ev(frame);
}

ATV::electronic::EnergyResult Semiempirical::result_() const
{
    return {energy_ * units::kEvInHartree, true, scc_iterations_};
}

ATV::electronic::EnergyResult Semiempirical::calc_energy(Frame& frame)
{
    evaluate_alone_(frame, false);
    return result_();
}

ATV::electronic::EnergyResult Semiempirical::calc_energy(const Frame& frame)
{
    Frame scratch(frame);
    return calc_energy(scratch);
}

void Semiempirical::calc_forces(Frame& frame) { evaluate_alone_(frame, true); }

double Semiempirical::molecular_cutoff_(const Frame& frame, const char* method)
{
    double diameter = 0;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto* column = frame.span(key).data();
        if (!std::all_of(column, column + frame.nlocal(), [](double x) { return std::isfinite(x); }))
            throw std::invalid_argument(std::string(method) + " requires finite coordinates");
        auto [lo, hi] = std::minmax_element(column, column + frame.nlocal());
        diameter = std::hypot(diameter, *hi - *lo);
    }
    if (!std::isfinite(diameter))
        throw std::invalid_argument(std::string(method) + " requires finite coordinates");
    // Bound the number of empty bins in a large box around a small solute.
    double minimum = 0.;
    for (int d = 0; d < 3; ++d)
        minimum = std::max(minimum, frame.box.face_height(d) / 16);
    if (units::needs_conversion(frame, "electronic"))
    {
        const auto from =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto length = units::PhysicalUnits::from_style("electronic").length();
        diameter = units::convert(diameter, from.length(), length);
        minimum = units::convert(minimum, from.length(), length);
    }
    return std::max(diameter * 1.001 + .01, minimum);
}

namespace
{
void register_neighbors(Evaluate& pass, double cutoff)
{
    // Keep results in the caller's row order even when images are needed.
    NeighborList<> list(cutoff, 0.);
    list.forbid_row_reordering();
    pass.set_neighbor(std::move(list));
}
} // namespace

void Semiempirical::register_standalone_neighbors(Evaluate& pass, Frame& frame)
{
    clear_results_();
    if (!units::has_frame_units(frame))
        units::annotate(frame, pass.units().name());
    if (const auto cutoff = native_neighbor_cutoff_(frame))
        register_neighbors(pass, units::for_frame(pass.units(), frame).length_from_angstrom(*cutoff));
}

void Semiempirical::evaluate_alone_(Frame& frame, bool forces, bool stress)
{
    // launch() accumulates, and an SCC can fail after a partial write.
    clear_results_();
    Frame work = frame;
    work.meta.get(kEnergy) = 0;
    work.meta.get(kEnergyElectronic) = 0;
    const auto columns = {kAtom_fx, kAtom_fy, kAtom_fz};
    if (forces)
    {
        for (auto key : columns)
            std::fill_n(work.span(key).data(), work.nlocal(), 0.);
    }

    if (stress)
        work.meta.get(kStress).fill(0.);

    if (const auto cutoff = native_neighbor_cutoff_(work))
    {
        class ElectronicPass final : public Evaluate
        {
          public:
            ElectronicPass(bool force, bool virial) : force_(force), virial_(virial) {}
            bool uses_electronic_frame() const override { return true; }
            bool phase_wants_forces(ATV::evaluate::Phase /*phase*/) const override { return force_; }
            bool phase_wants_stress(ATV::evaluate::Phase /*phase*/) const override { return virial_; }

          private:
            bool force_, virial_;
        };
        auto evaluate = [&](Frame& native) {
            ElectronicPass pass(forces, stress);
            // A dense periodic charge kernel may also need one image of
            // every site. Only the native cell now has the right units.
            double reach = *cutoff;
            if (const auto* consumer = as_neighbor_consumer())
            {
                consumer->prepare_neighbor_cell(native);
                reach = std::max(reach, static_cast<double>(consumer->neighbor_cutoff()));
            }
            register_neighbors(pass, reach);
            pass.on(ATV::evaluate::Phase::evaluate).add_ref(*this);
            pass.run(native);
        };
        if (units::needs_conversion(work, "electronic"))
        {
            units::evaluate_in(work, "electronic", evaluate);
        }
        else
        {
            evaluate(work);
        }
        accept_results_(work);
    }
    else
    {
        Context context;
        context.exec.forces_requested = forces;
        context.exec.stress_requested = stress;
        try
        {
            build({context, work});
            launch({context, work, 0, 0, forces, stress});
        }
        catch (...)
        {
            try
            {
                destroy({context, work});
            }
            catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
            {
            }
            throw;
        }
        destroy({context, work});
    }

    if (stress)
        frame.meta.get(kStress) = work.meta.get(kStress);
    frame.meta.get(kEnergy) = work.meta.get(kEnergy);
    frame.meta.get(kEnergyElectronic) = work.meta.get(kEnergyElectronic);
    std::copy_n(work.span(kAtom_charge).data(), frame.nlocal(), frame.span(kAtom_charge).data());
    if (forces)
    {
        for (auto key : columns)
            std::copy_n(work.span(key).data(), frame.nlocal(), frame.span(key).data());
    }
}

} // namespace ATV::cpu
