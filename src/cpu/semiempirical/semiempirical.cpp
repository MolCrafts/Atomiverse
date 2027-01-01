/// @file src/cpu/semiempirical/semiempirical.cpp
/// @brief Standalone Frame entries and result units of cpu::Semiempirical.
#include "atomiverse/cpu/component/semiempirical.h"

#include <algorithm>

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

    if (const auto cutoff = native_neighbor_cutoff_())
    {
        // The driver owns the halo and the image-to-owner map. Preserve row
        // order for the selective copy back to the caller.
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
            NeighborList<> list(reach, 0.);
            list.forbid_row_reordering();
            pass.set_neighbor(std::move(list));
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
