/// @file src/cpu/semiempirical/gfn1.cpp
/// @brief GFN1-xTB settings and standalone entry points.
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include "gfn_born.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cpu::semiempirical
{
GFN1::GFN1(int charge, int multiplicity, double electronic_temperature, DftbBoundary boundary)
    : SccControls("GFN1", 250, 0.4), charge_(charge), multiplicity_(multiplicity),
      electronic_temperature_(electronic_temperature), boundary_(boundary)
{
    if (boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice)
        throw std::invalid_argument("GFN1: unknown boundary");
    if (boundary == DftbBoundary::lattice && charge != 0)
        throw std::invalid_argument("GFN1 lattice requires a neutral cell");
    electronic::internal::Gfn1Fermi::width(electronic_temperature);
}

void GFN1::set_solvation(std::optional<Solvation> model)
{
    if (auto* gbsa = model ? std::get_if<GBSA>(&*model) : nullptr)
    {
        if (!gbsa->solvent)
            throw std::invalid_argument("GFN1: choose a fitted GBSA solvent by name");
        const auto& fit = internal::GfnBorn::gbsa_parameters(*gbsa->solvent, internal::GbsaFit::gfn1);
        // Accept either the named input or a previously retrieved GFN1 fit.
        GBSA named{*gbsa->solvent};
        const bool original = *gbsa == named;
        named.dielectric = fit.dielectric;
        named.probe_radius = fit.probe_angstrom;
        named.radii.erase(9); // The GFN1 solvent fit excludes fluorine.
        if (!original && *gbsa != named)
            throw std::invalid_argument("GFN1: use the fitted GBSA parameters without changes");
        *gbsa = std::move(named);
    }
    if (solvation_ == model)
        return;
    if (model && boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN1 solvation requires the cluster boundary");
    if (work_)
        throw std::logic_error("GFN1: set solvation before build");
    solvation_ = std::move(model);
    reach_.reset();
    clear_results_();
}

void GFN1::set_electric_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("GFN1: electric field components must be finite");
    if (field == electric_field_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN1: a nonzero electric field requires the cluster boundary");
    electric_field_ = field;
    clear_results_();
}

ATV::electronic::EnergyResult GFN1::calc_energy(Frame& frame)
{
    prepare_cutoff_(frame);
    return Semiempirical::calc_energy(frame);
}

void GFN1::calc_forces(Frame& frame)
{
    prepare_cutoff_(frame);
    Semiempirical::calc_forces(frame);
}

std::array<double, 6> GFN1::calc_stress(Frame& frame)
{
    if (!provides_system_stress())
        throw std::invalid_argument("GFN1 stress requires lattice boundary");
    evaluate_alone_(frame, false, true);
    const auto run = units::has_frame_units(frame) ? units::PhysicalUnits::from_style(units::frame_profile(frame),
                                                                                      units::reduced_reference(frame))
                                                   : units::PhysicalUnits::from_style("electronic");
    const auto length = run.length();
    const units::Conversion pressure(run.energy() / (length * length * length), run.pressure());
    auto stress = frame.meta.get(kStress);
    for (auto& value : stress)
        value = pressure(value / frame.box.volume());
    return stress;
}

} // namespace ATV::cpu::semiempirical
