/// @file src/cpu/semiempirical/gfn2.cpp
/// @brief GFN2-xTB method settings, standalone calls and neighbor requirements.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include "result_units.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <variant>

namespace ATV::cpu::semiempirical
{
using internal::gfn2::is_finite;
using internal::gfn2::kBohr;

namespace
{
void validate_spin_and_temperature(double scale, DftbBoundary boundary, int multiplicity, double temperature)
{
    if (!std::isfinite(scale))
        throw std::invalid_argument("GFN2: spin_scale must be finite");
    if (boundary == DftbBoundary::lattice && scale != 0.)
        throw std::invalid_argument("GFN2 lattice requires zero spin_scale");
    if (!std::isfinite(temperature) || temperature < 0.)
        throw std::invalid_argument("GFN2: electronic temperature must be finite and nonnegative [K]");
    if (temperature > 0.1 && (boundary != DftbBoundary::cluster || multiplicity != 1 || scale != 0.))
        throw std::invalid_argument("GFN2: Fermi filling requires a molecular singlet with zero spin_scale");
}
} // namespace

GFN2::GFN2(int charge, int multiplicity, DftbBoundary boundary, double spin_scale, double electronic_temperature)
    : SccControls("GFN2", 50, 0.4), charge_(charge), multiplicity_(multiplicity), boundary_(boundary),
      spin_scale_(spin_scale), electronic_temperature_(electronic_temperature)
{
    validate_spin_and_temperature(spin_scale, boundary, multiplicity, electronic_temperature);
    if (multiplicity < 1)
        throw std::invalid_argument("GFN2: multiplicity must be positive");
    if (boundary != DftbBoundary::cluster && boundary != DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: unknown boundary");
    if (boundary == DftbBoundary::lattice && charge != 0)
        throw std::invalid_argument("GFN2 lattice requires a neutral cell");
    if (boundary == DftbBoundary::lattice && multiplicity != 1)
        throw std::invalid_argument("GFN2 lattice requires multiplicity one");
}

void GFN2::set_spin_polarization(double scale)
{
    validate_spin_and_temperature(scale, boundary_, multiplicity_, electronic_temperature_);
    if (scale == spin_scale_)
        return;
    // The second orbital channel and the spin part of the mixer are sized at build.
    if (evaluation_ && (scale == 0.) != (spin_scale_ == 0.))
        throw std::logic_error("GFN2: destroy before switching between shared and spin-polarized orbitals");
    spin_scale_ = scale;
    clear_results_();
}

CPCMX::CPCMX(std::string_view solvent)
{
    if (solvent != "water" && solvent != "h2o")
        throw std::invalid_argument("CPCM-X: unavailable solvent, choose water");
}

void GFN2::set_electric_field(const std::array<double, 3>& field)
{
    if (!std::ranges::all_of(field, is_finite))
        throw std::invalid_argument("GFN2: electric field components must be finite");
    if (field == electric_field_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: a nonzero electric field requires cluster boundary");
    electric_field_ = field;
    clear_results_();
}

void GFN2::set_solvation(std::optional<Solvation> model)
{
    if (const auto* gbsa = model ? std::get_if<GBSA>(&*model) : nullptr)
    {
        if (!gbsa->solvent || *gbsa != GBSA{*gbsa->solvent})
            throw std::invalid_argument("GFN2: choose a fitted GBSA solvent by name without changing the parameters");
    }
    if (model == solvation_)
        return;
    if (boundary_ == DftbBoundary::lattice)
        throw std::invalid_argument("GFN2: solvation requires cluster boundary");
    if (model && std::holds_alternative<CPCMX>(*model) && electronic_temperature_ > 0.1)
        throw std::invalid_argument("GFN2: CPCM-X requires integer occupations, use electronic_temperature=0 K");
    if (evaluation_)
        throw std::logic_error("GFN2: set solvation before build");
    solvation_ = std::move(model);
    reach_.reset();
    clear_results_();
}

void GFN2::prepare_cutoff_(const Frame& frame)
{
    reach_.reset();
    if (solvation_ && !uses_cpcmx_() && frame.nlocal() > 0)
    {
        clear_results_();
        reach_ = internal::molecular_cutoff(frame);
    }
}

ATV::electronic::EnergyResult GFN2::calc_energy(Frame& frame)
{
    prepare_cutoff_(frame);
    return Semiempirical::calc_energy(frame);
}

void GFN2::calc_forces(Frame& frame)
{
    prepare_cutoff_(frame);
    Semiempirical::calc_forces(frame);
}

AccReal GFN2::neighbor_cutoff() const
{
    if (uses_cpcmx_())
        return internal::Conductor::cutoff / (evaluation_ ? evaluation_->angstrom : 1.);
    return evaluation_ && evaluation_->lattice ? internal::Gfn2Lattice::range / kBohr / evaluation_->angstrom : 0.;
}

std::optional<double> GFN2::native_neighbor_cutoff_() const
{
    if (uses_cpcmx_())
        return internal::Conductor::cutoff;
    if (!provides_system_stress())
        return reach_;
    return internal::Gfn2Lattice::range / kBohr;
}

std::span<const GhostField> GFN2::declare_ghosts() const
{
    static constexpr std::array fields{GhostField::read_each_step(kAtom_x, "GFN2"),
                                       GhostField::read_each_step(kAtom_y, "GFN2"),
                                       GhostField::read_each_step(kAtom_z, "GFN2")};
    if (!provides_system_stress())
        return {};
    return fields;
}

std::array<double, 6> GFN2::calc_stress(Frame& frame)
{
    if (!provides_system_stress())
        throw std::invalid_argument("GFN2 stress requires lattice boundary");
    evaluate_alone_(frame, false, true);
    auto tensor = frame.meta.get(kStress);
    double volume = frame.box.volume();
    if (units::has_frame_units(frame))
    {
        const auto origin =
            units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const double length = units::convert(1., origin.length(), native.length());
        volume *= length * length * length;
    }
    const double factor = internal::pressure_per_ev_a3(frame) / (volume * internal::energy_per_ev(frame));
    for (auto& value : tensor)
        value *= factor;
    return tensor;
}
} // namespace ATV::cpu::semiempirical
