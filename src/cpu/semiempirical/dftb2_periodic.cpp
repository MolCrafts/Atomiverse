/// @file src/cpu/semiempirical/dftb2_periodic.cpp
/// @brief DFTB2 Ewald and k-point settings and periodic cell preparation.
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "dftb2_workspace.h"

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical
{
void DFTB2::set_ewald(double cutoff, double accuracy)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument("DFTB2: the Ewald cutoff must be finite and > 0");
    if (!(accuracy > 0.0 && accuracy < 1.0))
        throw std::invalid_argument("DFTB2: the Ewald accuracy must be in (0, 1)");
    if (cutoff != ewald_cutoff_ || accuracy != ewald_accuracy_)
        invalidate_results();
    workspace_->band_frame.reset();
    workspace_->gamma_3ob.reset();
    ewald_cutoff_ = cutoff;
    ewald_accuracy_ = accuracy;
    reset_predictor();
}

void DFTB2::set_k_points(const ATV::electronic::MonkhorstPack& k_points)
{
    (void)k_points.validate();
    if (boundary_ != DftbBoundary::lattice && !k_points.is_gamma_only())
        throw std::invalid_argument("DFTB2: a cluster has no reciprocal cell; a k mesh needs boundary=lattice");
    if (onsite_ && !k_points.is_gamma_only())
        throw std::invalid_argument("DFTB2: on-site correction requires Gamma-only sampling");
    if (k_points_ != k_points)
    {
        workspace_->mesh_3ob.reset();
        workspace_->periodic_filling.reset();
        workspace_->spin_species.clear();
        invalidate_results();
    }
    k_points_ = k_points;
    reset_predictor();
}

// Match the length conversion in units::convert exactly. The reciprocal table
// compares all nine entries with the solver cell, including after deformation.
Box DFTB2::Workspace::cell_in_angstrom(const Frame& frame)
{
    Box box = frame.box;
    if (units::has_frame_units(frame))
    {
        const auto run = units::PhysicalUnits::from_style(units::frame_profile(frame), units::reduced_reference(frame));
        const auto native = units::PhysicalUnits::from_style("electronic");
        const double scale = units::convert(1., run.length(), native.length());
        if (scale != 1.)
            box.scale_isotropic(scale);
    }
    return box;
}

void DFTB2::prepare_neighbor_cell(const Frame& frame) const
{
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::lattice)
        return;
    const Workspace::Preparation preparation(*workspace_);
    if (!workspace_->gamma_3ob)
    {
        workspace_->prepare_spin(frame);
    }
    else
    {
        const auto box = Workspace::cell_in_angstrom(frame);
        workspace_->gamma_3ob->prepare_cell(box);
        workspace_->prepare_mesh_3ob(box);
    }
}

} // namespace ATV::cpu::semiempirical
