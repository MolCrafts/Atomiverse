/// @file cpu/task/internal/minimize_builders.cpp
/// @brief Typed Minimize params -> the components and criterion they mirror.

#include "atomiverse/cpu/task/internal/minimize_builders.h"

#include <type_traits>
#include <variant>

#include "atomiverse/cpu/driver/criteria.h"

namespace ATV::cpu::task::internal
{

cpu::minimizer::FIRE tuned_fire(const FIREParams& p)
{
    cpu::minimizer::FIRE fire;
    fire.set_timestep(p.dt0, p.dt_max);
    fire.set_acceleration(p.n_min, p.f_inc, p.f_dec);
    fire.set_velocity_mixing(p.alpha0, p.f_alpha);
    fire.set_max_step(p.max_step);
    return fire;
}

cpu::minimizer::IsotropicCellRelax tuned_isotropic_cell_relax(const IsotropicCellRelaxParams& p)
{
    cpu::minimizer::IsotropicCellRelax cell(p.P_target);
    cell.set_cell_step(p.alpha0, p.max_scale, p.bulk_mod);
    return cell;
}

cpu::minimizer::AnisotropicCellRelax tuned_anisotropic_cell_relax(const AnisotropicCellRelaxParams& p)
{
    const auto* scalar = std::get_if<UniformStress>(&p.target);
    cpu::minimizer::AnisotropicCellRelax cell =
        scalar ? cpu::minimizer::AnisotropicCellRelax(scalar->pressure)
               : cpu::minimizer::AnisotropicCellRelax(std::get<StressTarget::Diagonal>(p.target));
    cell.set_cell_step(p.alpha0, p.max_scale, p.bulk_mod);
    if (scalar)
        cell.set_relaxed_axes(scalar->axes[0], scalar->axes[1], scalar->axes[2]);
    return cell;
}

cpu::minimizer::TriclinicCellRelax tuned_triclinic_cell_relax(const TriclinicCellRelaxParams& p)
{
    return cpu::minimizer::TriclinicCellRelax(StressTarget(p.target), p.alpha0, p.max_strain, p.bulk_mod);
}

cpu::minimizer::JointIsotropicRelax tuned_joint_isotropic_relax(const JointIsotropicRelaxParams& p)
{
    cpu::minimizer::JointIsotropicRelax cell(p.P_target, p.atom_step);
    cell.set_cell_step(p.alpha0, p.max_scale, p.bulk_mod);
    return cell;
}

void add_minimize_criterion(minimizer::Minimize& driver, const MinimizeCriterionParams& criterion)
{
    std::visit(
        [&](const auto& c) {
            using C = std::decay_t<decltype(c)>;
            if constexpr (std::is_same_v<C, ForceConvergedParams>)
            {
                driver.add_criterion(cpu::ForceConverged{c.ftol, c.rms_ftol, c.max_dtol, c.rms_dtol, c.etol});
            }
            else if constexpr (std::is_same_v<C, PressureConvergedParams>)
            {
                driver.add_criterion(cpu::PressureConverged{c.P_target, c.ptol});
            }
            else
            {
                if (const auto* scalar = std::get_if<UniformStress>(&c.target))
                {
                    driver.add_criterion(cpu::StressConverged{StressTarget(scalar->pressure, scalar->axes), c.stol});
                }
                else if (const auto* values = std::get_if<StressTarget::Components>(&c.target))
                {
                    driver.add_criterion(cpu::StressConverged{StressTarget(*values), c.stol});
                }
                else
                {
                    driver.add_criterion(cpu::StressConverged{std::nullopt, c.stol});
                }
            }
        },
        criterion);
}

} // namespace ATV::cpu::task::internal
