/// @file src/cpu/semiempirical/nddo_solver_methods.h
/// @brief CPU solver conventions for each fitted NDDO Hamiltonian.
#pragma once

#include <utility>

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"

namespace ATV::cpu::semiempirical::internal
{

enum class NddoShell
{
    unsupported,
    restricted,
    unrestricted
};

struct NddoSolverRules
{
    NddoShell shell;
    bool sto6g = false;
    bool rounded_atomic_heat = false;
    const char* state_error = nullptr;
};

// Each row can restrict the charge and multiplicity together. Only build
// and preparation reject the state, so construction can still name the fit.
constexpr NddoSolverRules nddo_solver_rules(ATV::semiempirical::SemiEmpiricalMethod method, int charge,
                                            int multiplicity = 1)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    const bool ion = is_ionic_mndo_or_pm3(method, charge);
    const char* error = multiplicity == 1 ? nullptr : "MNDO/PM3 require a singlet (multiplicity = 1)";
    const char* pddg_error = charge == 0 && multiplicity == 1 ? nullptr : "PDDG/PM3 requires a neutral singlet";
    const NddoSolverRules singlet{NddoShell::restricted, ion, ion, error};
    const std::pair<Method, NddoSolverRules> methods[] = {
        {Method::AM1, {NddoShell::unrestricted}},
        {Method::MNDO, singlet},
        {Method::PDDGPM3, {NddoShell::restricted, true, true, pddg_error}},
        {Method::PM3, singlet},
        {Method::RM1, {NddoShell::restricted}},
    };
    for (const auto& [fit, rules] : methods)
    {
        if (fit == method)
            return rules;
    }
    // As before, an unknown method is rejected at build, not construction.
    return {NddoShell::unsupported};
}

} // namespace ATV::cpu::semiempirical::internal
