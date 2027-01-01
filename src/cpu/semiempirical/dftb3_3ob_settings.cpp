#include "dftb3_3ob_sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_third_order(DftbThirdOrder order)
{
    if (order != DftbThirdOrder::full && order != DftbThirdOrder::diagonal)
        throw std::invalid_argument("DFTB3: select full or diagonal third order");
    if (order == DftbThirdOrder::diagonal && sk_set_ != DftbSkSet::ThreeOb)
        throw std::invalid_argument("DFTB3: diagonal third order requires ThreeOb");
    if (order != third_order_)
    {
        third_order_ = order;
        workspace_.reset();
    }
}

DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature) : DFTB3(sk_set, boundary)
{
    if (sk_set != DftbSkSet::ThreeOb || boundary != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3: Fermi filling requires a ThreeOb cluster");
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0.)
        throw std::invalid_argument("DFTB3: electronic_temperature must be finite and nonnegative [K]");
    electronic_temperature_ = electronic_temperature;
    hubbard_du_ha_ = basis_data::k3obHubbardDerivsHa;
}

void DFTB3::clear_results_()
{
    Semiempirical::clear_results_();
    last_spin_.clear();
    mutable_scc_iterations_() = 0;
    e2_ = e3_ = scc_residual_ = std::numeric_limits<double>::quiet_NaN();
}

void DFTB3::set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved)
{
    if (multiplicity_ == 1 || w_ha.empty())
        throw std::invalid_argument("DFTB3: set_spin needs multiplicity > 1 and a nonempty table of spin constants");
    for (const auto& row : w_ha)
    {
        if (row.n_shell < 1 || row.n_shell > 2)
            throw std::invalid_argument("DFTB3: spin constants require one or two shells");
        for (int i = 0; i < row.n_shell; ++i)
        {
            for (int j = 0; j < row.n_shell; ++j)
            {
                if (!std::isfinite(row.w_ha[i][j]) || row.w_ha[i][j] != row.w_ha[j][i])
                    throw std::invalid_argument("DFTB3: spin constants must be finite and symmetric");
            }
        }
    }
    if (workspace_)
        throw std::logic_error("DFTB3: set spin constants before building the driver");
    spin_w_ha_ = std::move(w_ha);
    shell_resolved_spin_ = shell_resolved;
    clear_results_();
}

void DFTB3::set_k_points(Sampling sampling)
{
    if (const auto* list = std::get_if<ATV::electronic::KPointList>(&sampling);
        list && std::ranges::any_of(list->weights, [](double weight) { return weight < 0.; }))
    {
        throw std::invalid_argument("DFTB3: occupation weights must be nonnegative");
    }
    const bool beyond = internal::beyond_gamma(cpu::electronic::sample_kpoints(sampling));
    if (beyond && (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb))
        throw std::invalid_argument("DFTB3: k points beyond Gamma require a ThreeOb lattice");
    sampling_ = std::move(sampling);
    mesh_ = beyond;
    workspace_.reset();
}
} // namespace ATV::cpu::semiempirical
