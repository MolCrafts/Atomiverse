#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_spin(std::vector<basis_data::DftbSpinConstant> w_ha, bool shell_resolved)
{
    if (multiplicity_ == 1)
    {
        if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster || charge_ != 0 ||
            electronic_temperature_ > 0.)
            throw std::invalid_argument("DFTB3: closed-shell set_spin requires a neutral ThreeOb cluster at 0 K");
        if (shell_resolved)
        {
            throw std::invalid_argument(
                "DFTB3: triplets require atomic spin constants, call set_spin without shell_resolved");
        }
    }
    if (w_ha.empty())
        throw std::invalid_argument("DFTB3: set_spin needs a nonempty table of spin constants");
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
    if (multiplicity_ != 1)
        clear_results_();
}
} // namespace ATV::cpu::semiempirical
