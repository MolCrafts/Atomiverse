#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
void DFTB3::set_temperature_(double kelvin)
{
    if (!std::isfinite(kelvin) || kelvin < 0.)
        throw std::invalid_argument("DFTB3: electronic_temperature must be finite and nonnegative [K]");
    electronic_temperature_ = kelvin;
    hubbard_du_ha_ = basis_data::k3obHubbardDerivsHa;
}

void DFTB3::clear_results_()
{
    Semiempirical::clear_results_();
    last_spin_.clear();
    occupations_.clear();
    entropy_ = electron_count_ = 0.;
    mutable_scc_iterations_() = 0;
    e2_ = e3_ = scc_residual_ = std::numeric_limits<double>::quiet_NaN();
}
} // namespace ATV::cpu::semiempirical
