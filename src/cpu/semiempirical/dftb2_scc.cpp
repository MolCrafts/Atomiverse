/// @file src/cpu/semiempirical/dftb2_scc.cpp
/// @brief Occupancy, convergence and spin energy shared by DFTB2 charge loops.
#include "dftb2_scc.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ATV::cpu::semiempirical::internal::dftb2
{

Occupancy resolve_occupancy(double n_elec, int multiplicity)
{
    if (multiplicity < 1)
        throw std::runtime_error("DFTB2: multiplicity must be >= 1");
    if (std::fabs(n_elec - std::round(n_elec)) > 1e-9)
        throw std::runtime_error("DFTB2: non-integer valence electron count");
    const int n_e = static_cast<int>(std::lround(n_elec));
    if (n_e < 0)
        throw std::runtime_error("DFTB2: negative electron count after charge");
    const int n_unpaired = multiplicity - 1;
    if ((n_e - n_unpaired) % 2 != 0 || n_e < n_unpaired)
    {
        throw std::runtime_error("DFTB2: charge/multiplicity inconsistent with "
                                 "valence electron count");
    }
    Occupancy occ;
    occ.n_alpha = (n_e + n_unpaired) / 2;
    occ.n_beta = (n_e - n_unpaired) / 2;
    occ.unrestricted = (multiplicity > 1) || (n_e % 2 != 0);
    return occ;
}

void require_scc_converged(bool converged, double residual, double tol, int max_iter)
{
    if (converged)
        return;
    throw std::runtime_error("DFTB2: SCC did not converge in " + std::to_string(max_iter) + " iterations (residual " +
                             std::to_string(residual) + " e > tol " + std::to_string(tol) +
                             "); raise max_iter or lower the mixing fraction");
}

double spin_energy(const std::vector<double>& spin_w_ev, const std::vector<double>& mspin)
{
    double energy = 0;
    for (std::size_t a = 0; a < mspin.size(); ++a)
        energy += 0.5 * spin_w_ev[a] * mspin[a] * mspin[a];
    return energy;
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
