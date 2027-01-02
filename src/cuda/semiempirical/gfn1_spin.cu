/// @file cuda/semiempirical/gfn1_spin.cu
/// @brief GFN1 spin, temperature and electron count for the device filling.
#include "atomiverse/electronic/internal/gfn1_fermi.h"
#include "gfn1_workspace.cuh"
#include <stdexcept>

namespace ATV::cuda::semiempirical
{
GFN1::GFN1(int charge, int multiplicity, double electronic_temperature)
    : SccControls("GFN1", 250, 0.4), charge_(charge), multiplicity_(multiplicity),
      electronic_temperature_(electronic_temperature)
{
    if (multiplicity < 1)
        throw std::invalid_argument("GFN1: multiplicity must be positive");
    electronic::internal::Gfn1Fermi::width(electronic_temperature);
}

void internal::Gfn1Workspace::prepare_filling(long long electrons, const GFN1& method)
{
    const int n = s.n;
    const int unpaired = method.multiplicity() - 1;
    if (electrons < unpaired || 2 * n - electrons < unpaired || (electrons - unpaired) % 2)
        throw std::invalid_argument("GFN1: multiplicity incompatible with electron count or orbital capacity");
    width = filling.emplace(n, static_cast<int>((electrons - unpaired) / 2), method.electronic_temperature(), unpaired)
                .width();
    // Bound cubic transition storage. Above order 512 the library also
    // needs a host wait, which a captured SCC step cannot issue.
    if (unpaired && width > 0. && n <= internal::Gfn1SpinResponse::max_orbitals)
        newton.emplace(n, s.g.layout, width);
}

} // namespace ATV::cuda::semiempirical
