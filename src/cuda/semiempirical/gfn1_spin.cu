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
    if (multiplicity != 1)
        throw std::invalid_argument("GFN1: the CUDA method needs multiplicity 1");
    electronic::internal::Gfn1Fermi::width(electronic_temperature);
}

void internal::Gfn1Workspace::prepare_filling(long long electrons, const GFN1& method)
{
    const int n = s.n;
    if (electrons < 0 || electrons > 2 * n || electrons % 2)
        throw std::invalid_argument("GFN1 needs an even electron count within orbital capacity");
    filling.emplace(n, electrons / 2, method.electronic_temperature());
}

} // namespace ATV::cuda::semiempirical
