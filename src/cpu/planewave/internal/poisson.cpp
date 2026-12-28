/// @file cpu/planewave/internal/poisson.cpp
#include <numbers>

#include "atomiverse/cpu/planewave/internal/poisson.h"

namespace ATV::cpu::pw::internal
{

void PoissonSolver::step(PWWorkspace& ws)
{
    for (int i = 0; i < ws.n_g; ++i)
    {
        AccReal g2 = ws.gvec->g[i].norm_squared();
        if (g2 < static_cast<AccReal>(1e-16))
        {
            ws.V_H_G[i] = std::complex<AccReal>(0, 0);
        }
        else
        {
            ws.V_H_G[i] = static_cast<AccReal>(4.0 * std::numbers::pi) * ws.rho_G[i] / g2;
        }
    }
}

} // namespace ATV::cpu::pw::internal
