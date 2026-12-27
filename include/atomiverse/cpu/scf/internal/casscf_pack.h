/// @file cpu/scf/internal/casscf_pack.h
/// @brief Inverse orbital Hessian and residuals for the SC-NEVPT2 reference.
#pragma once

#include <limits>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf {
struct CasscfCycle;

namespace internal {
struct CasscfBfgs {
    explicit CasscfBfgs(std::size_t m, std::size_t active, double tolerance)
        : inverse(xt::zeros<double>({m, m})), previous(m), step(m), y(m), hy(m),
          last_density(xt::zeros<double>({active, active})),
          energy_tol(tolerance) {}

    void update(CasscfCycle& cycle);

    xt::xtensor<double, 2> inverse;
    std::vector<double> previous, step, y, hy;
    xt::xtensor<double, 2> last_density;
    double energy_tol;
    double energy_change = std::numeric_limits<double>::infinity();
    double density_change = std::numeric_limits<double>::infinity();
    double gradient_norm = 0;
    double last_energy = 0;
    bool have_previous = false;
};
} // namespace internal
} // namespace ATV::cpu::scf
