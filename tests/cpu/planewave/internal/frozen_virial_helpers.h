/// @file tests/cpu/planewave/internal/frozen_virial_helpers.h
/// @brief Independent primal energies of the frozen PW operators (kinetic,
///        Hartree, local, nonlocal), shared by the frozen-virial tests.
///        Each is the plain energy expression evaluated at given modes,
///        positions and volume, so that strain derivatives can be taken by
///        finite differences.
#pragma once

#include "atomiverse/cpu/planewave/internal/frozen_operator_virial.h"
#include "atomiverse/cpu/planewave/internal/poisson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

#include <algorithm>
#include <complex>
#include <span>
#include <vector>

namespace atv_test::planewave {

using FrozenC = std::complex<ATV::AccReal>;

inline double value_local(const ATV::cpu::pw::internal::NcPotentialData& d,
                          const ATV::cpu::pw::internal::GVectorList& g,
                          std::span<const ATV::Vec3> r,
                          std::span<const FrozenC> rho, double volume) {
    const auto vg = ATV::cpu::pw::internal::nc_vloc_to_gspace(d, g, volume);
    double e = 0;
    for (int i = 0; i < g.count(); ++i) {
        FrozenC structure{};
        for (const auto& a : r)
            structure += std::polar(1., -g.g[i].dot(a));
        e += volume * std::real(std::conj(rho[i]) * structure) * vg[i];
    }
    return e;
}

inline double value_nl(const ATV::cpu::pw::internal::NcPotentialData& d,
                       const ATV::cpu::pw::internal::GVectorList& g,
                       std::span<const ATV::Vec3> r,
                       ATV::cpu::pw::internal::FrozenBandView o,
                       double volume) {
    std::vector<ATV::Vec3> atoms(r.begin(), r.end());
    std::vector<std::vector<ATV::cpu::pw::internal::KBProjector>> proj;
    ATV::cpu::pw::internal::setup_kb_projectors(proj, g, d, atoms, volume);
    double e = 0;
    for (std::size_t b = 0; b < o.occupations.size(); ++b)
        for (const auto& site : proj)
            for (const auto& p : site)
                for (int m = 0; m < 2 * p.l + 1; ++m) {
                    FrozenC overlap{};
                    for (int i = 0; i < g.count(); ++i)
                        overlap += std::conj(p.beta_G(m, i))
                                   * o.coefficients[b * g.count() + i];
                    e += o.k_weight * o.occupations[b] * p.d
                         * std::norm(overlap);
                }
    return e;
}

inline double value_h(const ATV::cpu::pw::internal::GVectorList& g,
                      std::span<const FrozenC> rho, double volume) {
    ATV::cpu::pw::internal::PWWorkspace ws;
    ws.gvec = &g;
    ws.n_g = g.count();
    ws.rho_G.resize({rho.size()});
    ws.V_H_G.resize({rho.size()});
    std::copy(rho.begin(), rho.end(), ws.rho_G.begin());
    ATV::cpu::pw::internal::PoissonSolver poisson;
    poisson.step(ws);
    double e = 0;
    for (int i = 0; i < g.count(); ++i)
        e += .5 * volume * std::real(std::conj(rho[i]) * ws.V_H_G[i]);
    return e;
}

inline double value_t(const ATV::cpu::pw::internal::GVectorList& g,
                      ATV::cpu::pw::internal::FrozenBandView o) {
    double e = 0;
    for (std::size_t b = 0; b < o.occupations.size(); ++b)
        for (int i = 0; i < g.count(); ++i)
            e += o.k_weight * o.occupations[b]
                 * std::norm(o.coefficients[b * g.count() + i]) * .5
                 * (g.g[i] + g.kvec).norm_squared();
    return e;
}

} // namespace atv_test::planewave
