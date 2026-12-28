/// @file cpu/scf/internal/quasiparticle_root.h
/// @brief The one root finder of the diagonal G0W0 quasiparticle equation.
#pragma once

#include <cmath>
#include <utility>

namespace ATV::cpu::scf::internal {

/// @brief Solve \(\omega = \varepsilon + v_x - v_{xc} + \mathrm{Re}\Sigma_c(\omega)\).
///
/// The self-energy has a pole at every satellite, so the equation has many
/// roots. A finite-difference Newton step near a pole can jump to another one.
/// This secant iteration needs no derivative, and its fixed seed and point
/// order always select the same root.
/// @param eps Mean-field orbital energy [Hartree], the seed.
/// @param shift \(v_x - v_{xc}\) of the orbital [Hartree].
/// @param self_energy \(\omega \mapsto \mathrm{Re}\Sigma_c(\omega)\) [Hartree].
/// @param[out] root Last iterate [Hartree]; the solution when true is returned.
/// @return Whether step and residual both fell below 1e-8 Hartree.
template <class SelfEnergy>
bool solve_quasiparticle(double eps, double shift,
                         const SelfEnergy& self_energy, double& root) {
    constexpr double tol = 1e-8;
    constexpr int max_iter = 100;
    const auto residual = [&](double w) {
        return w - eps - (self_energy(w) + shift);
    };
    double a = eps;
    double b = eps * (1.0 + 1e-4) + (eps >= 0 ? 1e-4 : -1e-4);
    double fa = residual(a);
    double fb = residual(b);
    if (std::abs(fb) < std::abs(fa)) {
        std::swap(a, b);
        std::swap(fa, fb);
    }
    root = b;
    for (int it = 0; it < max_iter; ++it) {
        if (!std::isfinite(fa) || !std::isfinite(fb) || fa == fb)
            return false;
        // Divide by the larger residual to keep the ratio bounded.
        const bool use_b = std::abs(fb) > std::abs(fa);
        const double ratio = use_b ? fa / fb : fb / fa;
        root = ((use_b ? a : b) - ratio * (use_b ? b : a)) / (1.0 - ratio);
        const double f = residual(root);
        if (std::abs(root - b) <= tol && std::abs(f) < tol)
            return true;
        a = b;
        fa = fb;
        b = root;
        fb = f;
    }
    return false;
}

} // namespace ATV::cpu::scf::internal
