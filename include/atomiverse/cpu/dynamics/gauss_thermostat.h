/// @file cpu/dynamics/gauss_thermostat.h
/// @brief Thermostat settings of `cpu::md::GearPC`: Gaussian (isokinetic,
///        flow, transverse) and configurational Nosé–Hoover.
#pragma once

namespace ATV::cpu::md
{

/// @brief Which kinetic temperature a Gaussian thermostat holds constant
///        (J. Petravic and J. Delhommelle, J. Chem. Phys. 118, 7477 (2003)).
enum class GaussKind
{
    /// Barycentric kinetic temperature, eq. (9): every axis relative to the
    /// centre-of-mass velocity.
    Kinetic,
    /// Flow kinetic temperature, eqs. (3), (4), (10): along `axis` relative
    /// to each species' mean velocity (the species flows are not
    /// thermostatted), barycentric on the other two axes.
    Flow,
    /// "yz" temperature, eq. (11): `axis` is not thermostatted, the other two
    /// axes are barycentric.
    Transverse,
};

/// @brief Gauss least-constraint kinetic thermostat inside `GearPC`.
///
/// The constrained kinetic energy is held at
/// \(K_0 = \tfrac12 N_\mathrm{dof} k_B T\), \(N_\mathrm{dof}\) the constrained
/// degrees of freedom (`Kinetic` \(3N-3\), `Flow` \(3N-2-n_\nu\),
/// `Transverse` \(2N-2\)). The paper normalises its temperatures by \(3N\)
/// (eqs. 2, 4) instead; the two differ by \(N_\mathrm{dof}/3N\).
struct GaussThermostat
{
    GaussKind kind = GaussKind::Kinetic;
    double temperature = 0.0; ///< Target T [K] (> 0).
    int axis = 0;             ///< Field axis 0..2 (`Flow`, `Transverse`).
};

/// @brief Configurational Nosé–Hoover thermostat inside `GearPC`:
///        C. Braga and K. P. Travis, J. Chem. Phys. 123, 134101 (2005),
///
/// \[
///   \dot r_i = v_i + \xi F_i, \qquad
///   \dot\xi = \frac{1}{Q}\Bigl(\sum_i |F_i|^2
///                 - k_B T_0 \sum_i \nabla_i^2 U\Bigr),
/// \]
/// \(F_i = -\nabla_i U\) the force of the interaction potential \(U\)
/// alone (external drives such as `FixEfield` excluded). The extended
/// system samples \(\exp(-U/k_B T_0)\) in the positions, so the
/// configurational temperature of Rugh (PRL 78, 772 (1997)) and Butler,
/// Ayton, Jepps & Evans (JCP 109, 6519 (1998)),
/// \(T_\mathrm{conf} = \langle\sum_i|F_i|^2\rangle /
/// (k_B\langle\sum_i\nabla_i^2 U\rangle)\), a ratio of AVERAGES, relaxes to
/// \(T_0\). The feedback uses the two sums, never their instantaneous ratio:
/// \(\sum_i\nabla_i^2 U\) of one configuration may be small or negative
/// (attractive or Coulomb curvature) without making the dynamics singular.
///
/// The earlier form \(\dot r_i = v_i + (\xi/T_0)\,\partial T_{C1}/\partial
/// r_i\), \(\dot\xi = -Q (T_{C1}-T_0)/T_0\) (Delhommelle & Evans, Mol.
/// Phys. 99, 1825 (2001); Petravic & Delhommelle, JCP 118, 7477 (2003),
/// eqs. 12a–c) divides by the instantaneous Laplacian and is not used: its
/// position feedback raises \(T_{C1}\) fastest by closing the stiffest
/// contact, and in a Tosi–Fumi NaCl melt that runs away (one Na–Cl pair
/// driven from 2.0 Å to 0.8 Å within ten 1 fs steps) a few hundred steps
/// into the run.
///
/// Units (time in the run's unit, ps for `metal`): \(\xi\) is
/// length²/(energy·time) and `Q` energy³·time²/length⁴ (eV³ ps²/Å⁴ for
/// `metal`). \(\xi\) oscillates with angular frequency
/// \(\omega \approx \sqrt{2\sum_i F_i\cdot(H F)_i / Q}\), \(H\) the
/// Hessian of \(U\); for 512 molten NaCl ions at 1500 K
/// (\(\sum F\cdot HF \approx 4.7\times10^3\) eV³/Å⁴) \(Q = 20\) gives a
/// period of about 0.3 ps. `Q` is extensive: scale it with the number of
/// atoms to keep that period.
struct ConfigurationalThermostat
{
    double temperature = 0.0; ///< Target \(T_0\) [K] (> 0).
    double Q = 0.0;           ///< Thermostat mass [energy³·time²/length⁴] (> 0).
};

} // namespace ATV::cpu::md
