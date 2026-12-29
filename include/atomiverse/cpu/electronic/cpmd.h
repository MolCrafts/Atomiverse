/// @file cpu/electronic/cpmd.h
/// @brief Cpmd / CpmdCplx — Car–Parrinello propagators for the fictitious
///        electronic degrees of freedom (DOF): velocity-Verlet plus RATTLE
///        constraints, with an optional Nosé–Hoover electronic thermostat.
///
/// Car–Parrinello MD gives the coefficients of the occupied orbitals a fictitious mass \(\mu\) and
/// integrates them alongside the nuclei, so after one converged SCF no further SCF iteration is needed
/// (Car & Parrinello, Phys. Rev. Lett. 55, 2471 (1985)).
///
/// **Symbols.** \(C\): \(n_b \times n_{\mathrm{occ}}\) block of MO coefficients (dimensionless);
/// \(\dot C\): its time derivative [a.u. time\(^{-1}\)]; \(H\): Kohn–Sham matrix [Hartree]; \(S\):
/// overlap matrix (dimensionless); \(P\): density matrix; \(T_e\): fictitious electronic kinetic
/// energy [Hartree].
///
/// **Real Γ (`Cpmd`).** \(P = 2 C C^\top\) for RKS, \(P_\sigma = C_\sigma C_\sigma^\top\) per spin
/// channel for UKS. The equation of motion is
/// \(\mu\,\ddot C = -(I - S C C^\top)\,(2\cdot\mathrm{occ}\,H C)\) (`linalg::band_gradient`).
///
/// **RATTLE** (Andersen, J. Comput. Phys. 52, 24 (1983)) keeps \(C^\top S C = I\). The position stage
/// solves for \(\Lambda\) such that \(C' = C_{\mathrm{raw}} + C\Lambda\) satisfies
/// \(C'^\top S C' = I\); the velocity stage enforces \(\mathrm{sym}(C^\top S \dot C) = 0\).
///
/// **Complex multi-k (`CpmdCplx`).** One propagator per sampled \(k\), with
/// \(C_k^\dagger S_k C_k = I\), \(\mathrm{Herm}(C_k^\dagger S_k \dot C_k) = 0\) and the force
/// `linalg::band_gradient_k`. Each instance reports its own \(T_e^{(k)}\); the caller forms the
/// weighted sum \(\sum_k w_k T_e^{(k)}\).
///
/// **Optional Nosé–Hoover electronic thermostat** (`set_thermostat`). A friction variable \(\xi\)
/// coupled to \(\dot C\) regulates \(T_e\) toward a target \(K_0\) (Blöchl & Parrinello,
/// Phys. Rev. B 45, 9413 (1992); Marx & Hutter, *Ab initio Molecular Dynamics*, CUP 2009).
#pragma once

#include <optional>

#include "atomiverse/cpu/electronic/electronic_thermostat.h"
#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::electronic
{

/// @brief Car–Parrinello occupied-orbital propagator with electronic RATTLE
///        and optional Nosé–Hoover electronic thermostat.
///
/// Lifecycle: construct with \(\mu > 0\), optionally `set_thermostat`,
/// `seed` with S-orthonormal occupied coefficients
/// (typically from a cold SCF), then once per MD force step call
/// `advance(H, S, dt_fs)` after the KS matrix at the current density has
/// been built. Electronic kinetic energy uses the **velocity-RATTLE**
/// \(\dot C\) (after NH rescaling when thermostatted).
class Cpmd
{
  public:
    /// @brief Construct with the fictitious electronic mass.
    /// @param mu_au Fictitious mass \(\mu\) in atomic units (electron mass
    ///        units). Typical CPMD values are \(10^2\)–\(10^3\). Default 400.
    /// @throws std::invalid_argument when mu_au ≤ 0 or non-finite.
    explicit Cpmd(double mu_au = 400.0);

    /// @brief Fictitious electronic mass \(\mu\).
    /// @return \(\mu\) [a.u., in units of the electron mass]; always > 0.
    [[nodiscard]] double mu() const { return mu_; }

    /// @brief Whether occupied coefficients have been seeded.
    /// @return true once `seed` has run and `advance` may be called.
    [[nodiscard]] bool ready() const { return ready_; }

    /// @brief Control the fictitious \(T_e\) with a Nosé–Hoover
    ///        thermostat. Without this call the electrons run at constant energy.
    ///        Restarts the thermostat variables (\(\xi = \eta = 0\)).
    /// @param thermostat Target \(K_0\) and coupling time \(\tau_e\).
    void set_thermostat(ElectronicThermostat thermostat);
    /// @brief The Nosé–Hoover thermostat; empty when the electrons run freely.
    [[nodiscard]] const std::optional<ElectronicThermostat>& thermostat() const { return thermostat_; }

    /// @brief Current occupied MO coefficients \(C\) (\(n_b \times n_{\mathrm{occ}}\),
    ///        dimensionless).
    /// @throws std::logic_error before `seed`.
    [[nodiscard]] const linalg::RealMatrix& C() const;

    /// @brief Current electronic velocity \(\dot C\) (\(n_b \times n_{\mathrm{occ}}\),
    ///        [a.u. time\(^{-1}\)]).
    /// @throws std::logic_error before `seed`.
    [[nodiscard]] const linalg::RealMatrix& Cdot() const;

    /// @brief Electronic kinetic energy \(T_e = \frac12\mu\sum_i\lVert\dot c_i\rVert^2\),
    ///        the sum running over the \(n_{\mathrm{occ}}\) columns \(\dot c_i\)
    ///        of \(\dot C\) (a Frobenius norm).
    /// @return \(T_e\) [Hartree] from the last `advance`; 0 after a rest seed
    ///         and before any step. Uses the post-RATTLE (and, when
    ///         thermostatted, post-rescaling) \(\dot C\).
    [[nodiscard]] double kinetic_ha() const { return ke_ha_; }

    /// @brief Nosé–Hoover thermostat energy
    ///        \(E_{\mathrm{therm}} = \frac12 Q\xi^2 + 2K_0\eta\), with
    ///        \(Q = 2K_0\tau_e^2\) the thermostat mass (\(\tau_e\) converted
    ///        from fs to a.u. time) — the bookkeeping term that keeps the total
    ///        energy conserved while the thermostat is acting.
    /// @return \(E_{\mathrm{therm}}\) [Hartree]; exactly 0 when the thermostat
    ///         is off.
    [[nodiscard]] double thermostat_energy_ha() const { return e_therm_ha_; }

    /// @brief Nosé–Hoover friction variable \(\xi\) (positive = damping
    ///        \(\dot C\), negative = pumping it).
    /// @return \(\xi\) [a.u. time\(^{-1}\)]; 0 when the thermostat is off.
    [[nodiscard]] double xi() const { return xi_; }

    /// @brief Nosé–Hoover thermostat coordinate \(\eta = \int\xi\,dt\).
    /// @return \(\eta\) (dimensionless log-scale factor); 0 when the
    ///         thermostat is off.
    [[nodiscard]] double eta() const { return eta_; }

    /// @brief Position-RATTLE iterations used by the last `advance`.
    /// @return Iteration count (dimensionless); 0 at rest or after `seed`.
    [[nodiscard]] int last_position_iters() const { return last_pos_iters_; }

    /// @brief Largest absolute entry of the constraint residual
    ///        \(C^\top S C - I\) (an entrywise max-norm, **not** the induced
    ///        \(\infty\)-norm) after the last position stage.
    /// @return Residual (dimensionless); 0 after `seed`. `advance` throws when
    ///         it would exceed 1e-8.
    [[nodiscard]] double last_constraint_residual() const { return last_sigma_inf_; }

    /// @brief Seed the propagator at rest: \(C = C_{\mathrm{occ}}\), \(\dot C = 0\),
    ///        \(T_e = 0\). Resets the Nosé–Hoover state (\(\xi = \eta = 0\)).
    /// @param C_occ Occupied coefficients [n_b × n_occ] (dimensionless),
    ///        S-orthonormal at the seed geometry (\(C^\top S C = I\)) —
    ///        typically the converged coefficients of a cold SCF solve.
    /// @throws std::invalid_argument when `C_occ` is empty.
    void seed(const linalg::RealMatrix& C_occ);

    /// @brief Seed with a prescribed electronic velocity (restart / tests).
    ///        Resets the Nosé–Hoover state and immediately reports \(T_e\)
    ///        (and \(E_{\mathrm{therm}}\)) for the supplied \(\dot C\).
    /// @param C_occ Occupied coefficients [n_b × n_occ] (dimensionless).
    /// @param Cdot_occ Electronic velocity [a.u. time\(^{-1}\)], same shape as
    ///        `C_occ`.
    /// @throws std::invalid_argument on empty / shape mismatch.
    void seed(const linalg::RealMatrix& C_occ, const linalg::RealMatrix& Cdot_occ);

    /// @brief Re-orthonormalize \(C\) under a new metric \(S\) (nuclei moved)
    ///        and project \(\dot C\) onto the velocity constraint manifold.
    ///
    /// A geometry change is not a dynamics step: \(C\) is Löwdin-transported
    /// (\(C \leftarrow C\,(C^\top S C)^{-1/2}\)) and \(\dot C\) is
    /// velocity-RATTLE projected against the new \(S\), without advancing time.
    /// \(T_e\) is recomputed from the projected \(\dot C\).
    /// @param S Overlap at the current geometry, \(n_b \times n_b\)
    ///        (dimensionless).
    /// @throws std::logic_error before `seed`.
    /// @throws std::invalid_argument when `S` does not match \(n_b\).
    /// @note A singular overlap metric is **not** diagnosed here: the real
    ///       `linalg::lowdin_orthonormalize` propagates non-finite entries
    ///       instead of throwing (its complex twin does throw).
    void align_to_overlap(const linalg::RealMatrix& S);

    /// @brief One electronic velocity-Verlet step with RATTLE (pos + vel),
    ///        optionally wrapped by Nosé–Hoover half-steps.
    ///
    /// Uses the S-tangent force
    /// \(F = -(I-SC C^\top)(2\cdot\mathrm{occ}\,H C)\) [Hartree] and
    /// \(\Delta t\) converted from fs to a.u. time. Closed-shell RKS uses
    /// default `occ = 2` (factor 4); each UKS spin channel uses `occ = 1`.
    /// Exactly one \(H\) evaluation per step: both velocity half-kicks use the
    /// same \(F\), and the half-step velocity is redefined from the
    /// constraint-corrected displacement \((C' - C)/\Delta t\) (Andersen).
    ///
    /// @param H KS matrix at the current density [Hartree], \(n_b \times n_b\).
    /// @param S Overlap matrix at the current geometry, \(n_b \times n_b\)
    ///        (dimensionless).
    /// @param dt_fs Timestep [fs] — must match the nuclear integrator dt.
    /// @param occ Orbital occupation (dimensionless; 2 closed-shell RKS,
    ///        1 per UKS spin channel).
    /// @throws std::logic_error before `seed`.
    /// @throws std::invalid_argument on non-positive dt/occ or shape
    ///         mismatch.
    /// @throws std::runtime_error when the position-RATTLE residual stays above
    ///         1e-8, or when the Nosé–Hoover half-step produces a non-finite
    ///         velocity-rescaling factor.
    void advance(const linalg::RealMatrix& H, const linalg::RealMatrix& S, double dt_fs, double occ = 2.0);

    /// @brief Drop electronic history (geometry discontinuity / restart):
    ///        clears \(C\), \(\dot C\), the energies and the Nosé–Hoover state,
    ///        so `ready()` is false again and a fresh `seed` is required.
    void reset();

  private:
    /// One NH half-step of length `dt_half_au` [a.u. time] using current Te.
    void nh_half_step(double dt_half_au);
    /// Recompute \(T_e\) and \(E_{\mathrm{therm}}\) from state.
    void update_energies();

    double mu_ = 400.0;           ///< fictitious mass [a.u.].
    linalg::RealMatrix C_;        ///< occupied coefficients
    linalg::RealMatrix Cdot_;     ///< electronic velocity
    double ke_ha_ = 0.0;          ///< last T_e [Hartree]
    double e_therm_ha_ = 0.0;     ///< last E_therm [Hartree]
    double xi_ = 0.0;             ///< NH friction
    double eta_ = 0.0;            ///< NH coordinate
    int last_pos_iters_ = 0;      ///< last position-RATTLE iteration count
    double last_sigma_inf_ = 0.0; ///< last ‖σ‖_∞
    bool ready_ = false;
    std::optional<ElectronicThermostat> thermostat_; ///< Nosé–Hoover control of T_e.
};

/// @brief Car–Parrinello propagator on complex Bloch occupied coefficients
///        (one instance per sampled k-point).
///
/// Hermitian generalization of `Cpmd` for multi-k RKS: the constraint is
/// \(C^\dagger S C = I\) with \(\dagger\) the conjugate transpose, and velocity
/// RATTLE removes \(\mathrm{Herm}(C^\dagger S \dot C)\) instead of the real
/// symmetric part. Lifecycle mirrors `Cpmd`: construct with \(\mu > 0\), `seed`
/// after a cold (from-scratch) multi-k SCF solve, then call
/// `advance(H_k, S_k, dt_fs)` once per MD force step, after the Kohn–Sham matrix
/// at this k-point has been built at the current density.
///
/// The thermostat acts exactly as in `Cpmd` (same Nosé–Hoover
/// half-steps); with real-valued inputs the complex propagator reproduces
/// `Cpmd` exactly (Γ-limit solver identity, unit-pinned). The GPW consumer
/// engages one thermostatted instance per (k, σ) channel.
class CpmdCplx
{
  public:
    /// @brief Construct with the fictitious electronic mass.
    /// @param mu_au Fictitious mass \(\mu\) [a.u., in units of the electron
    ///        mass]. Typical CPMD values are \(10^2\)–\(10^3\). Default 400.
    /// @throws std::invalid_argument when mu_au ≤ 0 or non-finite.
    explicit CpmdCplx(double mu_au = 400.0);

    /// @brief Fictitious electronic mass \(\mu\).
    /// @return \(\mu\) [a.u., electron-mass units]; always > 0.
    [[nodiscard]] double mu() const { return mu_; }

    /// @brief Whether occupied Bloch coefficients have been seeded.
    /// @return true once `seed` has run and `advance` may be called.
    [[nodiscard]] bool ready() const { return ready_; }

    /// @brief Control the fictitious \(T_e\) at this
    ///        (k, σ) channel (see the class note above) with a Nosé–Hoover
    ///        thermostat. Without this call the electrons run at constant energy.
    ///        Restarts the thermostat variables (\(\xi = \eta = 0\)).
    /// @param thermostat Target \(K_0\) and coupling time \(\tau_e\).
    void set_thermostat(ElectronicThermostat thermostat);
    /// @brief The Nosé–Hoover thermostat; empty when the electrons run freely.
    [[nodiscard]] const std::optional<ElectronicThermostat>& thermostat() const { return thermostat_; }

    /// @brief Occupied Bloch coefficients \(C_k\) (\(n_b \times n_{\mathrm{occ}}\),
    ///        dimensionless).
    /// @throws std::logic_error before `seed`.
    [[nodiscard]] const linalg::CplxMatrix& C() const;

    /// @brief Electronic velocity \(\dot C_k\) (\(n_b \times n_{\mathrm{occ}}\),
    ///        [a.u. time\(^{-1}\)]).
    /// @throws std::logic_error before `seed`.
    [[nodiscard]] const linalg::CplxMatrix& Cdot() const;

    /// @brief Electronic kinetic energy of **this** k-point,
    ///        \(T_e^{(k)} = \frac12\mu\sum_i\lVert\dot c_i\rVert^2\) (Frobenius
    ///        norm over the complex columns of \(\dot C\)).
    /// @return \(T_e^{(k)}\) [Hartree] from the last `advance`; 0 after a rest
    ///         seed. The consumer forms the total as \(\sum_k w_k T_e^{(k)}\).
    [[nodiscard]] double kinetic_ha() const { return ke_ha_; }

    /// @brief Nosé–Hoover thermostat energy
    ///        \(E_{\mathrm{therm}} = \frac12 Q\xi^2 + 2K_0\eta\),
    ///        \(Q = 2K_0\tau_e^2\) (\(\tau_e\) in a.u. time).
    /// @return \(E_{\mathrm{therm}}\) [Hartree]; exactly 0 when the thermostat
    ///         is off.
    [[nodiscard]] double thermostat_energy_ha() const { return e_therm_ha_; }

    /// @brief Nosé–Hoover friction variable \(\xi\).
    /// @return \(\xi\) [a.u. time\(^{-1}\)]; 0 when the thermostat is off.
    [[nodiscard]] double xi() const { return xi_; }

    /// @brief Nosé–Hoover thermostat coordinate \(\eta = \int\xi\,dt\).
    /// @return \(\eta\) (dimensionless); 0 when the thermostat is off.
    [[nodiscard]] double eta() const { return eta_; }

    /// @brief Position-RATTLE iterations used by the last `advance`.
    /// @return Iteration count (dimensionless); 0 at rest or after `seed`.
    [[nodiscard]] int last_position_iters() const { return last_pos_iters_; }

    /// @brief Largest absolute entry of \(C^\dagger S C - I\) (entrywise
    ///        max-norm, **not** the induced \(\infty\)-norm) after the last
    ///        position stage.
    /// @return Residual (dimensionless); 0 after `seed`. `advance` throws when
    ///         it would exceed 1e-8.
    [[nodiscard]] double last_constraint_residual() const { return last_sigma_inf_; }

    /// @brief Seed at rest: \(C = C_{\mathrm{occ}}\), \(\dot C = 0\),
    ///        \(T_e = 0\); resets the Nosé–Hoover state.
    /// @param C_occ Occupied Bloch block [nb × n_occ] (dimensionless),
    ///        S-orthonormal at the seed geometry (\(C^\dagger S C = I\)).
    /// @throws std::invalid_argument when empty.
    void seed(const linalg::CplxMatrix& C_occ);

    /// @brief Seed with a prescribed electronic velocity (restart / tests);
    ///        reports \(T_e\) for the supplied \(\dot C\) immediately.
    /// @param C_occ Occupied Bloch block [nb × n_occ] (dimensionless).
    /// @param Cdot_occ Electronic velocity [a.u. time\(^{-1}\)], same shape as
    ///        `C_occ`.
    /// @throws std::invalid_argument on empty / shape mismatch.
    void seed(const linalg::CplxMatrix& C_occ, const linalg::CplxMatrix& Cdot_occ);

    /// @brief Löwdin-transport \(C\) under a new \(S_k\) and velocity-project
    ///        \(\dot C\) — the geometry-change (not time-step) update.
    ///
    /// \(C \leftarrow C\,(C^\dagger S C)^{-1/2}\), then velocity RATTLE against
    /// the new metric; \(T_e\) is recomputed from the projected \(\dot C\).
    /// @param S Hermitian overlap at the current geometry, nb × nb
    ///        (dimensionless).
    /// @throws std::logic_error before `seed`.
    /// @throws std::invalid_argument when `S` does not match \(n_b\).
    /// @throws std::runtime_error on a non-positive overlap-metric eigenvalue
    ///         (from `linalg::lowdin_orthonormalize_k`).
    void align_to_overlap(const linalg::CplxMatrix& S);

    /// @brief One electronic velocity-Verlet (VV) + RATTLE step on complex
    ///        Hermitian \(H, S\), optionally wrapped by Nosé–Hoover half-steps.
    ///
    /// Same scheme as `Cpmd::advance` with the Hermitian force
    /// \(F = -(I - S C C^\dagger)(2\cdot\mathrm{occ}\,H C)\) [Hartree]
    /// (`linalg::band_gradient_k`) and a single \(H\) evaluation per step.
    /// @param H KS matrix at this \(k\) [Hartree], nb × nb Hermitian.
    /// @param S Overlap at this \(k\), nb × nb Hermitian (dimensionless).
    /// @param dt_fs Timestep [fs] — must match the nuclear VV dt.
    /// @param occ Orbital occupation (dimensionless; 2 for closed-shell RKS).
    /// @throws std::logic_error before `seed`.
    /// @throws std::invalid_argument on non-positive dt/occ or shape
    ///         mismatch.
    /// @throws std::runtime_error when the position-RATTLE residual stays above
    ///         1e-8, or when the Nosé–Hoover half-step produces a non-finite
    ///         velocity-rescaling factor.
    void advance(const linalg::CplxMatrix& H, const linalg::CplxMatrix& S, double dt_fs, double occ = 2.0);

    /// @brief Drop electronic history (geometry discontinuity / restart):
    ///        `ready()` becomes false and a fresh `seed` is required.
    void reset();

  private:
    void nh_half_step(double dt_half_au);
    void update_energies();

    double mu_ = 400.0;
    linalg::CplxMatrix C_;
    linalg::CplxMatrix Cdot_;
    double ke_ha_ = 0.0;
    double e_therm_ha_ = 0.0;
    double xi_ = 0.0;
    double eta_ = 0.0;
    int last_pos_iters_ = 0;
    double last_sigma_inf_ = 0.0;
    bool ready_ = false;
    std::optional<ElectronicThermostat> thermostat_; ///< Nosé–Hoover control of T_e.
};

} // namespace ATV::cpu::electronic
