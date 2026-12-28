/// @file cpu/gpw/gpw_evaluator.h
/// @brief GPWEvaluator — GPW DFT energy component for CPU drivers.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/gpw.h"
#include "atomiverse/cpu/component/timestep_protocol.h"
#include "atomiverse/cpu/electronic/aspc_predictor.h"
#include "atomiverse/cpu/electronic/cpmd.h"
#include "atomiverse/cpu/electronic/xl_bomd.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/molpy.hpp"

namespace ATV::cpu
{

namespace electronic
{
class CarParrinello;
class XlBomdForce;
class SecondGenCp;
} // namespace electronic

namespace gpw
{

/// @brief GPW energy / force / stress source for CPU drivers — the bind shell
///        around one `GpwDft`.
///
/// The method is the concrete `GpwDft` with its kinds and SCF parameters;
/// this component only adapts it to a Driver slot: it re-reads the
/// Frame each launch, accumulates energy / forces / stress onto the Frame,
/// and hosts the AIMD propagators (XL-BOMD, CPMD, second-gen CP) that
/// `electronic::XlBomdForce` / `CarParrinello` / `SecondGenCp` switch on.
/// There is no second copy of the method parameters here.
///
/// ```cpp
/// cpu::gpw::GpwDft dft{kinds, /*cutoff_ry=*/280.0, cpu::xc::XCType::PBE};
/// md.on(md::Phase::force).add(cpu::gpw::GPWEvaluator(std::move(dft),
///                                                    /*compute_forces=*/true));
/// ```
///
/// **Variable cell:** `launch()` re-targets the method to the frame's current
/// orthorhombic box on every call (`GpwDft` rebuilds all geometry-dependent
/// structure — grids, lattice images, S/T/Vpp — per call), so cell-relaxation
/// drivers may rescale `frame.box` between launches. The MO warm start
/// survives a cell change (the AO basis is geometry-independent in size).
///
/// **Timestep:** under `electronic::CarParrinello` the electronic propagation shares the
/// nuclear clock, so the evaluator is a `cpu::TimestepConsumer` — `cpu::md::MD`
/// pushes the integrator's dt [fs] at build time. There is no duplicated
/// timestep member to keep in sync (and no way to run CPMD outside an MD loop).
class GPWEvaluator : public cpu::GPW, public cpu::TimestepConsumer
{
  public:
    bool timestep_in_femtoseconds() const override { return true; }

    bool provides_force() const override { return compute_forces_; }

    /// @brief Whether a launch adds analytic forces to `kAtom_f*` [eV/Å].
    [[nodiscard]] bool compute_forces() const { return compute_forces_; }

    /// @brief Add the cell stress to the Frame's `kStress`, with the strain
    ///        step and the axes of the method.
    /// @param on Compute the stress when a launch asks for it. Default off.
    /// @param finite_difference Converge the SCF again at every strained cell
    ///        (`gpw_stress_fd`) instead of straining at the fixed density.
    /// @throws std::invalid_argument for Car–Parrinello dynamics, which has no
    ///         stress, and for finite differences with linearized XL-BOMD,
    ///         whose stress is that of the shadow functional.
    void set_compute_stress(bool on, bool finite_difference = false);
    /// @brief Whether a launch computes the cell stress.
    [[nodiscard]] bool compute_stress() const { return compute_stress_; }
    /// @brief Whether the stress comes from converged strained cells.
    [[nodiscard]] bool stress_use_fd() const { return stress_use_fd_; }

    /// @brief Bind one GPW method to a Driver slot.
    /// @param method Configured `GpwDft` (kinds + parameters; not yet built —
    ///        the evaluator builds it against the Frame at `build()`).
    /// @param compute_forces Enable analytic forces.
    explicit GPWEvaluator(GpwDft method, bool compute_forces = false)
        : compute_forces_(compute_forces), method_(std::move(method))
    {
    }

    /// @brief The bound method.
    GpwDft& method() { return method_; }
    /// @brief The bound method (read-only).
    const GpwDft& method() const { return method_; }

    std::string name() const override { return "gpw_evaluator"; }

    // ── Nuclear timestep, single-sourced from the MD integrator ──────────
    cpu::TimestepConsumer* as_timestep_consumer() override { return this; }
    /// @brief CPMD cannot run without the nuclear dt; BOMD/XL/SGCP do not
    ///        need it.
    /// @return True for Car–Parrinello dynamics.
    bool timestep_required() const override { return is_cpmd(); }
    /// @brief Receive the nuclear MD timestep [fs] (pushed before `build()`).
    ///
    /// The electronic RATTLE/Verlet step of Car–Parrinello MD must run on the
    /// SAME clock as the nuclei, so the value is the integrator's own dt — not
    /// a second copy the user has to keep in sync.
    /// @param dt_fs Nuclear MD timestep [fs].
    /// @throws std::invalid_argument when `dt_fs` is not finite and > 0.
    void set_timestep(double dt_fs) override;

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    double last_energy_hartree() const { return last_.e_total; }
    /// @brief ⟨S²⟩ from the last UKS run (0 for closed-shell).
    double last_s2() const { return last_.s2; }
    const GpwResult& last_result() const { return last_; }
    /// @brief Last stress Voigt [Hartree/Bohr³] when a launch computed it.
    const std::array<double, 6>& last_stress_ha_bohr3() const { return last_stress_ha_; }
    /// @brief Electronic kinetic energy \(T_e\) [eV] from the last CPMD
    ///        advance (0 without Car–Parrinello dynamics or before the first electronic step).
    double last_electronic_ke_ev() const { return last_te_ev_; }
    /// @brief Nosé–Hoover electronic thermostat energy \(E_{\mathrm{therm}}\)
    ///        [eV] from the last CPMD advance (0 when thermostat is off).
    double last_electronic_thermostat_ev() const { return last_etherm_ev_; }
    /// @brief Whether `electronic::CarParrinello` drives the orbitals.
    bool is_cpmd() const { return std::holds_alternative<CarParrinelloMode>(mode_); }
    /// @brief Whether `electronic::XlBomdForce` propagates the density.
    bool is_xl_bomd() const { return std::holds_alternative<XlBomdMode>(mode_); }
    /// @brief Dissipation order K of XL-BOMD; 0 without it.
    int xl_bomd_order() const { return is_xl_bomd() ? std::get<XlBomdMode>(mode_).order : 0; }

    // The wrappers choose the electronic dynamics.
    friend class electronic::CarParrinello;
    friend class electronic::XlBomdForce;
    friend class electronic::SecondGenCp;

  private:
    /// @brief Extended-Lagrangian BOMD: a propagated auxiliary density starts
    ///        every SCF. Needs diagonalization, not OT.
    struct XlBomdMode
    {
        int order; ///< Dissipation order K, 3 to 9 (Niklasson, Table I).
        /// @brief No SCF after the first step. The auxiliary density \(n\)
        ///        gives \(H[n]\), one diagonalization gives \(D = q[n]\), and
        ///        energy, forces and stress are those of the shadow functional
        ///        \(\mathcal{E}=\sum_k w_k\sum_\sigma\mathrm{Re}\,
        ///        \mathrm{Tr}[H^\sigma_k(D^\sigma_k-n^\sigma_k)]
        ///        +E_{\mathrm{KS}}[n]\).
        bool linearized;
    };

    /// @brief Car–Parrinello: occupied orbitals with a fictitious mass follow
    ///        the nuclei. One converged SCF seeds them; every later step is one
    ///        evaluation at fixed density. Needs diagonalization, not OT.
    struct CarParrinelloMode
    {
        double mu_au; ///< Fictitious mass \(\mu\) [electron masses].
        /// @brief Nosé–Hoover control of \(T_e\), one per spin and k point,
        ///        each with the full target.
        bool thermostat = false;
        double ekin_target_ha = 1e-5; ///< Target kinetic energy \(K_0\) [Hartree].
        double tau_e_fs = 50.0;       ///< Coupling time \(\tau_e\) [fs].
    };

    /// @brief Second-generation Car–Parrinello (Kühne et al., PRL 98, 066401
    ///        (2007)): an ASPC prediction of the density and a truncated SCF
    ///        that corrects it.
    struct SecondGenMode
    {
        int order;              ///< ASPC extrapolation order K (Kolafa 2004), >= 0.
        int corrector_max_iter; ///< SCF iterations of a predicted step, >= 1.
    };

    using Mode = std::variant<std::monostate, XlBomdMode, CarParrinelloMode, SecondGenMode>;

    /// @brief Choose the electronic dynamics; every one but plain XL-BOMD
    ///        needs forces and switches them on.
    /// @throws std::invalid_argument when this evaluator already has one, or
    ///         when the stress it was asked for does not exist in @p mode.
    void set_mode_(Mode mode);
    /// @brief Refuse a stress that @p mode does not have.
    static void check_stress_(const Mode& mode, bool on, bool finite_difference);

    /// @brief What one launch computes, and where.
    struct Step;
    /// @brief Start of an SCF; null means none.
    struct Guess
    {
        const linalg::RealMatrix* C = nullptr;
        const linalg::RealMatrix* P = nullptr;      ///< RKS total or UKS α.
        const linalg::RealMatrix* P_beta = nullptr; ///< UKS β.
        const std::vector<linalg::CplxMatrix>* P_k = nullptr;
        const std::vector<linalg::CplxMatrix>* P_k_beta = nullptr;
    };

    // One launch runs one of these; the suffix k marks the k-point path.
    void solve_(const Step& step);
    void car_parrinello_(const Step& step);
    void car_parrinello_k_(const Step& step);
    void second_gen_(const Step& step, const SecondGenMode& mode);
    void second_gen_k_(const Step& step, const SecondGenMode& mode);
    void shadow_(const Step& step);
    void shadow_k_(const Step& step);

    /// @brief Whether the orbitals of a converged SCF have been handed over.
    [[nodiscard]] bool car_parrinello_ready_() const;
    [[nodiscard]] bool car_parrinello_ready_k_() const;
    /// @brief Hand the occupied orbitals of `last_` to new propagators.
    void seed_car_parrinello_(const CarParrinelloMode& mode);
    void seed_car_parrinello_k_(const CarParrinelloMode& mode);
    /// @brief Best start of the next SCF. An initializing step does not read
    ///        the propagated densities.
    [[nodiscard]] Guess initial_guess_(bool initializing);
    /// @brief Move the auxiliary densities toward those of `last_`.
    void advance_xl_(const XlBomdMode& mode);

    /// @brief Forces of a converged result [Hartree/Bohr].
    [[nodiscard]] std::vector<std::array<double, 3>> forces_from_scf_(const GpwResult& scf) const;
    /// @brief Forces at the density of a truncated SCF, converged or not.
    [[nodiscard]] std::vector<std::array<double, 3>> forces_at_corrector_() const;
    [[nodiscard]] std::vector<std::array<double, 3>> second_gen_forces_() const;
    void add_energy_(cpu::Frame& frame) const;
    void add_stress_at_state_(cpu::Frame& frame);
    void publish_electronic_(cpu::Frame& frame, double kinetic_ha, double thermostat_ha);

    bool compute_forces_ = false;
    bool compute_stress_ = false;
    bool stress_use_fd_ = false;
    Mode mode_;
    /// Nuclear (and electronic) timestep [fs], pushed by the MD integrator
    /// through `set_timestep`. 0 = never pushed ⇒ `build()` refuses CPMD.
    double cpmd_dt_fs_ = 0.0;
    GpwResult last_{};
    GpwDft method_; ///< The one concrete method this shell binds.
    std::array<double, 6> last_stress_ha_{};
    /// XL-BOMD auxiliary-density propagator (engaged for XL-BOMD at Γ).
    /// RKS: total \(P\). UKS: \(P_\alpha\). Empty when multi-k XL is active.
    std::optional<electronic::XlBomd> xl_;
    /// XL-BOMD β-spin propagator (Γ-UKS only; empty for RKS / multi-k).
    std::optional<electronic::XlBomd> xl_beta_;
    /// Multi-k XL α (or RKS total): one complex propagator per sampled k
    /// (empty on Γ).
    std::vector<electronic::XlBomdCplx> xl_k_;
    /// Multi-k UKS XL β: one complex propagator per k (empty for RKS / Γ).
    std::vector<electronic::XlBomdCplx> xl_k_beta_;
    /// Scratch for multi-k XL `guess_P_k` (lifetime covers `calc_energy`).
    std::vector<linalg::CplxMatrix> xl_guess_p_k_;
    /// Scratch for multi-k UKS XL `guess_P_k_beta` (lifetime covers `calc_energy`).
    std::vector<linalg::CplxMatrix> xl_guess_p_k_beta_;
    /// CPMD electronic propagator (engaged for CPMD at Γ). RKS: total occ.
    /// UKS: α channel (occ=1). Empty when multi-k CPMD is active.
    std::optional<electronic::Cpmd> cpmd_;
    /// CPMD β-spin propagator (Γ-UKS only; empty for RKS / multi-k).
    std::optional<electronic::Cpmd> cpmd_beta_;
    /// Multi-k CPMD α (or RKS total): one complex propagator per sampled k
    /// (empty on Γ).
    std::vector<electronic::CpmdCplx> cpmd_k_;
    /// Multi-k UKS CPMD β: one complex propagator per k (empty for RKS / Γ /
    /// the `n_beta == 0` half-metal edge).
    std::vector<electronic::CpmdCplx> cpmd_k_beta_;
    /// Scratch multi-k densities for fixed-density CPMD eval (RKS total, or
    /// UKS α with occ 1).
    std::vector<linalg::CplxMatrix> cpmd_guess_p_k_;
    /// Scratch multi-k UKS β densities for the dual-spin fixed-density eval.
    std::vector<linalg::CplxMatrix> cpmd_guess_p_k_beta_;
    double last_te_ev_ = 0.0;     ///< last electronic KE [eV]
    double last_etherm_ev_ = 0.0; ///< last electronic NH energy [eV]
    /// Second-gen CP ASPC density history (engaged at Γ).
    /// RKS: total \(P\). UKS: \(P_\alpha\). Empty when multi-k SGCP is active.
    std::optional<electronic::ASPCPredictor> sgcp_aspc_;
    /// Second-gen CP β-spin ASPC (Γ-UKS only; empty for RKS / multi-k).
    std::optional<electronic::ASPCPredictor> sgcp_aspc_beta_;
    /// Scratch for ASPC → column-major `guess_P` (lifetime covers `calc_energy`).
    linalg::RealMatrix sgcp_guess_p_;
    /// Scratch for ASPC β → column-major `guess_P_beta` (UKS).
    linalg::RealMatrix sgcp_guess_p_beta_;
    /// Multi-k SGCP α (or RKS total): one complex ASPC per sampled k (empty on Γ).
    std::vector<electronic::ASPCPredictorCplx> sgcp_aspc_k_;
    /// Multi-k SGCP β: one complex ASPC per k (empty for RKS / Γ).
    std::vector<electronic::ASPCPredictorCplx> sgcp_aspc_k_beta_;
    /// Scratch for multi-k SGCP `guess_P_k` (lifetime covers `calc_energy`).
    std::vector<linalg::CplxMatrix> sgcp_guess_p_k_;
    /// Scratch for multi-k UKS SGCP `guess_P_k_beta`.
    std::vector<linalg::CplxMatrix> sgcp_guess_p_k_beta_;
};

} // namespace gpw
} // namespace ATV::cpu
