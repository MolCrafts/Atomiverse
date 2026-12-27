/// @file cpu/semiempirical/dftb3.h
/// @brief SCC-DFTB3 multi-element method (static in-tree SK tables, CPU).
#pragma once

#include <array>
#include <memory>
#include <string>

#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_3ob_hubbard_derivs.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace ATV {
namespace cpu {
namespace semiempirical {

/// @brief SCC-DFTB3 energy (+ optional analytic nuclear forces) for H/C/N/O.
///
/// Third-order self-consistent-charge DFTB (Gaus et al., J. Chem. Theory
/// Comput. **7**, 931 (2011), DOI 10.1021/ct100684s) on top of the
/// Elstner DFTB2 skeleton: electronic tight-binding + second-order SCC +
/// third-order charge fluctuation (\(U^{\mathrm{d}}\), \(\Gamma_{AB}\)) +
/// pair repulsive. Integrals, onsite energies and Hubbard \(U\) come from
/// static 3ob-3-1 or mio-style tables (no runtime
/// `.skf` parser, no public factory). Third-order Hubbard derivatives
/// \(U^{\mathrm d}=dU/dq\) are **not** in that table — they are explicit
/// `hubbard_du_ha` input
/// [Ha] (atomic units, as in DFTB+ HubbardDerivs / SpinConstants — NOT eV).
/// Supported Z: 1, 6, 7, 8; any other element or missing pair throws.
///
/// The SCC potential is the exact derivative
/// \f$V_A=\partial(E^{(2)}+E^{(3)})/\partial\Delta q_A\f$, so the band
/// energy double-counts by \f$E^{(2)}+2E^{(3)}\f$ (Euler:
/// \f$\sum_A\Delta q_A V_A = 2E^{(2)}+3E^{(3)}\f$). Both live in
/// `internal/dftb3_scc.h`.
///
/// Nuclear forces are the **closed-form** gradient at the converged SCC
/// density — Hellmann–Feynman \f$\partial H^0/\partial R\f$, Pulay
/// \f$-W\,\partial S/\partial R\f$ with the energy-weighted density
/// \f$W_{\mu\nu}=\sum_o n_o\varepsilon_o C_{\mu o}C_{\nu o}\f$, the SCC shift
/// on \f$\partial S/\partial R\f$, the fixed-Δq
/// \f$\partial(E^{(2)}+E^{(3)})/\partial R\f$ (both the \f$\gamma\f$ and the
/// non-symmetric \f$\Gamma\f$ radial derivatives), and the pair repulsive
/// gradient. Because \f$H=\partial E/\partial P\f$ exactly, the density is
/// stationary and no coupled-perturbed charge response is needed; gated
/// against re-SCC finite differences by
/// `regressions/semiempirical/dftb3/`. This is **not** a
/// finite-difference path: one SCC solve per force evaluation, not \f$6N+1\f$.
///
/// **ThreeOb:** The default cluster ignores the Frame cell. Select
/// DftbBoundary::lattice for full 3D Γ sampling, Ewald electrostatics,
/// image-summed orbitals and repulsion, and exponent-4 DampXH. Both use
/// neutral closed shells and publish gross Mulliken charges.
///
/// **MioSketch PBC:** Γ-point lattice-image walk for H⁰/S, γ/Γ, repulsive, and analytic
/// forces (same shape as DFTB2 MioSketch). Closed shell only; no multi-k,
/// no cell stress, no dispersion.
///
/// Frame positions, energies, charges and forces follow the run unit style.
/// The last_energy(), last_e2() and last_e3() diagnostics always use eV.
///
/// @code
///   cpu::semiempirical::DFTB3 dftb3{cpu::semiempirical::DftbSkSet::MioSketch};
///   dftb3.hubbard_du_ha = basis_data::k3obHubbardDerivsHa;
///   dftb3.with_forces = true;
///   eval.on(evaluate::Phase::evaluate).add(std::move(dftb3));
/// @endcode
class DFTB3 : public cpu::Semiempirical {
  public:
    /// @brief SCC residual tolerance on max |Δq| (dimensionless e).
    double scc_tol = 1e-8;
    /// @brief Maximum SCC iterations (dimensionless). Exhausting it throws.
    int max_scc = 50;
    /// @brief Anderson charge-mixing relaxation β ∈ (0,1] (dimensionless).
    ///
    /// ThreeOb starts at 0.65 and MioSketch at 0.3.
    double mix_beta;
    /// @brief When true, write forces F=−∇E in Frame units on launch (closed form).
    bool with_forces = true;

    /// @brief Whether the configured evaluator supplies nuclear forces.
    bool provides_force() const override { return with_forces; }

    /// @brief Static SK parameter set. Sentinel `Unset` — DFTB3 will not pick
    ///        one. `launch()` throws `std::invalid_argument` if left `Unset`.
    ///        Declare `DftbSkSet::MioSketch` (mixed-set warning: 3ob
    ///        \(U^{\mathrm d}\) on mio SK must not be labelled `oracle: dftb+`)
    ///        or `ThreeOb` (cluster or lattice, DampXH exponent 4).
    const DftbSkSet sk_set;

    /// @brief Per-Z DFTB3 Hubbard derivatives \(U^{\mathrm d}=dU/dq\)
    ///        [Ha] (atomic units, as in DFTB+ HubbardDerivs / SpinConstants — NOT eV).
    ///
    /// Index = atomic number \(Z\) (dimensionless). Zero / non-finite = unset.
    /// Required on `launch()` for every \(Z\) present in the Frame; missing
    /// \(Z\) throws `std::invalid_argument`.
    /// The published 3ob-3-1 table is `basis_data::k3obHubbardDerivsHa`.
    std::array<double, 96> hubbard_du_ha{};

    /// @brief ThreeOb uses a cluster by default. MioSketch retains its image sum.
    const DftbBoundary boundary;

    /// @brief DFTB3.
    /// @param sk_set Slater–Koster parameter set (`Unset` throws on evaluation).
    explicit DFTB3(DftbSkSet sk_set)
        : DFTB3(sk_set, sk_set == DftbSkSet::MioSketch
                            ? DftbBoundary::lattice
                            : DftbBoundary::cluster) {}

    /// @brief Select a 3ob cluster or three-dimensional Γ lattice with Ewald SCC.
    /// @param sk_set Slater–Koster set.
    /// @param boundary Spatial boundary. MioSketch only accepts lattice.
    DFTB3(DftbSkSet sk_set, DftbBoundary boundary)
        : mix_beta(sk_set == DftbSkSet::ThreeOb ? 0.65 : 0.3), sk_set(sk_set),
          boundary(boundary) {
        if ((boundary != DftbBoundary::cluster
             && boundary != DftbBoundary::lattice)
            || (sk_set == DftbSkSet::MioSketch
                && boundary != DftbBoundary::lattice))
            throw std::invalid_argument(
                "DFTB3: unsupported boundary for SK set");
    }

    /// @brief Component name token `"dftb3"` (dimensionless).
    std::string name() const override { return "dftb3"; }

    /// @brief Replace the energy and gross charges, preserving forces.
    /// @param frame Atomic numbers and positions in Frame units.
    /// @return Results on frame in its unit style.
    void run(Frame& frame);
    /// @brief Replace energy, gross charges and nuclear forces.
    /// @param frame Atomic numbers and positions in Frame units.
    /// @return Results on frame in its unit style.
    void forces(Frame& frame);

    /// @brief Prepare 3ob matrices, force scratch and the nested SCC plan.
    /// @param ctx Driver frame and parent runtime.
    void build(const BuildContext& ctx) override;

    /// @brief Release the 3ob plan and its storage.
    /// @param ctx Driver teardown context.
    void destroy(const DestroyContext& ctx) override;

    /// @brief One SCC-DFTB3 evaluation; adds `kEnergy` in Frame units.
    ///
    /// Optional: `with_forces` writes \(F=-\nabla E\) in Frame units.
    ///
    /// @param ctx Driver launch context (non-owning `frame` + services).
    /// @throws std::invalid_argument when `sk_set` is `Unset`, when
    ///         `hubbard_du_ha` is unset for a present \(Z\), when the Frame
    ///         is empty, or when `mix_beta` is out of range.
    /// @throws std::runtime_error on SCC nonconvergence.
    void launch(const LaunchContext& ctx) override;

    /// @brief Last electronic+repulsive energy [eV].
    double last_energy() const { return energy_; }

    /// @brief Last second-order SCC double-counting term \(E^{(2)}\) [eV].
    double last_e2() const { return e2_; }

    /// @brief Last third-order term \(E^{(3)}\) [eV].
    double last_e3() const { return e3_; }

    /// @brief SCC residual max|Δq_out − Δq_in| at exit [e]; below `scc_tol`
    ///        whenever `launch` returned (it throws otherwise).
    double last_scc_residual() const { return scc_residual_; }

    /// @brief SCC iterations the last solve took (dimensionless).
    int last_scc_iterations() const { return scc_iterations_; }

  private:
    struct Molecular;
    std::shared_ptr<Molecular> workspace_;
    void evaluate(Frame&, bool, bool, Runtime*);
    double molecular(Frame&, bool, bool);
    double energy_ = 0;
    double e2_ = 0;
    double e3_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
    bool warned_mixed_set_ = false;
};

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
