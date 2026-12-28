/// @file cpu/planewave/internal/xc_builder.h
/// @brief internal::XCBuilder — XC potential on the FFT grid via evaluate_xc.
///
/// Facade-private step helper owned by `cpu::pw::PW`. NOT a
/// `cpu::Component` subclass and never registered into a Plan.
///
/// Supports LDA (`XCType::LSDA`) and true GGA (`XCType::PBE` and other
/// `is_gga` functionals): spectral \(\nabla\rho\) from \(\rho(G)\), pointwise
/// `evaluate_xc`, and the closed-shell divergence term in \(v_{\mathrm{xc}}\).
/// Calling PBE with \(\sigma=0\) (LDA-limit) is **not** the production GGA
/// path.
///
/// Collinear spin (`step_spin`) uses the same true spin-GGA form as GPW
/// `xc_grid_gga_spin`: \(\sigma_{\sigma\sigma'}=(\nabla\rho_\sigma)\cdot(\nabla\rho_{\sigma'})\)
/// with spectral \(\nabla\rho_\sigma\), and
/// \(v_\sigma = v_{\rho_\sigma} - \nabla\cdot(2 v_{\sigma_{\sigma\sigma}}\nabla\rho_\sigma
/// + v_{\sigma_{\uparrow\downarrow}}\nabla\rho_{\bar\sigma})\).
#pragma once

#include "atomiverse/cpu/device/fft_buffer.h"
#include "atomiverse/cpu/planewave/internal/pw_workspace.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include <array>
#include <complex>
#include <memory>
#include <span>
#include <vector>

namespace ATV::cpu::pw
{
class PW;
namespace internal
{

/// @brief Computes V_xc(r), E_xc, and V_xc(G) from ρ(G).
///
/// FFTs ρ(G) → ρ(r), evaluates the XC functional pointwise (with spectral
/// density gradients for GGA), then FFTs V_xc(r) → V_xc(G).
/// Automatic quadrature uses 3/2 padding for LDA and 3x padding for GGA,
/// with the weighted adjoint Fourier projection back to the unchanged density
/// G-sphere. These fixed integration grids reduce nonlinear quadrature aliasing;
/// they are not a universal error bound for every density. Scratch is
/// allocated in `prepare()`; `step()` performs no heap allocation beyond
/// workspace array resizes already owned by `PWWorkspace`.
class XCBuilder
{
    bool rounded_pw92_;

  public:
    /// @brief Select the PW92 coefficients for all quadratures and responses.
    explicit XCBuilder(bool rounded_pw92 = false) : rounded_pw92_(rounded_pw92) {}

    /// @brief Reserve fixed LDA/GGA XC quadrature plans and shared scratch (idempotent).
    /// @param ws Plane-wave workspace (grid dims must be final).
    void prepare(const PWWorkspace& ws);

    /// @brief Quadrature grid of a restricted GGA step: `full` (the padded
    ///        GGA grid) or `predictor` (the smaller LDA grid, for
    ///        non-accepting SCF predictor sweeps only).
    enum class Quadrature
    {
        full,
        predictor
    };

    /// @brief Compute coarse `ws.V_xc_r`, `ws.E_xc`, and `ws.V_xc_G`.
    /// @param ws Plane-wave workspace [ρ in Bohr⁻³, V/E in Hartree].
    /// @param xc Functional selector (`LSDA` = local; `PBE` = true GGA).
    /// @param quadrature Only non-accepting SCF predictors may use the
    /// smaller LDA grid for GGA. The functional and gradients are unchanged.
    void step(PWWorkspace& ws, cpu::xc::XCType xc = cpu::xc::XCType::PBE, Quadrature quadrature = Quadrature::full);

    /// @brief Select the signed-density prescription for the next spin steps.
    /// @param method Current PW settings, including smearing order.
    void configure_spin(const PW& method);

    /// @brief Collinear spin XC from `ws.rho_spin_G[0/1]`.
    ///        Writes `V_xc_spin_G`, `E_xc`, and `e_xc_int_spin`.
    ///        GGA functionals use true collinear spin-GGA (spectral ∇ρ_σ);
    ///        `XCType::LSDA` remains local-only.
    /// @param ws Plane-wave workspace [ρ_σ in Bohr⁻³, V/E in Hartree].
    /// @param xc Functional selector (default true GGA PBE).
    /// @param endpoint PBE point convention before local masking. Explicit
    ///        LowDensity overrides the signed MP1 prescription.
    void step_spin(PWWorkspace& ws, cpu::xc::XCType xc = cpu::xc::XCType::PBE,
                   ATV::electronic::PbeEndpoint endpoint = ATV::electronic::PbeEndpoint::Native);

    /// Physical Fourier inputs and preallocated coarse-grid response output.
    struct ResponseChannel
    {
        std::span<const std::complex<AccReal>> reference;
        std::span<const std::complex<AccReal>> variation;
        std::span<AccReal> potential;
    };
    /// Central difference of the same fixed-grid potential, with caller's
    /// unchanged epsilon. One channel denotes total restricted density; two
    /// denote independent alpha/beta densities. Does not mutate accepted ws.
    void response(const PWWorkspace& ws, cpu::xc::XCType xc, std::span<const ResponseChannel> channels,
                  AccReal epsilon);

    /// Extensive XC virial W=-dE_xc/dstrain [Ha], xx,yy,zz,xy,xz,yz,
    /// from the last completed ordinary step/step_spin at that evaluation's
    /// geometry and exact padded quadrature. Not the total PW stress.
    /// prepare/response and incomplete evaluations preserve this value.
    [[nodiscard]] const std::array<AccReal, 6>& virial_ha() const { return virial_ha_; }

  private:
    bool signed_spin_ = false;
    std::array<AccReal, 6> virial_ha_{};
    /// Shape-only pruned plans: only density-sphere modes enter or leave a
    /// quadrature grid, so the y/z passes skip empty columns and sticks.
    /// Physical G vectors and cell volume are read each call.
    std::unique_ptr<PrunedFFT3D> local_quadrature_fft_;
    std::unique_ptr<PrunedFFT3D> gradient_quadrature_fft_;
    device::FftBuffer<AccReal> restricted_vxc_r_;
    void check_prepared(const PWWorkspace& ws) const;
    void project_to_base(const PWWorkspace& ws, const xt::xarray<std::complex<AccReal>>& potential,
                         std::span<AccReal> output);
    void cache_response_reference(const PWWorkspace& ws, cpu::xc::XCType xc, std::span<const ResponseChannel> channels);
    // Fixed reference fields are interpolated once. Keys contain physical
    // coefficients/modes/metric and quadrature shape, never workspace pointers.
    int response_channels_ = 0;
    std::array<int, 3> response_shape_{};
    std::array<std::vector<std::complex<AccReal>>, 2> response_reference_;
    std::vector<int> response_h_, response_k_, response_l_;
    std::vector<Vec3> response_metric_;
    std::array<device::FftBuffer<AccReal>, 2> response_density_;
    std::array<std::array<device::FftBuffer<AccReal>, 3>, 2> response_gradient_;
    std::array<xt::xarray<std::complex<AccReal>>, 2> response_potential_G_;
    std::array<device::FftBuffer<fftw_complex>, 4> field_half_;
    device::FftBuffer<AccReal> rho_r_;
    device::FftBuffer<AccReal> point_energy_; // per-point e_xc before the sum
    // GGA scratch (sized in prepare; unused for pure LDA).
    // Restricted step + spin-up channel of step_spin reuse these three.
    device::FftBuffer<AccReal> grad_x_;
    device::FftBuffer<AccReal> grad_y_;
    device::FftBuffer<AccReal> grad_z_;
    device::FftBuffer<AccReal> flux_x_;
    device::FftBuffer<AccReal> flux_y_;
    device::FftBuffer<AccReal> flux_z_;
    // Collinear spin real-space densities / potentials.
    device::FftBuffer<AccReal> rho_up_r_;
    device::FftBuffer<AccReal> rho_dn_r_;
    device::FftBuffer<AccReal> vxc_up_r_;
    device::FftBuffer<AccReal> vxc_dn_r_;
    // Spin-GGA: down-channel gradients and both-channel fluxes for div.
    device::FftBuffer<AccReal> grad_dn_x_;
    device::FftBuffer<AccReal> grad_dn_y_;
    device::FftBuffer<AccReal> grad_dn_z_;
    device::FftBuffer<AccReal> flux_dn_x_;
    device::FftBuffer<AccReal> flux_dn_y_;
    device::FftBuffer<AccReal> flux_dn_z_;
};

/// @brief Smaller-grid PBE predictor for the non-accepting sweeps of a
///        restricted smeared SCF.
///
/// While bands are still solved loosely, PBE is evaluated on the LDA
/// quadrature grid (XCBuilder::Quadrature::predictor). Once the unmixed
/// density residual reaches kAnchorResidual, the full-minus-predictor energy
/// is linearized at that density: the step evaluates both grids, keeps the
/// full result, and stores ΔE₀ = E_full − E_pred − Ω Σ_G ρ*(G) ΔV(G) and
/// ΔV = V_full − V_pred. Later predictor steps add ΔE₀ + Ω Σ_G ρ* ΔV and ΔV,
/// exact at the anchoring density and first-order accurate near it. The
/// predictor switches off for good once the band solve reaches its final
/// target or half the SCF budget is spent; the SCF test rejects any sweep
/// that ran it, so it changes the path to convergence, never the result.
class XcPredictor
{
  public:
    /// @brief Unmixed density L2 residual below which the correction is
    ///        anchored (dimensionless). Policy: the linearization error is
    ///        second order in the density change after anchoring.
    static constexpr AccReal kAnchorResidual = static_cast<AccReal>(1e-7);

    /// @brief Start a predictor for one SCF run.
    /// @param enabled Whether predictor sweeps are admitted (PBE only, no
    ///        user stage or criterion that could accept an iterate).
    /// @param max_iter SCF iteration budget; the predictor stops at
    ///        max_iter / 2 to reserve the rest for full-grid refinement.
    XcPredictor(bool enabled, int max_iter);

    /// @brief Whether the next XC step runs on the predictor grid.
    /// @return true while predictor sweeps remain admitted.
    [[nodiscard]] bool active() const noexcept { return active_; }

    /// @brief Fill ws.V_xc_G, ws.V_xc_r and ws.E_xc for the current density.
    /// @param builder Prepared XC builder for `ws`.
    /// @param ws Workspace with rho_G and omega [Bohr³].
    /// @param xc Functional (restricted).
    void step(XCBuilder& builder, PWWorkspace& ws, cpu::xc::XCType xc);

    /// @brief Update the schedule after one SCF iteration.
    /// @param iteration Zero-based index of the iteration just finished.
    /// @param residual Its unmixed density L2 residual (dimensionless).
    /// @param final_bands Whether the next band solve uses the final target.
    void advance(int iteration, AccReal residual, bool final_bands);

  private:
    bool active_;
    int stop_iteration_;
    bool anchor_ = false;
    std::vector<std::complex<AccReal>> delta_v_;
    AccReal energy_offset_ = 0;
};

} // namespace internal
} // namespace ATV::cpu::pw
