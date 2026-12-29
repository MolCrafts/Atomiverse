/// @file cpu/semiempirical/dftb0.h
/// @brief Non-SCC DFTB (DFTB0) method — static in-tree SK tables, CPU.
#pragma once

#include <memory>
#include <string>

#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::semiempirical
{

/// @brief Non-SCC DFTB / DFTB0 energy (+ optional forces) for H/C/N/O.
///
/// Electronic tight-binding without self-consistent charge: Slater–Koster
/// H0/S from static in-tree tables, generalized eigen, band energy + pair
/// repulsive. Forces, when requested, are the closed-form non-SCC gradient
/// (Hellmann–Feynman + Pulay + repulsive) — not a finite difference, and
/// with no Hubbard / γ / Δq term (contrast @ref DFTB2). Tables:
/// all ordered H/C/N/O pairs from transcribed DFTB.org mio-1-1
/// (`basis_data/dftb_mio_sk_tables.h` via `internal/mio_sk_table.h` /
/// `MioSketchPair`). Supported Z: 1, 6, 7, 8; any other element throws.
///
/// For a homonuclear diatomic the Mulliken fluctuations vanish by symmetry, so
/// DFTB2 reduces to DFTB0 and both give the same energy. Frame values and
/// `last_energy()` use the units of the Frame [eV, Å without units].
///
/// @code
///   cpu::semiempirical::DFTB0 dftb0;
///   dftb0.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add_ref(dftb0);
/// @endcode
class DFTB0 : public cpu::Semiempirical, public cpu::QmEvaluator
{
  public:
    /// @brief Construct the neutral closed-shell mio-1-1 method.
    DFTB0();
    /// @brief Release the retained numerical workspace.
    ~DFTB0() override;
    DFTB0(const DFTB0&) = delete;
    DFTB0& operator=(const DFTB0&) = delete;
    /// @brief Transfer the method and its retained workspace.
    /// @param other Source method.
    DFTB0(DFTB0&& other) noexcept;
    /// @brief Transfer the method and its retained workspace.
    /// @param other Source method.
    /// @return This method.
    DFTB0& operator=(DFTB0&& other) noexcept;

    /// @brief Overwrite energy and charges; preserve existing forces.
    /// @param frame Input geometry and result destination.
    /// @return Total energy [Hartree]; no iterations.
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    /// @brief Evaluate energy and charges without modifying the input Frame.
    /// @param frame Input geometry; results remain on the method.
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame) override;
    /// @brief Overwrite energy, charges and analytic forces.
    /// @param frame Input geometry and result destination.
    void calc_forces(Frame& frame) override;

    [[nodiscard]] std::string name() const override { return "dftb0"; }
    /// @brief Allocate or rebuild scratch for the Frame's atom identities.
    /// @param ctx Parent build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate energy and requested forces; overwrite atomic charges.
    /// @param ctx Parent launch context.
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    void prepare(const BuildContext& qm_ctx) override { build(qm_ctx); }
    void evaluate(const LaunchContext& qm_ctx) override { launch(qm_ctx); }

  private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    void prepare_(const Frame& frame);
    void evaluate_(const Frame& frame, bool want_forces);
    void publish_(Frame& frame, bool want_forces, bool accumulate) const;
};

} // namespace ATV::cpu::semiempirical
