/// @file cpu/scf/dftd3.h
/// @brief Composable molecular D3(BJ), independent of density.
#pragma once
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include <array>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ATV::cpu::scf
{
/// @brief Physical dispersion result; Standalone Frame entries use eV and eV/Angstrom.
struct D3BJResult
{
    double energy = 0;                         ///< Dispersion energy [Hartree].
    std::vector<std::array<double, 3>> forces; ///< Negative gradient [Hartree/Bohr].
};

/// @brief Isolated D3(BJ) Potential; optional three-body ATM term.
/// Compose beside RKS/UKS with outer.on(phase).add_ref(d3).
/// Standalone mutable entries overwrite; mounted execution accumulates once.
class D3BJ final : public cpu::Potential, public NeighborConsumer
{
  public:
    /// @brief Construct with damping parameters; defaults are PBE-D3(BJ).
    /// For omegaB97M use D3BJ{1.0, 0.3908, 0.5660, 3.1280}.
    /// @param s6 C6 scale, dimensionless.
    /// @param s8 C8 scale, dimensionless.
    /// @param a1 BJ scale, dimensionless.
    /// @param a2 BJ offset [Bohr].
    /// @param cn_cutoff Coordination-number cutoff [Bohr], default 40.
    /// @param pair_cutoff Two-body cutoff [Bohr], default 60.
    /// @param s9 Nonnegative ATM scale, zero disables triples. Each edge is limited to 40 Bohr.
    explicit D3BJ(double s6 = 1.0, double s8 = 0.7875, double a1 = 0.4289, double a2 = 4.4407, double cn_cutoff = 40.0,
                  double pair_cutoff = 60.0, double s9 = 0);
    ~D3BJ() override;
    D3BJ(D3BJ&&) noexcept;
    D3BJ& operator=(D3BJ&&) = delete;
    D3BJ(const D3BJ&) = delete;
    D3BJ& operator=(const D3BJ&) = delete;

    /// @brief Evaluate without Frame mutation, using elemental Z and xyz [Angstrom].
    /// @param frame Isolated molecule; box ignored, elemental Z includes ECP atoms.
    /// @return Owned energy/force result [Hartree, Hartree/Bohr], valid until next call.
    const D3BJResult& calc_energy(const Frame& frame);
    /// @brief Evaluate and overwrite kEnergy [eV]; force columns unchanged.
    /// @param frame Isolated molecule [Angstrom, elemental Z].
    /// @return Owned physical result [Hartree, Hartree/Bohr].
    const D3BJResult& calc_energy(Frame& frame);
    /// @brief Evaluate and overwrite energy [eV] and negative gradient [eV/Angstrom].
    /// @param frame Isolated molecule [Angstrom, elemental Z].
    /// @return Owned physical result [Hartree, Hartree/Bohr].
    const D3BJResult& calc_forces(Frame& frame);

    /// @brief Three-body scale. @return Dimensionless ATM prefactor.
    [[nodiscard]] double s9() const { return s9_; }
    /// @brief Require a half list for mounted ATM. @return Consumer or null for two-body evaluation.
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return s9_ >= std::numeric_limits<double>::epsilon() ? this : nullptr;
    }
    /// @brief Coverage is checked after run units are known. @return No unit-independent cutoff hint.
    [[nodiscard]] AccReal neighbor_cutoff() const override { return 0; }
    /// @brief Component name. @return "d3bj".
    [[nodiscard]] std::string name() const override { return "d3bj"; }
    /// @brief Molecular evaluation requires every atom. @return true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Geometry-only evaluation can score reversible trials. @return true.
    [[nodiscard]] bool trial_invariant() const override { return true; }
    /// @brief Input changes are refreshed in setup. @return true.
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Allocate reusable workspace for the mounted Frame.
    /// @param ctx Parent-owned setup context.
    void build(const BuildContext& ctx) override;
    /// @brief Refresh workspace at a caller edit boundary.
    /// @param changes Changed fields. @param ctx Parent-owned setup context.
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    /// @brief Accumulate in run units; honor the parent's force request.
    /// @param ctx Parent-owned execution context.
    void launch(const LaunchContext& ctx) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const double s6_, s8_, a1_, a2_, cn_cutoff_, pair_cutoff_, s9_;
    void prepare_(const Frame& frame);
    void evaluate_(const Frame& frame, double to_bohr, const LaunchContext* mounted = nullptr);
    void publish_(Frame& frame, bool force, bool accumulate) const;
};
} // namespace ATV::cpu::scf
