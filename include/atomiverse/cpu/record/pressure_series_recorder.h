/// @file cpu/record/pressure_series_recorder.h
/// @brief Reduced lab-frame pressure along an MD trajectory.
#pragma once

#include <array>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/recorder.h"

namespace ATV::cpu::md
{

/// @brief Write strain, six components of −P* and the current upper-triangular cell.
///
/// The force-phase virial and lab-frame kinetic tensor are extensive. Each
/// row uses the volume after deformation and the reference edges at build.
/// A comment after the column names records the run unit style and any
/// LJ reference identity, mass [kg], length [m] and energy [J].
/// Same-frame continuation keeps those edges and writes each step once.
class PressureSeries final : public cpu::Recorder
{
  public:
    /// @brief Configure a new trajectory file on rank zero.
    /// @param path Output path, replaced on a fresh build.
    /// @param every Positive stride [completed steps], starting at zero.
    /// @param epsilon_ev Positive energy scale [eV], with σ = 1 Å. Unscaled
    ///        LJ uses reduced energy and length throughout.
    /// @param direction Strain component, 0..5 for x, y, z, yz, xz, xy.
    PressureSeries(std::string path, int every, double epsilon_ev, int direction);

    [[nodiscard]] std::string name() const override { return "pressure_series"; }
    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] int frequency() const override { return every_; }
    [[nodiscard]] int frequency_phase() const override { return every_ - 1; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +10)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void setup_output(const cpu::LaunchContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;
    void destroy(const cpu::DestroyContext& ctx) override;

  private:
    std::string path_;
    int every_;
    double epsilon_ev_;
    int direction_;
    double length_scale_ = 1;
    double energy_scale_ = 1;
    std::array<double, 9> reference_{};
    std::optional<BigInt> last_step_;
    std::ofstream file_;

    [[nodiscard]] std::array<double, 9> cell_(const cpu::Frame& frame) const;
    void write_(const cpu::LaunchContext& ctx, BigInt step);
};

} // namespace ATV::cpu::md
