/// @file cpu/vibration/frequency_report.h
/// @brief cpu::vib::FrequencyReport — tab-separated vibrational-frequency
///        summary writer.
///
/// At `vib::Phase::end_of_step` on the finalize pass, this Recorder writes
/// one TSV row per mode (index, wavenumber, real/imaginary flag). The trailer
/// gives the total and imaginary mode counts. A full molecular calculation
/// also reports the zero-point energy, Gibbs terms and total entropy.
///
/// This component performs I/O only —
/// it computes nothing. All numbers come straight from the workspace.
///
/// An **empty path disables the report**: `launch()` returns without opening
/// anything. That is what lets a host choose "no file" explicitly instead of
/// writing into whatever directory the process happens to sit in — the Python
/// binding (`atomiverse.vibration.Hessian`) defaults to it for that reason.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/recorder.h"
#include "atomiverse/cpu/vibration/hessian_workspace.h"

namespace ATV::cpu::vib
{

/// @brief Recorder that writes the vibrational-frequency TSV summary.
///
/// I/O only; it writes no `cpu::Frame` field.
class FrequencyReport : public cpu::Recorder
{
  public:
    /// @brief Construct bound to a driver-owned workspace.
    /// @param ws   Non-owning pointer to the shared Hessian workspace.
    /// @param path Output TSV path (default `"frequencies.tsv"`); empty
    ///             disables the report entirely.
    explicit FrequencyReport(HessianWorkspace* ws, std::string path = "frequencies.tsv")
        : ws_(ws), path_(std::move(path))
    {
    }

    /// @brief Construct without a workspace (test-only role check).
    /// @param path Output TSV path.
    explicit FrequencyReport(std::string path) : ws_(nullptr), path_(std::move(path)) {}

    [[nodiscard]] std::string name() const override { return "vib_frequency_report"; }

    /* role via Recorder base */

    /// @brief Default binding: `vib::Phase::end_of_step` @ 0.
    /// @return Single binding placing this at the end-of-step phase.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::vib::Phase::end_of_step, 0)};
    }

    /// @brief Output TSV path.
    /// @return The configured output file path.
    [[nodiscard]] const std::string& path() const { return path_; }

    /// @brief Write the frequency TSV on the finalize pass.
    ///
    /// Writes once after both displacements of all D mobile coordinates.
    /// An empty path disables the report.
    ///
    /// @param ctx Launch context; `ctx.step` is the displacement index.
    void launch(const cpu::LaunchContext& ctx) override;

  private:
    HessianWorkspace* ws_; ///< Non-owning; driver-owned (may be null).
    std::string path_;     ///< Output TSV file path.
};

} // namespace ATV::cpu::vib
