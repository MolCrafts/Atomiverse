/// @file cpu/observe/electrode_charge.h
/// @brief ElectrodeChargeObserver — per-electrode total charge Q.
///
/// E1 map §8: electrode charge time series. Frame-immutable Observer that
/// sums `kAtom_charge` over owned atoms whose `kAtom_type` matches each
/// electrode type id. Does **not** solve constant-potential charges — it
/// measures whatever is already on the Frame (fixed charges or a prior
/// const-pot Component).
///
/// Ref: Marin-Laflèche et al., JOSS 5, 2373 (2020), DOI 10.21105/joss.02373.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV
{
namespace python
{
template <class Charge>
struct ElectrodeAttachments;
}
namespace cpu
{

/// @brief Per-electrode total charge observer for classical MD electrodes.

///
/// Construct with one atom type id per electrode (order = electrode index).
/// Bind at MD `end_of_step` (default) after the charge source has written
/// `kAtom_charge`. Supply charges in the Frame's source units. Both
/// `total_charge` and `total_charges` report totals in the driver's run
/// units (coulombs for `si`, elementary charges for `metal`).
class ElectrodeChargeObserver : public Observer
{
  public:
    /// @brief Construct with one type id per electrode.
    /// @param electrode_types Atom type ids (one entry per electrode); must be
    ///        non-empty. Parallel-plate foothold: `{left_type, right_type}`.
    /// @param capture_every Step stride, zero disables retention.
    explicit ElectrodeChargeObserver(std::vector<int> electrode_types, BigInt capture_every = 0);

    /// @brief Reserve history before each native MD run.
    /// @param steps Upcoming step budget.
    /// @param continued Keep previous samples for the same trajectory.
    void prepare(BigInt steps, bool continued);

    /// @brief Captured step labels.
    /// @return Zero-based MD steps in chronological order.
    [[nodiscard]] const std::vector<BigInt>& sample_steps() const { return steps_; }

    /// @brief Retained totals.
    /// @return Row-major charges in run units, one column per requested type.
    [[nodiscard]] const std::vector<double>& sample_charges() const { return charges_; }

    /// @brief Component identifier.
    /// @return `"electrode_charge"`.
    [[nodiscard]] std::string name() const override { return "electrode_charge"; }

    /// @brief Default phase: end of MD step (after force / charge update).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +40)};
    }

    /// @brief Sum owned charges per electrode; publish members + meta.
    /// @param ctx Launch context (frame + optional domain decomposition).
    void launch(const LaunchContext& ctx) override;

    /// @brief Number of electrodes (size of the type list).
    [[nodiscard]] std::size_t n_electrodes() const { return electrode_types_.size(); }

    /// @brief Atom type id for electrode `e`.
    /// @param e Zero-based electrode index.
    /// @return Type id.
    [[nodiscard]] int electrode_type(std::size_t e) const { return electrode_types_.at(e); }

    /// @brief Total charge on electrode `e` from the last launch.
    /// @param e Electrode index.
    /// @return Total charge in the driver's run units.
    [[nodiscard]] double total_charge(std::size_t e) const { return totals_.at(e); }

    /// @brief All electrode totals from the last launch.
    /// @return Reference to the totals in the driver's run units, in electrode order.
    [[nodiscard]] const std::vector<double>& total_charges() const { return totals_; }

  private:
    friend struct ATV::python::ElectrodeAttachments<ElectrodeChargeObserver>;
    std::vector<int> electrode_types_;
    std::vector<double> totals_;
    std::vector<std::pair<int, std::size_t>> lookup_;
    BigInt every_;
    std::vector<BigInt> steps_;
    std::vector<double> charges_;
    std::size_t row_limit_ = 0;
};

} // namespace cpu
} // namespace ATV
