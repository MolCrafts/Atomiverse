/// @brief End-of-step electrode charges for local CUDA MD.
#pragma once
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/observer.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"

namespace ATV::python
{
struct ElectrodeBoundary;
template <class Charge>
struct ElectrodeAttachments;
} // namespace ATV::python

namespace ATV::cuda
{
namespace internal
{
struct ElectrodeCapture
{
    BigInt* labels;
    double* values;
    BigInt first;
    std::size_t capacity, completed;
};
} // namespace internal

/// @brief Sum current owned charges in requested type order, available after retrieval.
class ElectrodeChargeObserver final : public Observer
{
  public:
    /// @brief Select electrodes by distinct atom type.
    /// @param electrode_types Nonempty list of type IDs.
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

    /// @brief Number of requested groups.
    /// @return Group count.
    [[nodiscard]] std::size_t n_electrodes() const { return types_.size(); }
    /// @brief Look up an electrode.
    /// @param e Zero-based index.
    /// @return Atom type ID.
    [[nodiscard]] int electrode_type(std::size_t e) const { return types_.at(e); }
    /// @brief Query one total.
    /// @param e Zero-based index.
    /// @return Last charge in driver units.
    [[nodiscard]] double total_charge(std::size_t e) const { return totals_.at(e); }
    /// @brief Query all totals.
    /// @return Last charges in driver units, in request order.
    [[nodiscard]] const std::vector<double>& total_charges() const { return totals_; }

    [[nodiscard]] std::string name() const override { return "electrode_charge"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +40)};
    }
    void build(const BuildContext& /*ctx*/) override;
    void setup_output(const LaunchContext& /*ctx*/) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

  private:
    friend struct ATV::python::ElectrodeAttachments<ElectrodeChargeObserver>;
    friend struct ATV::python::ElectrodeBoundary;
    BigInt every_;
    std::vector<BigInt> steps_;
    std::vector<double> charges_;
    std::size_t budget_ = 0;
    thrust::device_vector<internal::ElectrodeCapture> capture_;
    thrust::device_vector<BigInt> labels_;
    thrust::device_vector<double> values_;
    std::vector<int> types_;
    std::vector<double> totals_;
    thrust::device_vector<int2> lookup_;
    thrust::device_vector<double> sums_, fixed_;
    const StorageReal* fixed_input_ = nullptr;
};
} // namespace ATV::cuda
