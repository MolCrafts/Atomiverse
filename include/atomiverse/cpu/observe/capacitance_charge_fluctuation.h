/// @file cpu/observe/capacitance_charge_fluctuation.h
/// @brief CapacitanceChargeFluctuation — \(C\) from electrode charge moments.
///
/// Capacitance estimate for classical constant-potential electrodes, on the fly or as
/// post-processing. The Observer does not change the Frame; it samples the total electrode charge
/// \(Q = \sum_{i\in e_0} q_i\) at each launch and estimates
///
/// \[
/// C_{\mathrm{diff}} = \frac{\langle Q^2\rangle - \langle Q\rangle^2}{k_B T}
///   \qquad[\mathrm{e}/\mathrm{V}],
/// \]
///
/// and (when \(\Delta\Psi \ne 0\))
///
/// \[
/// C_{\mathrm{int}} = \frac{\langle Q\rangle}{\Delta\Psi}
///   \qquad[\mathrm{e}/\mathrm{V}].
/// \]
///
/// Does **not** solve constant-potential charges — it measures whatever is
/// already on the Frame. Primary electrode is type list index 0 (parallel-plate
/// left wall). Units: \(Q\) [e], \(T\) [K], \(\Psi\) [V], \(k_B\) from
/// boltz so \(k_B T\) [eV] and \(1\,e\cdot 1\,\mathrm{V}=1\,\mathrm{eV}\).
///
/// Refs: Limmer et al., J. Chem. Phys. 139, 184704 (2013); Scalfi et al., Phys.
/// Chem. Chem. Phys. 22, 10480 (2020); Marin-Laflèche et al., JOSS 5, 2373
/// (2020).
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/observer.h"

namespace ATV::cpu
{

/// @brief Running capacitance estimate from electrode charge fluctuations.
///
/// Construct with electrode type ids (index 0 = primary \(Q\)), temperature
/// [K], and optional applied potential difference \(\Delta\Psi\) [V] for the
/// integral route. Parameters are ctor args — no public Config bag.
class CapacitanceChargeFluctuation : public Observer
{
  public:
    /// @brief Construct capacitance / charge-fluctuation observer.
    /// @param electrode_types Non-empty list of distinct atom type ids; index 0 is primary \(Q\).
    /// @param temperature_K Finite temperature \(T\) [K] for \(k_B T\) (must be \(> 0\)).
    /// @param delta_psi_V Finite applied electrode potential difference \(\Delta\Psi\)
    ///        [V]; 0 disables integral capacitance (returns NaN).
    /// @throws std::invalid_argument for empty or repeated types, nonfinite inputs or \(T \le 0\).
    CapacitanceChargeFluctuation(std::vector<int> electrode_types, double temperature_K, double delta_psi_V = 0.0)
        : electrode_types_(std::move(electrode_types)), temperature_K_(temperature_K), delta_psi_V_(delta_psi_V)
    {
        if (electrode_types_.empty())
        {
            throw std::invalid_argument("CapacitanceChargeFluctuation: need at "
                                        "least one electrode type");
        }
        if (std::set<int>(electrode_types_.begin(), electrode_types_.end()).size() != electrode_types_.size())
            throw std::invalid_argument("CapacitanceChargeFluctuation requires distinct electrode types");
        if (!std::isfinite(temperature_K_) || temperature_K_ <= 0.0)
            throw std::invalid_argument("CapacitanceChargeFluctuation: temperature_K must be finite and > 0");
        if (!std::isfinite(delta_psi_V_))
            throw std::invalid_argument("CapacitanceChargeFluctuation: delta_psi_V must be finite");
        last_totals_.assign(electrode_types_.size(), 0.0);
    }

    /// @brief Component identifier.
    /// @return `"capacitance_charge_fluctuation"`.
    [[nodiscard]] std::string name() const override { return "capacitance_charge_fluctuation"; }

    /// @brief Default phase: end of MD step (after charge update).
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::end_of_step, +50)};
    }

    /// @brief Sample electrode \(Q\), update moments, publish members + meta.
    /// @param ctx Launch context (frame + optional domain decomposition).
    void launch(const LaunchContext& ctx) override;

    /// @brief Clear accumulated moments (keeps parameters).
    void reset()
    {
        n_samples_ = 0;
        mean_q_ = 0.0;
        m2_q_ = 0.0;
        last_c_diff_ = 0.0;
        last_c_int_ = std::numeric_limits<double>::quiet_NaN();
        last_totals_.assign(electrode_types_.size(), 0.0);
    }

    /// @brief Number of charge samples accumulated.
    /// @return Sample count \(N\).
    [[nodiscard]] std::size_t n_samples() const { return n_samples_; }

    /// @brief Temperature used for \(C_{\mathrm{diff}}\) [K].
    /// @return \(T\) [K].
    [[nodiscard]] double temperature() const { return temperature_K_; }

    /// @brief Applied \(\Delta\Psi\) [V] (0 if integral route disabled).
    /// @return \(\Delta\Psi\) [V].
    [[nodiscard]] double delta_psi() const { return delta_psi_V_; }

    /// @brief Number of electrodes (size of the type list).
    [[nodiscard]] std::size_t n_electrodes() const { return electrode_types_.size(); }

    /// @brief Atom type id for electrode `e`.
    /// @param e Electrode index.
    /// @return Type id.
    [[nodiscard]] int electrode_type(std::size_t e) const { return electrode_types_.at(e); }

    /// @brief Total charge on electrode `e` from the last launch [e].
    /// @param e Electrode index.
    /// @return \(Q_e\) [e] last sample.
    [[nodiscard]] double total_charge(std::size_t e) const { return last_totals_.at(e); }

    /// @brief Running mean \(\langle Q\rangle\) of primary electrode [e].
    /// @return Mean charge; 0 if no samples.
    [[nodiscard]] double mean_charge() const { return mean_q_; }

    /// @brief Population variance of the primary charge [e²].
    /// @return \(\mathrm{Var}(Q)\), zero before sampling.
    [[nodiscard]] double charge_variance() const
    {
        return n_samples_ == 0 ? 0.0 : m2_q_ / static_cast<double>(n_samples_);
    }

    /// @brief Differential capacitance \(C_{\mathrm{diff}}=\mathrm{Var}(Q)/(k_B T)\) [e/V].
    /// @return Last published \(C_{\mathrm{diff}}\) (0 before any sample).
    [[nodiscard]] double differential_capacitance() const { return last_c_diff_; }

    /// @brief Integral capacitance \(C_{\mathrm{int}}=\langle Q\rangle/\Delta\Psi\) [e/V].
    /// @return Last published \(C_{\mathrm{int}}\); NaN if \(\Delta\Psi=0\) or no samples.
    [[nodiscard]] double integral_capacitance() const { return last_c_int_; }

  private:
    std::vector<int> electrode_types_;
    double temperature_K_ = 300.0;
    double delta_psi_V_ = 0.0;

    std::size_t n_samples_ = 0;
    double mean_q_ = 0.0;
    double m2_q_ = 0.0;
    double last_c_diff_ = 0.0;
    double last_c_int_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> last_totals_;
};

} // namespace ATV::cpu
