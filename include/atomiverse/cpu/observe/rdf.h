/// @file cpu/observe/rdf.h
/// @brief CPU async radial-distribution-function observer (molpy-backed,
/// streaming).
///
/// The engine *measures* (each captured `FrameSnapshot`'s positions + cell are
/// packed into a reusable scratch on the analysis worker thread); molpy
/// *analyzes* (`compute::Rdf` through its `RdfAccumulator`: per-frame periodic
/// cell-list self-query + ideal-gas shell-volume normalization, folded
/// frame-by-frame). Memory is O(n_bins) — never
/// O(trajectory) — so million-step runs stream through at constant footprint.
/// No analysis math in C++, and no output: `cpu::rdf_write_curve`
/// (observe/rdf_curve.h) writes a finished curve for a caller that wants a
/// file.
///
/// @see cpu::VACF (observe/vacf.h) for the same streaming async pattern
#pragma once

#include <string>
#include <vector>

#include "atomiverse/cpu/asynchronous/async_observer.h"
#include "atomiverse/cpu/observe/constant_count_gate.h"
#include "atomiverse/cpu/observe/trajectory_metrics.h"

namespace ATV
{

/// @brief MD async radial-distribution-function observer (molpy-backed).
///
/// Streams positions + per-frame cell from each captured `FrameSnapshot` into
/// the molpy `RdfAccumulator`; `finalize()` reads the normalized g(r) with its
/// bin centers.
///
/// Usage:
/// @code{.cpp}
/// cpu::md::MD sim;
/// sim.set_integrator(cpu::md::VelocityVerlet{0.001});
/// sim.on(md::Phase::force).add(cpu::NeighborList{6.0}, -10);
/// sim.on(md::Phase::force).add(cpu::PairLJCut{0.0104, 3.4, 6.8});
///
/// RDF rdf{5.5, 200, 100};  // r_max, bins, freq
/// sim.set_observer_ref(rdf);                    // explicit borrow
/// sim.build();
/// sim.run(frame, 1'000'000);
/// sim.shutdown();  // now rdf.gr() exists
/// @endcode
class RDF : public cpu::md::AsyncObserver
{
  public:
    /// @param r_max upper edge of the last bin [Å]. @param n_bins radial bin
    /// count. @param freq sample cadence [steps]: the state after every `freq`-th
    ///              completed step, step 0 included (0 = every step).
    /// @throws std::invalid_argument on n_bins < 1 or r_max <= 0 (refused by
    /// molpy `Rdf::new`).
    RDF(double r_max, int n_bins, int freq = 0);

    /// @brief This analysis consumes a complete system, not a spatial shard.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::string name() const override { return "rdf_async"; }
    /* role via Observer base */
    [[nodiscard]] int frequency() const override { return freq_; }

    [[nodiscard]] CaptureColumns capture_columns() const override
    {
        CaptureColumns m;
        m.positions = true;
        return m;
    }

    void on_snapshot(const cpu::FrameSnapshot& snap) override;
    void finalize() override;

    /// @brief Normalized g(r) curve.
    /// @throws the reason when there is no result: no frame, or the driver of the run still exists.
    [[nodiscard]] const std::vector<double>& gr() const
    {
        outcome_.require();
        return gr_;
    }
    /// @brief Bin centers [Å] of `gr()`; throws as `gr()`.
    [[nodiscard]] const std::vector<double>& bin_centers() const
    {
        outcome_.require();
        return bin_centers_;
    }
    /// @brief Number of snapshots accumulated.
    [[nodiscard]] int n_samples() const { return n_frames_; }

  private:
    int freq_;

    cpu::ConstantCountGate gate_;      ///< every snapshot has the same atoms
    cpu::Outcome outcome_;             ///< whether the result below exists
    std::vector<double> scratch_;      ///< reused blocked x|y|z packing buffer
    cpu::compute::RDFAccumulator acc_; ///< molpy streaming g(r) state
    std::vector<double> gr_;           ///< normalized g(r), filled at finalize()
    std::vector<double> bin_centers_;
    int n_frames_ = 0;
};

} // namespace ATV
