/// @file cuda/semiempirical/am1_bcc_charges.h
/// @brief Standalone FP64 AM1 populations with host graph corrections.
#pragma once

#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/molpy.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace ATV::cuda::semiempirical {

/// @brief Fixed-geometry AM1-BCC or ABCG2 for closed-shell CHNO molecules.
class AM1BCCCharges {
  public:
    /// @brief Select AM1 controls and a graph correction.
    /// @param method AM1 molecular charge [e], spin and SCF controls. Only
    /// the parameters are used. The device SCF uses the stricter of
    /// the requested density tolerance and 1e-13 for charge accuracy.
    /// @param correction "bcc" or "abcg2".
    explicit AM1BCCCharges(
        const cpu::semiempirical::AM1& method = cpu::semiempirical::AM1{},
        std::string_view correction = "bcc");

    /// @brief Evaluate charges without changing the molecule.
    /// @param molecule Complete graph with coordinates in declared length units.
    /// @return Owned charges in graph order and declared charge units.
    std::vector<double> assign(molrs::FrameRef& molecule);

    /// @brief Inspect the most recent successful solve.
    /// @return Borrowed result with Mulliken charges [e] before correction.
    const ATV::semiempirical::NDDOResult& last_am1_result() const {
        return last_result_;
    }

    /// @brief Identify the graph correction.
    /// @return Selected parameter table name.
    const std::string& correction() const { return correction_; }

    /// @brief Report the equivalencing policy.
    /// @return True for both correction tables.
    bool needs_equivalencing() const { return true; }

  private:
    cpu::semiempirical::AM1 method_;
    std::string correction_;
    ATV::semiempirical::NDDOResult last_result_;
};
} // namespace ATV::cuda::semiempirical
