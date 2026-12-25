/// @file cpu/semiempirical/am1_bcc_charges.cpp
/// @brief AM1 on an internal QM frame; BCC on the complete chemical graph.
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"

#include <utility>

#include "../../semiempirical/internal/am1_bcc_assignment.h"

namespace ATV::cpu::semiempirical {

AM1BCCCharges::AM1BCCCharges(AM1 method, std::string_view correction)
    : am1_(std::move(method)), correction_(correction) {
    ATV::semiempirical::internal::configure_am1_bcc(am1_, correction_);
}

std::vector<double> AM1BCCCharges::assign(molrs::FrameRef& molecule) {
    // AM1 copies only controls. Each graph starts with a fresh density.
    AM1 solve(am1_);
    using ATV::semiempirical::internal::assign_am1_bcc;
    return assign_am1_bcc(solve, correction_, molecule, last_result_);
}

} // namespace ATV::cpu::semiempirical
