/// @file cpu/semiempirical/am1_bcc_charges.cpp
/// @brief AM1 on an internal QM frame; BCC on the complete chemical graph.
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"

#include <stdexcept>
#include <utility>

#include "../../semiempirical/internal/am1_bcc_assignment.h"

namespace ATV::cpu::semiempirical {

AM1BCCCharges::AM1BCCCharges(AM1 method, std::string_view correction)
    : am1_(std::move(method)), correction_(correction) {
    if (am1_.multiplicity != 1)
        throw std::invalid_argument(
            "AM1BCCCharges requires singlet multiplicity");
    if (correction_ != "bcc" && correction_ != "abcg2")
        throw std::invalid_argument("unknown BCC correction '" + correction_
                                    + "'; expected bcc or abcg2");
}

std::vector<double> AM1BCCCharges::assign(molrs::FrameRef& molecule) {
    auto charges = ATV::semiempirical::internal::assign_am1_bcc(
        am1_, correction_, molecule);
    // build() replaces the AM1 engine each time. Keep borrowed results at
    // a stable address across subsequent assignments.
    last_result_ = am1_.last_result();
    return charges;
}

} // namespace ATV::cpu::semiempirical
