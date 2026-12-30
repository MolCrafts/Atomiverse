#pragma once
#include "atomiverse/cpu/scf/npa.h"

namespace ATV::cuda::scf
{
class RHF;
class UHF;

/// @brief Natural atomic populations from a molecular device HF reference.
/// Use an all-electron basis without ghost centers. RHF permits shells
/// through f. UHF requires STO-3G with only s and p shells on every atom.
template <class Method>
class NPA
{
    static_assert(std::is_same_v<Method, RHF> || std::is_same_v<Method, UHF>);

  public:
    /// @brief Borrow the HF reference.
    /// @param method Reference that outlives the property.
    explicit NPA(Method& method) : method_(method) {}
    /// @brief Compute populations and spin in electrons and charge in Frame units.
    /// Skips force assembly even with compute_force enabled and leaves host
    /// force columns unchanged. NPA releases the converged UHF reference.
    /// Run UHF::calc_energy(frame) again before computing a UHF response.
    /// @param frame Molecular input and output with the CPU NPA column keys.
    /// @return Nothing. Throws on SCF, rank, partition or trace failure.
    void run(cpu::Frame& frame);

  private:
    Method& method_;
};
} // namespace ATV::cuda::scf
