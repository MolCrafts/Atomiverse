#pragma once

#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/npa_basis.h"

namespace ATV::cpu::scf {
/// @brief Natural electron population [electrons].
inline constexpr ColKey<AccReal> kNpaPopulation{"atoms", "npa_population",
                                                kDynamicFieldId, ColDType::Acc};
/// @brief Natural atomic charge [Frame charge units].
inline constexpr ColKey<AccReal> kNpaCharge{"atoms", "npa_charge",
                                            kDynamicFieldId, ColDType::Acc};
/// @brief Natural alpha minus beta population [electrons].
inline constexpr ColKey<AccReal> kNpaSpin{"atoms", "npa_spin", kDynamicFieldId,
                                          ColDType::Acc};

namespace internal {
inline constexpr std::array npa_columns{kNpaPopulation, kNpaCharge, kNpaSpin};
}

class RHF;
class UHF;

/// @brief Molecular natural populations from all-electron RHF or UHF.
/// Requires an all-electron basis through f without ghost centers.
/// HF references with g or higher shells are unsupported.
template <class Method>
class NPA {
    static_assert(std::is_same_v<Method, RHF> || std::is_same_v<Method, UHF>);

  public:
    /// @brief Borrow a molecular reference for subsequent runs.
    /// @param method RHF or UHF instance that outlives this property.
    explicit NPA(Method& method) : method_(method) {}

    /// @brief Run SCF and publish kNpaPopulation, kNpaCharge and kNpaSpin.
    /// @param frame Molecular geometry and species in the run's units.
    /// @return Nothing. Throws on unsupported references, unconverged SCF,
    /// ambiguous shell assignments or deficient NAO rank.
    void run(Frame& frame);

  private:
    Method& method_;
    internal::NpaBasis basis_;
};
} // namespace ATV::cpu::scf
