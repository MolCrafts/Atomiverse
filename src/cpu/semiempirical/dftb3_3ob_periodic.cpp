#include "dftb3_3ob_sampling.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature)
    : DFTB3(sk_set, boundary, 0, electronic_temperature)
{
}

DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary, int charge, int multiplicity, double electronic_temperature)
    : DFTB3(sk_set, boundary, charge, multiplicity)
{
    set_temperature_(electronic_temperature);
}

void DFTB3::set_k_points(Sampling sampling)
{
    if (const auto* list = std::get_if<ATV::electronic::KPointList>(&sampling);
        list && std::ranges::any_of(list->weights, [](double weight) { return weight < 0.; }))
    {
        throw std::invalid_argument("DFTB3: occupation weights must be nonnegative");
    }
    const bool beyond = internal::beyond_gamma(cpu::electronic::sample_kpoints(sampling));
    if (beyond && (boundary_ != DftbBoundary::lattice || sk_set_ != DftbSkSet::ThreeOb))
        throw std::invalid_argument("DFTB3: k points beyond Gamma require a ThreeOb lattice");
    sampling_ = std::move(sampling);
    mesh_ = beyond;
    clear_results_();
    workspace_.reset();
}
} // namespace ATV::cpu::semiempirical
