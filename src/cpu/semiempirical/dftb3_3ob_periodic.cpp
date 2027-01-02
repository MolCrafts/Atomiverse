#include "dftb3_3ob_sampling.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <variant>

#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
DFTB3::DFTB3(DftbSkSet sk_set, DftbBoundary boundary, double electronic_temperature) : DFTB3(sk_set, boundary)
{
    if (sk_set_ != DftbSkSet::ThreeOb || boundary_ != DftbBoundary::cluster)
        throw std::invalid_argument("DFTB3: Fermi filling requires a ThreeOb cluster");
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
    workspace_.reset();
}
} // namespace ATV::cpu::semiempirical
