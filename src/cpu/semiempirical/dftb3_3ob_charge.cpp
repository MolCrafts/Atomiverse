#include "atomiverse/cpu/semiempirical/dftb3.h"

namespace ATV::cpu::semiempirical
{
DFTB3::DFTB3(DftbSkSet sk_set, double electronic_temperature)
    : DFTB3(sk_set, DftbBoundary::cluster, electronic_temperature)
{
}
} // namespace ATV::cpu::semiempirical
