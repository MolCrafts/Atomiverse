/// @file python/src/bindings/bind_semiempirical.cpp
/// @brief Adds the semiempirical methods to the extension. Their bindings are in semiempirical/.
#include "semiempirical/semiempirical.h"

void bind_semiempirical(nb::module_& m)
{
    bind_semiempirical_types(m);
    bind_gfn1(m);
    bind_nddo(m);
    bind_gfn0(m);
    bind_ipea(m);
    bind_gfn2(m);
    bind_dftb3(m);
    bind_dftb0(m);
    bind_dftb2(m);
#ifdef ATV_HAS_POTENTIALS
    bind_semiempirical_oniom(m);
#endif
}
