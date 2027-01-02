/// @file python/src/bindings/semiempirical/gfn1.cpp
/// @brief GFN1-xTB.
#include "gfn1_bindings.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#endif

using namespace ATV;

namespace
{

template <class Method, class... Base>
void bind_method(nb::module_& m, const char* name, const char* device)
{
    nb::class_<Method, Base...> cls(m, name, gfn1_description);
    cls.def_prop_ro("device", [device](const Method&) { return device; });
    bind_gfn1_identity(cls);
    bind_scc_controls(cls);
    bind_entries(cls);
    bind_last_results(cls);
    bind_last_scc(cls);
    bind_last_thermal(cls);
    if constexpr (requires { &Method::last_bond_orders; })
        bind_last_bond_orders(cls);
    bind_gfn1_environment(cls);
    bind_gfn1_field(cls);
    bind_gfn1_orbitals(cls);
}

} // namespace

void bind_gfn1(nb::module_& m)
{
    bind_method<cpu::semiempirical::GFN1, cpu::Component>(m, "GFN1", "cpu");
#ifdef ATV_HAS_CUDA
    bind_method<cuda::semiempirical::GFN1>(m, "_CudaGFN1", "cuda");
#endif
}
