// SPDX-License-Identifier: MPL-2.0
// The libxc omegaB97M kernels for one real type. Included once per type into
// its own namespace, which provides real_t, xc_mgga_out_params and the
// elementary functions (sqrt, cbrt, exp, expm1, log, log1p, pow, erf, hypot).

#include "math.inc"

#define XC_CAT_IMPL(a, b) a##b
#define XC_CAT(a, b) XC_CAT_IMPL(a, b)
#define _KMAX 0
#include "generated_helpers.inc"
#define _SPIN_UNPOL 1
#define FUNC_NAME func_exc_unpol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#define _SPIN_UNPOL 0
#define FUNC_NAME func_exc_pol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#undef _KMAX
#define _KMAX 1
#include "generated_helpers.inc"
#define _SPIN_UNPOL 1
#define FUNC_NAME func_vxc_unpol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#define _SPIN_UNPOL 0
#define FUNC_NAME func_vxc_pol
#include "generated_point.inc"
#undef FUNC_NAME
#undef _SPIN_UNPOL
#undef _KMAX
#undef XC_CAT
#undef XC_CAT_IMPL
#undef my_piecewise3
#undef M_CBRT2
#undef M_CBRT3
#undef M_CBRTPI
