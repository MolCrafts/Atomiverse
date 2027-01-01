#include "../polyglycine_geometry.h"
#include "gfn2_radical.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case semiempirical.gfn2-spin-cpu --variant peptide --size 144 --threads 1 --warmup 0 --repeats 1
// Neutral doublet at 0 K, tol 2e-9, max-iter 500. tblite 0.8.0 GFN2-xTB singlepoint,
// uhf 1, spin-polarization 1, accuracy 1e-4. One AMD EPYC 9655 thread, best of five alternating calls after warm-up.
// First alpha-carbon radical, 144 glycine residues (1010 atoms): Atomiverse 43.6578 s, tblite 96.9642 s.
// --variant alkyl --size 416, C416H833 (1249 atoms): Atomiverse 30.6684 s, tblite 57.7563 s.
// Python, same peptide and SCC settings on one AMD EPYC 9754 thread. At 112 residues (786 atoms, 2133 AOs),
// calc_forces after set_spin_polarization(1.0) took 50.5885 s vs 102.3465 s for tblite 0.8.0 singlepoint.
// Best of five alternating pairs after warm-up. At 120, 128, 136 and 144 residues the reference reached 120 s.
ATV_PERF_CASE(s, {"semiempirical.gfn2-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Spin-polarized GFN2 forces on alkyl (carbons) or peptide (glycine residues) radicals",
                  {"alkyl", "peptide"},
                  0.03,
                  1e-5})
{
    radical_forces(s, s.variant() == "peptide" ? polyglycine::geometry(s.size(32), true) : alkyl(s.size(80)), 1.);
}
} // namespace
