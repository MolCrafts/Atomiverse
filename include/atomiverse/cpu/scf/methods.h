/// @file cpu/scf/methods.h
/// @brief Umbrella header for the concrete Gaussian mean-field methods.
///
/// Includes the shared CRTP base `MeanFieldMethod<D>` (`mean_field_method.h`)
/// and the concrete methods `RHF` / `ROHF` / `UHF` / `GHF` / `ComplexGHF` / `KRHF` / `KUHF` / `RKS` /
/// `UKS` / `ROKS` (`rhf.h` / `rohf.h` / `uhf.h` / `ghf.h` / `complex_ghf.h` / `rks.h` /
/// `uks.h` / `roks.h` / `krhf.h` / `kuhf.h`). Each method is a concrete class with its parameters as
/// constructor arguments; see `mean_field_method.h`.
///
/// @code
///   cpu::scf::RHF rhf{BasisSet::STO3G, /*charge=*/0, /*tol=*/1e-10};
///   rhf.calc_energy(frame);                    // frame.meta.get(kEnergy) [eV];
///                                      // rhf.energy() [Hartree];
///                                      // wavefunction on rhf.determinant()
/// @endcode
#pragma once

#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/cisd.h"
#include "atomiverse/cpu/scf/complex_ghf.h"
#include "atomiverse/cpu/scf/counterpoise.h"
#include "atomiverse/cpu/scf/dftd3.h"
#include "atomiverse/cpu/scf/dhf.h"
#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/gf2.h"
#include "atomiverse/cpu/scf/ghf.h"
#include "atomiverse/cpu/scf/gks.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#include "atomiverse/cpu/scf/mean_field_method.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/rks.h"
#include "atomiverse/cpu/scf/rohf.h"
#include "atomiverse/cpu/scf/roks.h"
#include "atomiverse/cpu/scf/rpa.h"
#include "atomiverse/cpu/scf/solvent.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/scf/uks.h"

// This header declares nothing of its own.
