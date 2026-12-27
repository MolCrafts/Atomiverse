/// @file cpu/scf/basis_data/ccpvdz.h
/// @brief cc-pvdz basis-set table (auto-generated; do not edit).
///
/// Emitted by `tools/gen_basis_data.py` from PySCF's `mol._basis`
/// dictionary, so numerical values match the PySCF ground-truth path
/// bit-for-bit. Contraction coefficients use the unnormalized
/// convention (physical GTO normalization is applied by
/// `ShellList` constructor).
///
/// Supported elements: H, O.
///
/// Regenerate:
///   python tools/gen_basis_data.py cc-pvdz ccpvdz H O
#pragma once

#include <vector>

#include "atomiverse/cpu/scf/basis_data/basis_table.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace basis_data {

/// @brief Get the cc-pvdz table, indexed by atomic number Z.
/// @return Reference to a static table with AtomBasis entries for
///         Z=1..8; position 0 and any unsupported Z are empty.
inline const std::vector<AtomBasis>& ccpvdz() {
    static const std::vector<AtomBasis> data = []() {
        return std::vector<AtomBasis>{
            AtomBasis{}, // Z=0 unused
            // Z=1 (H): 3 shells
            AtomBasis{{
                ContractedShell{/*l=*/0 /* s */,
                                {13.01, 1.962, 0.4446},
                                {0.019685, 0.137977, 0.478148}},
                ContractedShell{/*l=*/0 /* s */, {0.122}, {1.0}},
                ContractedShell{/*l=*/1 /* p */, {0.727}, {1.0}},
            }},
            AtomBasis{}, // Z=2 unsupported
            AtomBasis{}, // Z=3 unsupported
            AtomBasis{}, // Z=4 unsupported
            AtomBasis{}, // Z=5 unsupported
            AtomBasis{}, // Z=6 unsupported
            AtomBasis{}, // Z=7 unsupported
            // Z=8 (O): 6 shells
            AtomBasis{{
                ContractedShell{
                    /*l=*/0 /* s */,
                    {11720.0, 1759.0, 400.8, 113.7, 37.03, 13.27, 5.025, 1.013},
                    {0.00071, 0.00547, 0.027837, 0.1048, 0.283062, 0.448719,
                     0.270952, 0.015458}},
                ContractedShell{
                    /*l=*/0 /* s */,
                    {11720.0, 1759.0, 400.8, 113.7, 37.03, 13.27, 5.025, 1.013},
                    {-0.00016, -0.001263, -0.006267, -0.025716, -0.070924,
                     -0.165411, -0.116955, 0.557368}},
                ContractedShell{/*l=*/0 /* s */, {0.3023}, {1.0}},
                ContractedShell{/*l=*/1 /* p */,
                                {17.7, 3.854, 1.046},
                                {0.043018, 0.228913, 0.508728}},
                ContractedShell{/*l=*/1 /* p */, {0.2753}, {1.0}},
                ContractedShell{/*l=*/2 /* d */, {1.185}, {1.0}},
            }},
        };
    }();
    return data;
}

} // namespace basis_data
} // namespace scf
} // namespace cpu
} // namespace ATV
