/// @file cpu/scf/minao_data.h
/// @brief MINAO basis data trimmed from ANO.
///
/// tools/gen_minao_data.py emits the occupied ANO-RCC columns in minao_data.cpp.
#pragma once

namespace ATV {
namespace cpu {
namespace scf {
namespace minao {

/// @brief One contracted shell (single l, possibly multiple contraction columns).
struct Shell {
    int l;          ///< Angular momentum (0=s, 1=p, 2=d, 3=f).
    int n_prim;     ///< Number of primitive Gaussians.
    int n_contract; ///< Number of contracted functions sharing the exponents.
    const double* alpha; ///< [n_prim] exponents.
    const double*
        coeff; ///< [n_prim * n_contract] contraction matrix, row-major (prim, contract).
};

/// @brief MINAO basis for one element.
struct ElementBasis {
    int n_shells;
    int n_ao; ///< Total AOs = sum over shells of (2l+1)*n_contract.
    const Shell* shells;
    const double*
        occupations; ///< [n_ao] fractional occupations (spin-averaged, RHF total).
};

/// @brief Retrieve occupied atomic MINAO contractions.
/// @param Z Atomic number.
/// @return Static basis data or nullptr for an unsupported element.
const ElementBasis* element_basis(int Z);

/// @brief Check for atomic MINAO data.
/// @param Z Atomic number.
/// @return True when the element has an entry.
inline bool has_minao(int Z) { return element_basis(Z) != nullptr; }

} // namespace minao
} // namespace scf
} // namespace cpu
} // namespace ATV
