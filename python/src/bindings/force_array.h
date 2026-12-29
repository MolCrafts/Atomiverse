/// @file python/src/bindings/force_array.h
/// @brief The numpy array type of nuclear forces returned to Python.
///
/// Every binding that returns forces gives a freshly allocated, numpy-owned `(n_atoms, 3)` double
/// array [eV/Å]. The engine's own storage is a temporary (`GradientResult::forces`) or is reused by
/// the next solve (`AM1Result::forces_ev_a`, the Frame force columns).
///
/// `to_force_array()` adds the size check and the shape to `to_owned_array()` (`owned_buffer.h`).
#pragma once

#include "owned_buffer.h"

#include <nanobind/ndarray.h>

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

/// @brief Nuclear forces as returned to Python: a fresh, numpy-owned
///        (n_atoms, 3) C-contiguous double array [eV/Å].
using ForceArray = nb::ndarray<nb::numpy, double, nb::shape<-1, 3>>;

/// @brief Copy a contiguous force buffer into a fresh numpy-owned array.
///
/// The source is read row-major (fx0, fy0, fz0, fx1, …). The returned array shares no storage with
/// the engine.
///
/// @param forces_ev_a Nuclear forces F = −∂E/∂R [eV/Å], contiguous row-major,
///                    length exactly 3·n_atoms (three Cartesian components per
///                    atom). An empty span yields an empty (0, 3) array.
/// @return An (n_atoms, 3) numpy array [eV/Å] owning its buffer; the buffer is
///         released by the array's capsule deleter, not by the caller.
/// @throws std::invalid_argument (Python `ValueError`) when the length is not a
///         multiple of 3 — that is a mis-sized force buffer, never a shape to
///         round down to.
inline ForceArray to_force_array(std::span<const double> forces_ev_a)
{
    if (forces_ev_a.size() % 3u != 0u)
    {
        throw std::invalid_argument("force buffer length " + std::to_string(forces_ev_a.size()) +
                                    " is not a multiple of 3; expected 3 Cartesian components "
                                    "[eV/Å] per atom");
    }
    const std::size_t n_atoms = forces_ev_a.size() / 3u;
    return to_owned_array<ForceArray>(forces_ev_a, {n_atoms, std::size_t{3}});
}
