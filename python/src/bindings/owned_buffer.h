/// @file python/src/bindings/owned_buffer.h
/// @brief The primitive that every numpy array returned by these bindings is built from.
///
/// No engine buffer may be aliased into Python: it is reused by the next solve
/// (`AM1Result::forces_ev_a`), overwritten by the next `run()` (`HessianResult`), a temporary
/// (`GradientResult::forces`) or a live working frame (`cpu::mc` columns). Every array is a copy whose
/// buffer numpy owns through an `nb::capsule`, so the engine need not outlive the call.
///
/// `force_array.h` and `result_array.h` add element type, shape, units and size checks.
#pragma once

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>
#include <type_traits>

namespace nb = nanobind;

/// @brief Copy a contiguous source into a fresh buffer owned by a new numpy
///        array of the requested shape.
///
/// Elements are converted one by one with `static_cast`, so the source type
/// may differ from the array's element type (an engine `TagInt` column into a
/// `uint32` numpy column, say). A same-type copy is the identity conversion.
///
/// @tparam Array Concrete `nb::ndarray<nb::numpy, …>` type to produce; its
///         `Scalar` is the element type allocated and cast to.
/// @tparam Source Element type of the contiguous source being copied.
/// @param values Contiguous source elements, in the produced array's own
///        (row-major) order. An empty span yields an empty array.
/// @param shape Extents of the produced array; their product must equal
///        `values.size()`, which is the caller's job to guarantee — the
///        semantically typed wrappers check it with a message that names the
///        quantity.
/// @return An `Array` of `shape` owning its buffer; the buffer is released by
///         the array's capsule deleter, not by the caller.
template <typename Array, typename Source>
Array to_owned_array(std::span<const Source> values, std::initializer_list<std::size_t> shape)
{
    using Element = std::remove_const_t<typename Array::Scalar>;
    auto buffer = std::make_unique<Element[]>(values.size());
    std::transform(values.begin(), values.end(), buffer.get(),
                   [](const Source& value) { return static_cast<Element>(value); });
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): the capsule owns the buffer through a void pointer
    nb::capsule owner(buffer.get(), [](void* p) noexcept { delete[] static_cast<Element*>(p); });
    return Array(buffer.release(), shape, owner);
}
