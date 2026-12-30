/// @file cpu/linalg/internal/blas_threads.h
/// @brief Query the linked BLAS without changing its thread settings.
#pragma once

#include <dlfcn.h>

namespace ATV::cpu::linalg::internal
{

/// Resolve the optional query once, even when several workers enter together.
/// A weak undefined symbol would also work on ELF, but fails on Mach-O.
/// @return Current BLAS thread count, or zero when the library cannot report it.
inline int blas_thread_count()
{
    using Fn = int (*)();
    static const auto query = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    return query ? query() : 0;
}

} // namespace ATV::cpu::linalg::internal
