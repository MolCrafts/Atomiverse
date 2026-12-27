/// @file cuda/scf/internal/cc_workspace.cuh
/// @brief Storage for canonical CCSD and CC2 after validating 0 < occupied < n <= 215.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

namespace ATV::cuda::scf::internal {

struct CcWorkspace {
    static constexpr std::size_t blas_bytes = 32u << 20;
    int capacity;
    std::size_t bytes;
    // Offsets in doubles from the arena base, after the cuBLAS prefix.
    std::size_t mo, rotation, left, right, product;
    std::size_t t, trial, driving, g, tau, foo, fvv, fov, wo, wv, x, y, u, p;
    std::size_t denom, history, errors;

    CcWorkspace(int n, int occupied, bool diis, bool cc2 = false) {
        const std::size_t o = occupied, v = n - occupied;
        const auto s = o * v, d = s * s, len = s + d;
        const int n3 = n * n * n, n4 = n3 * n;
        // At most three contracted axes. Four cubic slabs per buffer
        // amortize launches while keeping packing scratch O(n^3).
        capacity = std::min(n4, 4 * n3);
        const auto oo = o * o, vv = v * v;
        std::size_t cursor = blas_bytes / sizeof(double);
        auto take = [&](std::size_t count) {
            return std::exchange(cursor, cursor + count);
        };
        mo = take(n4);
        // Only mo survives rotation. Reuse its scratch for iteration.
        rotation = cursor;
        left = take(capacity);
        right = take(capacity);
        product = take(capacity);
        // Dressed rotations alternate between two buffers after singles.
        // They can overwrite all three packing buffers.
        if (cc2)
            cursor = std::max(cursor, rotation + v * n3 + s * n * n);
        t = take(len);
        trial = take(len);
        driving = take(d);
        g = take(d);
        tau = take(d);
        foo = take(oo);
        fvv = take(vv);
        fov = take(s);
        wo = take(cc2 ? n * o : oo * oo);
        wv = take(cc2 ? n * v : vv * vv);
        x = take(cc2 ? 0 : d);
        y = take(cc2 ? 0 : d);
        u = take(cc2 ? d : std::max(d, oo * s));
        p = take(cc2 ? 0 : d);
        denom = take(len);
        history = take(diis ? 8 * len : 0);
        errors = take(diis ? 8 * len : 0);
        bytes = sizeof(double) * std::max(rotation + n4, cursor);
    }
};

} // namespace ATV::cuda::scf::internal
