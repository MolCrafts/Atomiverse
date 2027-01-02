#pragma once

namespace ATV::cuda::semiempirical::internal
{
// Shells are contiguous per atom. Device arrays hold the atom boundaries
// (including the final sentinel) and the reverse map for shell-parallel work.
struct Gfn1Shells
{
    int count;
    const int* first;
    const int* atom;
};
} // namespace ATV::cuda::semiempirical::internal
