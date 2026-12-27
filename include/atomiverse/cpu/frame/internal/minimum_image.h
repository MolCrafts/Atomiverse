#pragma once

#include "atomiverse/core/mat3.h"
#include <array>

namespace ATV::cpu::internal {
using MicMatrix = std::array<long double, 9>;

// Row-major QR of an equivalent, size-reduced lattice with Lovasz delta 3/4.
void mic_reduce(const Mat3& cell, MicMatrix& q, MicMatrix& r);
} // namespace ATV::cpu::internal
