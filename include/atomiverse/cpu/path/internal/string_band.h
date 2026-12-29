#pragma once

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::path::internal
{

/// Options and endpoints of a string, on either backend.
void validate_string(int n_images, double step, BigInt max_iter, double f_tol);
void validate_endpoints(const Frame& start, const Frame& end, bool allow_fixed = false);

} // namespace ATV::cpu::path::internal
