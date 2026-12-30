#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/orbital_projection.h"
#include "perf.h"
#include <utility>

namespace atv_perf::polyglycine
{
/// Extended neutral H-(Gly)n-OH and its distorted projection target, in Å.
std::pair<ATV::cpu::Frame, ATV::cpu::Frame> chain(int residues);

void check(Session& s, const ATV::cpu::scf::OrbitalProjection& transfer, const ATV::cpu::Frame& source,
           const ATV::cpu::Frame& target, const ATV::cpu::scf::RealMatrix& occupied,
           const ATV::cpu::scf::OrbitalProjection::Result& result);
} // namespace atv_perf::polyglycine
