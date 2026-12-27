#pragma once
#include "atomiverse/cpu/scf/rpa.h"
#include "atomiverse/cuda/scf/scf_workspace.cuh"

namespace ATV::cuda::scf::internal {
/// Solve the response from device orbitals and AO integrals. Energies in Ha.
cpu::scf::DirectRPAResult direct_rpa(const SCFWorkspace& ws, double energy);
} // namespace ATV::cuda::scf::internal
