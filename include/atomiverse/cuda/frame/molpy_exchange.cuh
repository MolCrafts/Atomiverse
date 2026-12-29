/// @file cuda/frame/molpy_exchange.cuh
/// @brief cuda::from_molpy / cuda::to_molpy -- molpy.Frame <-> cuda::Frame.
///
/// `molpy.Frame` is the canonical exchange layer; `cuda::Frame` is the CUDA
/// backend's device-resident execution frame. The materializer is shared
/// infrastructure (sibling of `cuda/frame/transfer.cuh` at the backend root, per
/// the docs/developer/project-contract.md backend-layering rule) and is meant to run once per
/// `run()` -- never inside a step loop.
///
/// Structurally symmetric with `cpu/materialize`: `from_molpy()` reads the
/// fixed molpy field set into a transient host frame and performs an
/// explicit H2D transfer onto the device; `to_molpy()` performs an
/// explicit D2H transfer and pushes the results back into the molpy.Frame.
/// The molpy column reading/writing is reused from `cpu/materialize` so the
/// block/column-name contract stays in one place.
///
/// @see cpu::from_molpy / cpu::to_molpy for the host-side bridge
/// @see cuda::Frame for the CUDA execution frame
/// @see molpy_cxx/bridge.h (molpy molcxx) for the molpy CXX FFI bridge
//
// Contract inheritance: cuda::to_molpy == cuda::to_cpu into a host frame
// read from the target + cpu::to_molpy, so it writes the columns and the
// metadata of the cpu round-trip field contract (see
// cpu/frame/molpy_exchange.h) and leaves out what the caller did not give
// and the device did not compute.
#pragma once

#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/molpy.hpp"

namespace ATV::cuda
{

/// @brief Build a .Frame into a new device-resident cuda::Frame.
///
/// Reads the molpy.Frame into a transient `cpu::Frame` (via
/// `cpu::from_molpy`, which fixes the required/optional field contract),
/// then performs an explicit H2D transfer (via `cpu::to_cuda`). Required
/// fields (atom positions, `type`) fail loud with a named exception;
/// optional fields default to zero / empty.
///
/// @param src molpy.Frame to read (introspected by block/column name).
/// @return Newly allocated cuda::Frame with all available fields on device.
/// @throws std::runtime_error if a required field is missing.
Frame from_molpy(const molrs::FrameRef& src);

/// @brief Export a cuda::Frame into an existing molpy.Frame.
///
/// Reads `dst` into a transient `cpu::Frame`, performs an explicit D2H
/// transfer onto it (via `cuda::to_cpu`), then delegates to
/// `cpu::to_molpy`: it writes the columns that the CPU bridge writes. A
/// velocity, charge or image column that `dst` does not have is written only
/// when the device holds nonzero values in it, a tag column never; topology is
/// left untouched.
///
/// @param src cuda::Frame whose device state is exported.
/// @param dst molpy.Frame to update in place, the one `from_molpy` read or one
///            with the same atoms.
/// @param copy_forces Write the forces. Pass true only after the forces were
///                    computed: the device forces are zero before.
/// @throws std::invalid_argument when the atom counts differ.
void to_molpy(const Frame& src, molrs::FrameRef& dst, bool copy_forces);

} // namespace ATV::cuda
