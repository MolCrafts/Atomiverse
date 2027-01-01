/// @file cpu/task/launcher_gate.h
/// @brief LauncherGate -- "am I hosted by the MPI launcher?"
///
/// The launcher executable and the `_atomiverse` extension module each link
/// their own copy of the static atomiverse library, so a C++ global set on
/// the executable side is invisible to the bindings side. The only process-
/// wide state that crosses that boundary is the environment and the shared
/// libmpi: the launcher's `PythonHost` therefore publishes the marker
/// `ATV_LAUNCHER=<its own PID>` before `Py_Initialize`, and the bindings'
/// gate reads it here.
///
/// `active()` ⇔ marker present ∧ marker PID == getpid() ∧ MPI initialized
/// ∧ world size > 1.
///
/// A child process spawned from the user script inherits the marker but has a new PID, and is
/// silently inactive. A marker that names this process while MPI is not initialized is an error:
/// every rank would run the whole task by itself.
#pragma once

namespace ATV::cpu::task
{

/// @brief Probe for launcher hosting; constructed at the dispatch seam.
class LauncherGate
{
  public:
    /// @brief Read the marker + MPI state.
    /// @throws std::invalid_argument when the marker is not a process id.
    /// @throws std::runtime_error when it names this process and MPI is not up.
    LauncherGate();

    /// @brief Whether task dispatch through the launcher protocol applies.
    /// @return True only when this process IS the marker's writer AND a
    ///         multi-rank MPI world is up.
    [[nodiscard]] bool active() const noexcept { return active_; }

  private:
    bool active_ = false;
};

} // namespace ATV::cpu::task
