/// @file cpu/task/launcher_gate.cpp
/// @brief PID-qualified launcher-hosting probe (contract in launcher_gate.h).

#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/core/internal/environment.h"

// POSIX getpid: the launcher process model is Linux-only by charter.
#include <unistd.h>

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

namespace ATV::cpu::task
{

LauncherGate::LauncherGate()
{
    const char* marker = ATV::detail::environment("ATV_LAUNCHER");
    if (marker == nullptr)
        return; // plain `python atv.py` — one getenv, nothing else.

    const std::string_view text(marker);
    long pid = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), pid);
    if (error != std::errc{} || end != text.data() + text.size())
    {
        throw std::invalid_argument("ATV_LAUNCHER must hold the process id of the launcher, got '" + std::string(text) +
                                    "'");
    }
    if (pid != static_cast<long>(::getpid()))
        return; // inherited by a child process — silently inactive

#ifdef ATV_HAS_MPI
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited)
        throw std::runtime_error("ATV_LAUNCHER names this process, but MPI is not initialized");
    int world = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &world);
    active_ = world > 1;
#else
    throw std::runtime_error("ATV_LAUNCHER names this process, but this build has no MPI");
#endif
}

} // namespace ATV::cpu::task
