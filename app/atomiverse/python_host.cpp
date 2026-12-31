/// @file app/atomiverse/python_host.cpp
/// @brief Embedded-CPython host (contract in python_host.h).

#include "python_host.h"

#include <Python.h>

// POSIX getpid/setenv/posix_spawn: the launcher process model is Linux-only by charter.
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "interpreter_locator.h"

#ifdef __APPLE__
extern char** environ; // its headers leave the declaration to the program
#endif

namespace ATV::app
{

PythonHost::PythonHost(std::string script, int argc, char** argv) : script_(std::move(script)), argc_(argc), argv_(argv)
{
    // The marker MUST land before Py_Initialize: the bindings' LauncherGate
    // (in the extension module's copy of the library) reads the environment
    // lazily at the first run() — the value is OUR pid, so a child process
    // inheriting the environment stays silently serial (PID mismatch).
    const std::string pid = std::to_string(static_cast<long>(::getpid()));
    // NOLINTNEXTLINE(concurrency-mt-unsafe): the environment is what the two copies of the library share
    ::setenv("ATV_LAUNCHER", pid.c_str(), /*overwrite=*/1);
}

namespace
{

/// Ask the resolved interpreter for its MAJOR.MINOR (rank 0, before Py_Initialize).
std::string probe_major_minor(std::string python)
{
    std::string flag = "-c";
    std::string code = "import sys;print('%d.%d'%sys.version_info[:2],end='')";
    const std::array<char*, 4> argv = {python.data(), flag.data(), code.data(), nullptr};

    std::array<int, 2> ends{};
    if (::pipe2(ends.data(), O_CLOEXEC) != 0)
        throw std::system_error(errno, std::generic_category(), "pipe2");
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
    pid_t child = 0;
    const int error = ::posix_spawn(&child, python.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    ::close(ends[1]);
    if (error != 0)
    {
        ::close(ends[0]);
        throw std::system_error(error, std::generic_category(), "cannot probe interpreter '" + python + "'");
    }

    std::string version;
    std::array<char, 32> chunk{};
    ssize_t got = 0;
    while ((got = ::read(ends[0], chunk.data(), chunk.size())) > 0 || (got < 0 && errno == EINTR))
    {
        if (got > 0)
            version.append(chunk.data(), static_cast<std::size_t>(got));
    }
    ::close(ends[0]);
    while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR)
    {
    }
    if (version.empty())
        throw std::runtime_error("interpreter '" + python + "' did not report its version");
    return version;
}

} // namespace

int PythonHost::run()
{
    // Runtime interpreter discovery: the environment the launcher runs in (an
    // activated venv/conda env or ATV_PYTHON) decides which Python is embedded.
    // PyConfig's getpath then computes sys.prefix / site-packages from THAT
    // interpreter (pyvenv.cfg honoured). There is no build-time default.
    const InterpreterLocator locator;
    const std::string built = std::to_string(PY_MAJOR_VERSION) + "." + std::to_string(PY_MINOR_VERSION);
    InterpreterLocator::check_abi(probe_major_minor(locator.executable()), built);

    PyConfig config;
    PyConfig_InitPythonConfig(&config);

    PyStatus status = PyConfig_SetBytesString(&config, &config.executable, locator.executable().c_str());
    if (PyStatus_Exception(status))
    {
        PyConfig_Clear(&config);
        throw std::runtime_error("PyConfig executable setup "
                                 "failed");
    }
    status = PyConfig_SetBytesString(&config, &config.run_filename, script_.c_str());
    if (PyStatus_Exception(status))
    {
        PyConfig_Clear(&config);
        throw std::runtime_error("PyConfig script setup failed");
    }
    // The script's own argv (sys.argv = [script, args...]); parse_argv
    // stays off — the launcher consumed its argv already.
    config.parse_argv = 0;
    status = PyConfig_SetBytesArgv(&config, argc_, argv_);
    if (PyStatus_Exception(status))
    {
        PyConfig_Clear(&config);
        throw std::runtime_error("PyConfig argv setup failed");
    }

    status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
    {
        if (PyStatus_IsExit(status))
            return status.exitcode;
        throw std::runtime_error(std::string("Python initialization failed: ") +
                                 (status.err_msg != nullptr ? status.err_msg : "unknown"));
    }

    // Runs the script as __main__, prints any traceback, finalizes the
    // interpreter, and returns the process exit code. Driver destructors
    // inside the script run during interpreter teardown here — before the
    // caller broadcasts SHUTDOWN and finalizes MPI (the Runtime::shutdown-
    // before-MPI_Finalize ordering holds by construction).
    return Py_RunMain();
}

} // namespace ATV::app
