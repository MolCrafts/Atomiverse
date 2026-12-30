/// @brief Measure a Python SCF force call after interpreter startup and imports.
#pragma once

#include <Python.h>

#include "build_info.h"
#include "perf.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace atv_perf::scf
{

template <typename... Args>
std::pair<double, double> measure_forces(Session& s, const char* filename, const char* format, Args... args)
{
    // Use the same environment as the bindings. Imports and interpreter
    // startup are outside the timing of a warm Python call.
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    PyStatus status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("cannot initialize Python for SCF");

    const std::string path = std::string(build_info::kSourceDir) + "/benchmarks/perf/scf/" + filename;
    {
        std::ifstream file(path);
        std::ostringstream script;
        if (!(script << file.rdbuf()) || PyRun_SimpleString(script.str().c_str()) != 0)
            throw std::runtime_error("cannot load " + path);
    }
    auto* main = PyImport_AddModule("__main__");
    double energy = 0;
    double norm = 0;
    const auto run = [&] {
        auto* result = PyObject_CallMethod(main, "evaluate", format, args...);
        const bool ok = result && PyArg_ParseTuple(result, "dd", &energy, &norm);
        Py_XDECREF(result);
        if (!ok)
        {
            PyErr_Print();
            throw std::runtime_error("Force call failed in " + path);
        }
    };
    s.warmup(run);
    s.measure(1, "call", run);
    return {energy, norm};
}

} // namespace atv_perf::scf
