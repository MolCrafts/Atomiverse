/// @file benchmarks/perf/scf/rks_provider.cpp
/// @brief Time the public Python callback, including its array conversions.
#include <Python.h>

#include "build_info.h"
#include "perf.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"scf.rks-provider-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python RKS.calc_forces, rho_sigma exchange on 18 STO-3G waters",
                  {"default"}})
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
        throw std::runtime_error("cannot initialize Python for RKS");

    const std::string path = std::string(build_info::kSourceDir) + "/benchmarks/perf/scf/rks_provider.py";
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
        auto* result = PyObject_CallMethod(main, "evaluate", nullptr);
        const bool ok = result && PyArg_ParseTuple(result, "dd", &energy, &norm);
        Py_XDECREF(result);
        if (!ok)
        {
            PyErr_Print();
            throw std::runtime_error("RKS provider force call failed");
        }
    };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("atoms", 54, "count");
    constexpr auto source = "PySCF 2.15.1 define_xc_, 18 waters 4 Å apart, STO-3G, level 3, "
                            "0.8 LDA_X + gradient terms in rks_provider.py, grid_response=True";
    s.check_oracle("energy", energy, -1303.1990021229442, 1e-8, 0, "Ha", source);
    s.check_oracle("force_norm", norm, 1.0708154836813544, 1e-6, 0, "Ha/Bohr", source);
}
} // namespace
