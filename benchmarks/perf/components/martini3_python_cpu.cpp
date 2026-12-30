#include <Python.h>

#include "atomiverse/core/internal/scope_exit.h"
#include "build_info.h"
#include "perf.h"

#include <stdexcept>
#include <string>

namespace
{
using namespace atv_perf;

// atv_perf run --case component.martini3-python-cpu --size 32 --threads 1 --warmup 1 --repeats 1
// Alternate five times with OpenMM 8.6.1.dev-b399af4 CPU, warming each before its sample.
// Six periodic snapshots of 2048 DPPC and 24576 W (49152 beads), rc = 1.1 nm, skin = 0.275 nm.
// AMD EPYC 9655, one thread each, load 163–215. Best times for all six snapshots were
// 0.269079 s for Evaluate.run and 1.500258 s for OpenMM setPositions + getState.
ATV_PERF_CASE(s, {"component.martini3-python-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Evaluate.run on hydrated Martini 3 DPPC snapshots",
                  {"bilayer"}})
{
    const int side = s.size(32);
    if (side < 4)
        throw UsageError("Use at least four lipids per lateral edge");

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    auto status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("Could not initialize the configured Python interpreter");
    const ATV::detail::ScopeExit finalize([] { Py_FinalizeEx(); });

    auto* globals = PyModule_GetDict(PyImport_AddModule("__main__"));
    auto* path = PyUnicode_DecodeFSDefault(build_info::kSourceDir);
    if (!path || PyDict_SetItemString(globals, "source", path) != 0)
        throw std::runtime_error("Cannot locate Martini 3 input");
    Py_DECREF(path);
    const auto setup = "import runpy\ncase = runpy.run_path(source + '/benchmarks/perf/components/martini3.py', "
                       "init_globals={'side': " +
                       std::to_string(side) + "})\n";
    if (PyRun_SimpleString(setup.c_str()) != 0)
        throw std::runtime_error("Could not prepare Martini 3 snapshots");
    auto* data = PyDict_GetItemString(globals, "case");
    auto* call = PyDict_GetItemString(data, "run");
    auto run = [&] {
        auto* result = PyObject_CallNoArgs(call);
        if (!result)
        {
            PyErr_Print();
            throw std::runtime_error("Martini 3 evaluation failed");
        }
        Py_DECREF(result);
    };
    s.warmup(run);
    s.measure(PyList_Size(PyDict_GetItemString(data, "snapshots")), "snapshot", run);
    if (PyRun_SimpleString(R"py(
import numpy as np
def residual(f):
    forces=np.column_stack([f["atoms"]["f"+axis] for axis in "xyz"])
    if not np.isfinite(f.meta["energy"]):
        raise ValueError("Nonfinite Martini 3 energy")
    return np.linalg.norm(forces.sum(axis=0))/np.linalg.norm(forces)
error=max(residual(f) for f in case["snapshots"])
)py") != 0)
        throw std::runtime_error("Could not inspect Martini 3 forces");
    s.metric("beads", 48.0 * side * side, "count");
    s.metric("compile", PyFloat_AsDouble(PyDict_GetItemString(data, "setup_s")), "s");
    s.check_invariant("net force", PyFloat_AsDouble(PyDict_GetItemString(globals, "error")), 1e-10, "relative",
                      "Internal forces cancel in a periodic bilayer");
}
} // namespace
