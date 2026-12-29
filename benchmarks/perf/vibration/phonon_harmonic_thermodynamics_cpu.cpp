#include <Python.h>

#include "atomiverse/core/internal/scope_exit.h"
#include "build_info.h"
#include "perf.h"

#include <memory>
#include <stdexcept>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"vibration.phonon-harmonic-thermodynamics-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Harmonic free energy and heat capacity for 32 sites at 30 temperatures",
                  {"20x20x20"}})
{
    // Use the configured interpreter so its virtual environment supplies the package.
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    auto status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("Cannot initialize Python for the harmonic mesh");
    const ATV::detail::ScopeExit finalize(Py_Finalize);

    if (PyRun_SimpleString(R"py(
import numpy as np
import atomiverse as atv

q = np.indices((20, 20, 20)).reshape(3, -1).T / 20
d = (np.sin(np.pi * q) ** 2).sum(axis=1)[:, None]
spectrum = np.hstack((np.sqrt(d) * [80, 100, 120], 150 + 5 * np.arange(93) + 20 * d))
weights = np.ones(len(q))
temperatures = np.arange(10, 301, 10)
)py") != 0)
        throw std::runtime_error("Cannot prepare the harmonic mesh");

    auto* globals = PyModule_GetDict(PyImport_AddModule("__main__"));
    const std::unique_ptr<PyObject, decltype(&Py_DecRef)> code(
        Py_CompileString("free, cv = atv.vibration.phonon_thermodynamics("
                         "spectrum, q, weights, temperatures, gamma_tolerance_cm=0)",
                         "<harmonic mesh>", Py_file_input),
        Py_DecRef);
    if (!code)
        throw std::runtime_error("Cannot compile the harmonic mesh call");
    auto calculate = [&] {
        auto* result = PyEval_EvalCode(code.get(), globals, globals);
        if (result == nullptr)
        {
            PyErr_Print();
            throw std::runtime_error("Harmonic mesh calculation failed");
        }
        Py_DecRef(result);
    };
    s.warmup(calculate);
    s.measure(1, "call", calculate);

    if (PyRun_SimpleString(R"py(
if not np.isfinite([free, cv]).all() or not (cv > 0).all():
    raise ValueError("Expected finite results and positive heat capacities")
f300, cv300 = float(free[-1]), float(cv[-1])
)py") != 0)
        throw std::runtime_error("Invalid harmonic mesh results");
    constexpr auto source = "SI-2019 harmonic oscillator partition function, 20x20x20 mesh at 300 K";
    s.check_oracle("free_energy_300K", PyFloat_AsDouble(PyDict_GetItemString(globals, "f300")), 1.8450560502006061, 0,
                   1e-8, "eV/cell", source);
    s.check_oracle("cv_300K", PyFloat_AsDouble(PyDict_GetItemString(globals, "cv300")), 0.006058568023753473, 0, 1e-8,
                   "eV/(cell K)", source);
}
} // namespace
