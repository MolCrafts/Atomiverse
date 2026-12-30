#include <Python.h>

#include "atomiverse/core/internal/scope_exit.h"
#include "build_info.h"
#include "perf.h"

#include <stdexcept>
#include <string>

namespace
{
using namespace atv_perf;

// atv_perf run --case path.neb-evaluators-python-cpu --size 256 --steps 500 --threads 1 --warmup 1 --repeats 5
// AMD EPYC 9655, one active thread, load 145, 17 images of 256 sites. Best warm call 0.262767113 s, 197 iterations.
// The barrier is analytic. At mean(q) = 0 the total is N + sum(q^4 + q^2 + y^2 + z^2).
// The uniform path reaches this lower bound at its saddle.
ATV_PERF_CASE(s, {"path.neb-evaluators-python-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Climbing-image NEB with two Python callbacks",
                  {"quartic"}})
{
    const int sites = s.size(256);
    const auto steps = s.steps(500);
    if (sites < 1 || steps < 1)
        throw UsageError("NEB requires a positive site count and iteration budget");

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    auto status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("Could not initialize the configured Python interpreter");
    const ATV::detail::ScopeExit finalize([] { Py_FinalizeEx(); });

    const auto setup = "n = " + std::to_string(sites) + "\nsteps = " + std::to_string(steps) + R"py(
import molpy
import numpy as np

import atomiverse as atv

j = np.arange(n, dtype=np.int32)
reference = 4.0 * j + 2.0

def image(t):
    f = molpy.Frame()
    f.meta["units_style"] = "metal"
    f.box = molpy.Box.cube(4.0 * n)
    a = molpy.Block()
    a.insert("tag", j + 1)
    a.insert("mass", np.ones(n))
    wave = np.sin(np.pi * t)
    a.insert("x", reference + (2*t - 1 + 0.05 * (-1)**j * wave))
    a.insert("y", np.full(n, 0.1 * wave))
    a.insert("z", np.zeros(n))
    f["atoms"] = a
    return f

def well(f):
    a = f["atoms"]
    q, y, z = a["x"] - reference, a["y"], a["z"]
    f.meta["energy"] = float(np.sum((q*q - 1)**2 + y*y + z*z))
    a["fx"], a["fy"], a["fz"] = 4*q*(1 - q*q), -2*y, -2*z

def coupling(f):
    a = f["atoms"]
    q = a["x"] - reference
    d = q - q.mean()
    f.meta["energy"] = float(3 * np.sum(d*d))
    a["fx"] = -6*d
    a["fy"] = a["fz"] = np.zeros(n)

frames = [image(i/16) for i in range(17)]
band = atv.path.NEB(frames[-1], frames[1:-1], 2.0, climb_after=5, ftol=1e-8, max_step=0.05, memory=8)
band.set_evaluator(well, continuous=True)
band.set_evaluator(coupling, continuous=True)

def run():
    return band.run(frames[0], steps)
)py";
    if (PyRun_SimpleString(setup.c_str()) != 0)
        throw std::runtime_error("NEB setup failed. Check that this build and molpy are on PYTHONPATH");
    auto* globals = PyModule_GetDict(PyImport_AddModule("__main__"));
    auto* call = PyDict_GetItemString(globals, "run");
    auto run = [&] {
        auto* result = PyObject_CallNoArgs(call);
        if (!result)
        {
            PyErr_Print();
            throw std::runtime_error("Python NEB.run failed");
        }
        Py_DECREF(result);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (PyRun_SimpleString(R"py(
converged = band.converged and 0 < band.climbing_image < 16
barrier = band.images[band.climbing_image].meta["energy"] - band.images[0].meta["energy"]
iterations = band.iterations
)py") != 0)
        throw std::runtime_error("Could not read the evaluated band");
    s.metric("images", 17, "count");
    s.metric("iterations", PyLong_AsDouble(PyDict_GetItemString(globals, "iterations")), "count");
    s.check_invariant("convergence", PyDict_GetItemString(globals, "converged") == Py_True ? 0. : 1., 0., "flag",
                      "Converged with an interior climbing image");
    s.check_oracle("barrier", PyFloat_AsDouble(PyDict_GetItemString(globals, "barrier")), sites, 0., 1e-8, "eV",
                   "Coupled quartic at q = y = z = 0, relative to the uniform q = -1 minimum");
}
} // namespace
