#include <Python.h>

#include "atomiverse/core/internal/scope_exit.h"
#include "build_info.h"
#include "perf.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace
{
using namespace atv_perf;

// atv_perf run --case scf.mbd-density-cpu --size 4 --threads 1 --warmup 1 --repeats 1
// Parallel methanols 9 Bohr apart. Include the public TS force call needed to obtain volumes.
// AMD EPYC 9655, 24 atoms, one active thread, best of five alternating warm calls.
// Atomiverse 40.31183 s, PySCF 2.15.1 with signed level 3, HORTON 2.3.5 neutral tables
// and libMBD 0.16.0 (15 nodes, beta=0.83, a=6) 1.15814 s. RHF thresholds 1e-11 and 1e-12.
ATV_PERF_CASE(s, {"scf.mbd-density-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Python RHF/STO-3G density, Hirshfeld volumes and MBD@rsSCS on methanol",
                  {"pbe"}})
{
    const int count = s.size(4);
    if (count < 1)
        throw UsageError("--size must be positive");

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    auto status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("Could not initialize Python for molecular MBD");
    const ATV::detail::ScopeExit finalize(Py_Finalize);

    const auto setup = "n = " + std::to_string(count) + R"py(
import atomiverse as atv
import molpy
import numpy as np

xyz = np.tile([[.02, .18, .1], [2.61, .53, .48], [-.84, 1.89, -.25],
               [-.38, -1.16, -1.51], [-.93, -.36, 1.84], [3.38, -1.1, .72]], (n, 1))
xyz[:, 2] += np.repeat(9.0 * np.arange(n), 6)

def evaluate():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = None
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.tile(np.array([6, 8, 1, 1, 1, 1], dtype=np.uint32), n))
    atoms.insert("mass", np.tile([12.011, 15.999, 1.008, 1.008, 1.008, 1.008], n))
    for axis, coord in zip("xyz", xyz.T):
        atoms.insert(axis, coord / 1.8897261245650618)
    frame["atoms"] = atoms
    hf = atv.scf.RHF("STO-3G", charge=0, max_iter=150)
    hf.set_convergence(1e-11, residual=1e-12)
    ts = atv.scf.TkatchenkoScheffler(hf, sr=0.94, damping=20)
    ts.calc_forces(frame)
    volumes = np.array([atom.volume for atom in ts.correction.atoms])
    frame["atoms"].insert("hirshfeld_ratio", volumes)
    mbd = atv.scf.MBD()
    energy = mbd.calc_energy(frame)
    alpha = mbd.screened_alpha
    if not hf.converged() or alpha.size != 6 * n or not np.all(np.isfinite(alpha) & (alpha > 0)):
        raise ValueError("Invalid MBD result or unconverged RHF density")
    return energy
)py";
    if (PyRun_SimpleString(setup.c_str()) != 0)
        throw std::runtime_error("Cannot prepare methanol chain. Check PYTHONPATH for atomiverse and molpy");
    auto* main = PyImport_AddModule("__main__");
    double energy = 0;
    const auto run = [&] {
        auto* result = PyObject_CallMethod(main, "evaluate", nullptr);
        if (!result)
        {
            PyErr_Print();
            throw std::runtime_error("Molecular MBD calculation failed");
        }
        energy = PyFloat_AsDouble(result);
        Py_DECREF(result);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (!std::isfinite(energy) || energy >= 0)
        throw std::runtime_error("Invalid MBD energy");
    s.metric("atoms", 6 * count, "count");
    s.metric("energy", energy, "Ha");
    if (count == 4)
    {
        s.check_oracle("dispersion", energy, -0.0065021312271618115, 1e-8, 0, "Ha",
                       "PySCF 2.15.1 RHF/STO-3G level 3, HORTON 2.3.5 neutral tables, libMBD 0.16.0 rsSCS");
    }
}
} // namespace
