#include <Python.h>

#include "atomiverse/core/internal/scope_exit.h"
#include "build_info.h"
#include "perf.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
using namespace atv_perf;

// atv_perf run --case scf.ao-cross-overlap-cpu --size 128 --threads 1 --warmup 0 --repeats 1
// H-(Gly)128-OH, 899 atoms, 5389 to 9112 AOs, 1925 S-orthonormal sine columns.
// One warm-up pair then five alternating pairs against PySCF 2.15.1 project_mo_nr2nr.
// AMD EPYC 9655, one thread each, best times 14.8633 s here and 86.9473 s for PySCF.
ATV_PERF_CASE(s, {"scf.ao-cross-overlap-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Project neutral polyglycine occupied trial columns from 6-31G to distorted def2-SVP",
                  {"default"}})
{
    const int residues = s.size(128);
    if (residues < 1)
        throw UsageError("Polyglycine needs at least one residue");
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    auto status = PyConfig_SetBytesString(&config, &config.executable, build_info::kPythonExecutable);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status))
        throw std::runtime_error("Cannot initialize Python for orbital projection");
    const ATV::detail::ScopeExit finalize([] { Py_FinalizeEx(); });

    const std::string path = std::string(build_info::kSourceDir) + "/benchmarks/perf/scf/ao_cross_overlap.py";
    std::ifstream file(path);
    std::ostringstream script;
    if (!(script << file.rdbuf()))
        throw std::runtime_error("Cannot read " + path);
    script << "\nargs = prepare(" << residues << ")\n";
    if (PyRun_SimpleString(script.str().c_str()) != 0)
        throw std::runtime_error("Cannot prepare polyglycine");
    auto* globals = PyModule_GetDict(PyImport_AddModule("__main__"));
    auto* call = PyDict_GetItemString(globals, "evaluate");
    auto* args = PyDict_GetItemString(globals, "args");
    const auto run = [&] {
        auto* result = PyObject_CallObject(call, args);
        if (!result)
        {
            PyErr_Print();
            throw std::runtime_error("Orbital projection failed");
        }
        const int stored = PyDict_SetItemString(globals, "projection", result);
        Py_DECREF(result);
        if (stored != 0)
            throw std::runtime_error("Cannot retain projection result");
    };
    s.warmup(run);
    s.measure(1, "call", run);
    if (PyRun_SimpleString(R"py(
source_frame, target_frame, occupied = args
y, target_rank, column_rank = projection
t = atv.scf.OrbitalProjection("6-31G", "def2-SVP").cross_overlap(source_frame, target_frame)
metric = atv.scf.OrbitalProjection("def2-SVP", "def2-SVP").cross_overlap(target_frame, target_frame)
residual = float(np.max(np.abs(metric @ y - t @ occupied)))
norm = float(np.linalg.norm(y))
)py") != 0)
        throw std::runtime_error("Cannot check projected orbitals");
    s.metric("atoms", 7 * residues + 3, "count");
    s.metric("coefficient_norm", PyFloat_AsDouble(PyDict_GetItemString(globals, "norm")), "1");
    s.check_invariant("normal_equations", PyFloat_AsDouble(PyDict_GetItemString(globals, "residual")), 1e-9, "1",
                      "S Y = T C");
    s.check_invariant("column_loss",
                      std::abs(PyLong_AsDouble(PyDict_GetItemString(globals, "column_rank")) - (15. * residues + 5.)),
                      0., "count", "Neutral occupied trial space retains its rank");
}
} // namespace
