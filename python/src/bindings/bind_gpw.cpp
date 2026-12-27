/// @file Periodic restricted GPW on a borrowed molpy Frame.
#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "xc_names.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#endif

namespace {
using namespace ATV::cpu::gpw;

// Keep Python results independent of the next solve without copying AO matrices.
struct Summary {
    double e_total;
    double e_disp;
    bool converged;
    int iters;

    explicit Summary(const GpwResult& r)
        : e_total(r.e_total), e_disp(r.e_disp), converged(r.converged),
          iters(r.iters) {}
};

// A native build infers n_occ only once. Track the species used for that
// inference and invalidate it before every rebuild, including failed ones.
template <class Method>
struct PeriodicGpw {
    Method solver;
    std::vector<int> species;

    PeriodicGpw(std::vector<Kind> kinds, double cutoff, const std::string& xc,
                double tol, int max_iter, int depth, double eps,
                std::optional<ATV::pw::D2> dispersion, std::array<bool, 3> axes)
        : solver(std::move(kinds), cutoff, xc_from_name(xc), {},
                 std::move(dispersion)) {
        require_gpw_xc(solver.xc);
        if (solver.kinds.empty())
            throw std::invalid_argument("Supply at least one Kind");
        std::set<molrs::Element> elements;
        for (const auto& k : solver.kinds)
            if (!elements.insert(k.element).second)
                throw std::invalid_argument(
                    "Duplicate Kind for the same atomic number");
        if (!std::isfinite(cutoff) || cutoff <= 0 || !std::isfinite(tol)
            || tol <= 0 || max_iter <= 0 || depth < 0 || !(eps > 0 && eps < 1))
            throw std::invalid_argument(
                "Require positive finite cutoff_ry, tol and max_iter, "
                "diis_depth >= 0 and 0 < eps_default < 1");
        solver.stress_axes = axes;
        solver.tol = tol;
        solver.max_iter = max_iter;
        solver.diis_depth = depth;
        solver.eps_default = eps;
    }

    ATV::cpu::Frame import_frame(const molrs::FrameRef& ref,
                                 bool building = false) const {
        auto work = ATV::cpu::from_molpy(ref, "electronic");
        if (!(work.box.volume() > 0) || !std::isfinite(work.box.volume()))
            throw std::invalid_argument(
                "GPW requires a periodic box with positive finite volume");
        if (!building) {
            const int* z = work.span(ATV::kAtom_atomic_number);
            if (species.empty())
                throw std::logic_error(
                    "Call build(frame) before run or forces");
            if (!std::equal(species.begin(), species.end(), z,
                            z + work.nlocal()))
                throw std::invalid_argument(
                    "Atomic numbers changed, call build(frame) again");
        }
        return work;
    }
};
template <class Method>
void bind_method(nb::module_& m, const char* name) {
    using Handle = PeriodicGpw<Method>;
    nb::class_<Handle>(
        m, name,
        "Neutral closed-shell periodic Γ GPW with fixed occupations and one "
        "density grid. cutoff_ry is in Ry, tol in Ha and eps_default is the "
        "Gaussian screening threshold. dispersion accepts atomiverse.pw.D2 "
        "with an inclusive cutoff in Bohr. stress_axes selects x, y and z.")
        .def(nb::init<std::vector<Kind>, double, const std::string&, double,
                      int, int, double, std::optional<ATV::pw::D2>,
                      std::array<bool, 3>>(),
             nb::arg("kinds"), nb::arg("cutoff_ry"), nb::arg("xc"),
             nb::kw_only(), nb::arg("tol") = 1e-8, nb::arg("max_iter") = 100,
             nb::arg("diis_depth") = 6, nb::arg("eps_default") = 1e-8,
             nb::arg("dispersion") = nb::none(),
             nb::arg("stress_axes") = std::array<bool, 3>{true, true, true})
        .def_prop_ro("xc",
                     [](const Handle& self) { return xc_name(self.solver.xc); })
        .def_prop_ro(
            "last_result",
            [](const Handle& self) {
                return Summary(self.solver.last_result());
            },
            "Scalar snapshot of the most recent SCF.")
        .def(
            "build",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                self.species.clear();
                auto work = self.import_frame(*ref, true);
                const int* z = work.span(ATV::kAtom_atomic_number);
                self.solver.n_occ = 0;
                nb::gil_scoped_release release;
                self.solver.build(work);
                self.species.assign(z, z + work.nlocal());
            },
            nb::arg("frame"),
            "Validate the periodic orthorhombic cell and infer neutral "
            "occupations. Rebuild if atomic numbers change.")
        .def(
            "run",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                {
                    nb::gil_scoped_release release;
                    self.solver.run(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return Summary(self.solver.last_result());
            },
            nb::arg("frame"),
            "Return a GpwResult and publish energy in Frame units. Check "
            "converged before using the energy.")
        .def(
            "stress",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                std::array<double, 6> sigma;
                {
                    nb::gil_scoped_release release;
                    sigma = self.solver.stress(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return sigma;
            },
            nb::arg("frame"),
            "Return mechanical stress (xx, yy, zz, xy, xz, yz) in eV/Å³. "
            "Shear and disabled axes are zero.")
        .def(
            "forces",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                std::vector<double> flat;
                {
                    nb::gil_scoped_release release;
                    self.solver.forces(work);
                    const auto x = work.span(ATV::kAtom_fx);
                    const auto y = work.span(ATV::kAtom_fy);
                    const auto z = work.span(ATV::kAtom_fz);
                    flat.reserve(3 * work.nlocal());
                    for (int i = 0; i < work.nlocal(); ++i)
                        flat.insert(flat.end(), {x[i], y[i], z[i]});
                }
                ATV::cpu::to_molpy(work, *ref);
                return to_force_array(flat);
            },
            nb::arg("frame"),
            "Run one SCF, publish energy and forces in Frame units and return "
            "an independent (N, 3) array in eV/Å. Raises RuntimeError on "
            "nonconvergence.");
}
} // namespace

void bind_gpw(nb::module_& m) {
    nb::class_<Kind>(
        m, "Kind", "One species with a named Gaussian basis and GTH potential.")
        .def(
            "__init__",
            [](Kind* self, int atomic_number, const std::string& basis,
               const std::string& potential) {
                if (atomic_number < 1 || atomic_number > 118)
                    throw std::invalid_argument(
                        "atomic_number must be in 1..118");
                auto element = static_cast<molrs::Element>(atomic_number);
                new (self) Kind(element, GaussianBasis(element, basis),
                                GthPotential(element, potential));
            },
            nb::arg("atomic_number"), nb::arg("basis"), nb::arg("potential"))
        .def_prop_ro("atomic_number",
                     [](const Kind& k) { return static_cast<int>(k.element); });
    nb::class_<Summary>(m, "GpwResult", "Independent scalar SCF result.")
        .def_ro("e_total", &Summary::e_total, "Total energy in Hartree.")
        .def_ro("e_disp", &Summary::e_disp,
                "Dispersion contribution included in e_total, in Hartree.")
        .def_ro("converged", &Summary::converged, "Whether the SCF converged.")
        .def_ro("iters", &Summary::iters, "SCF iteration count.");
    bind_method<GpwDft>(m, "GpwDft");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_method<ATV::cuda::gpw::GpwDft>(m, "CudaGpwDft");
#endif
}
