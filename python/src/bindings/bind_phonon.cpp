/// @file bind_phonon.cpp
/// @brief Crystal finite displacements and reciprocal-space interpolation.
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <mutex>
#include <utility>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#endif
#include "atomiverse/cpu/task/task_spec.h"

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)                             \
    && defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_NEIGHBOR)
#define ATV_PHONON_CUDA
#include "atomiverse/cuda/vibration/internal/phonon.h"
#endif

using namespace ATV;
using namespace ATV::cpu::vib;

namespace {

bool cuda_device(const std::string& device) {
    if (device == "cpu")
        return false;
#ifdef ATV_PHONON_CUDA
    if (device == "cuda")
        return true;
#endif
    throw std::invalid_argument("Unavailable Phonon device: " + device);
}

struct Path : PhononDispersion {
    bool gpu;
    explicit Path(const std::string& device) : gpu(cuda_device(device)) {}
};

struct PhononHandle {
    bool gpu;
    double step;
    bool refine;
#ifdef ATV_PHONON_CUDA
    potentials::LJKernel lj{};
    double cutoff = 0, skin = 0;
#endif
    // The frame must outlive driver teardown. All output belongs to the
    // result, so never write a displaced frame back into the caller.
    cpu::Frame unit{0};
    Phonon driver;
    bool built = false;
    std::mutex running;

    PhononHandle(int a, int b, int c, double displacement, bool richardson,
                 const std::string& device)
        : gpu(cuda_device(device)), step(displacement), refine(richardson),
          driver(a, b, c, displacement, richardson) {}

    Phonon& configurable() {
        if (built)
            throw std::runtime_error("Configure Phonon before the first run()");
        return driver;
    }

    PhononResult run(nb::object frame) {
        std::unique_lock lock(running, std::try_to_lock);
        if (!lock)
            throw std::runtime_error("This Phonon is already running");
        auto ref = borrow_molpy_frame(frame);
        unit = cpu::from_molpy_for_run(*ref, driver.units().name());
        if (!built) {
            if (!gpu)
                driver.build();
            built = true;
        }
        nb::gil_scoped_release release;
#ifdef ATV_PHONON_CUDA
        if (gpu)
            return ATV::cuda::vib::internal::finite_displacements(
                unit, driver.na, driver.nb, driver.nc, step, refine, lj, cutoff,
                skin);
#endif
        return driver.run(unit);
    }
};

MatrixArray rows_array(const auto& rows, std::size_t columns) {
    std::vector<double> data;
    data.reserve(rows.size() * columns);
    for (const auto& row : rows)
        data.insert(data.end(), row.begin(), row.end());
    return to_matrix_array(data, rows.size(), columns);
}

} // namespace

void bind_phonon(nb::module_& m) {
    using R = PhononResult;
    nb::class_<R>(
        m, "PhononResult",
        "Supercell Gamma spectrum with all 3N modes, including translations.")
        .def_ro("n_atoms", &R::n_atoms)
        .def_ro("n_unit", &R::n_unit)
        .def_ro("na", &R::na)
        .def_ro("nb", &R::nb)
        .def_ro("nc", &R::nc)
        .def_ro("frequency_units", &R::frequency_units)
        .def_ro("hessian_units", &R::hessian_units)
        .def_prop_ro(
            "frequencies",
            [](const R& r) {
                return to_vector_array(
                    {r.frequencies.data(), r.frequencies.size()});
            },
            nb::rv_policy::move, "Ascending signed wavenumbers (3N,) in cm^-1.")
        .def_prop_ro(
            "hessian",
            [](const R& r) {
                return to_matrix_array({r.hessian.data(), r.hessian.size()},
                                       r.hessian.shape(0), r.hessian.shape(1));
            },
            nb::rv_policy::move,
            "Cartesian force constants (3N, 3N) in eV/Angstrom^2.")
        .def_prop_ro(
            "normal_modes",
            [](const R& r) {
                return to_matrix_array(
                    {r.normal_modes.data(), r.normal_modes.size()},
                    r.normal_modes.shape(0), r.normal_modes.shape(1));
            },
            nb::rv_policy::move,
            "Mass-weighted eigenvectors as columns (3N, 3N).");

    nb::class_<PhononHandle> phonon(
        m, "Phonon",
        "Periodic finite differences in metal "
        "units. Configure before the first run. CUDA requires a periodic "
        "orthorhombic cell and a single untyped LJCut.");
    phonon
        .def(nb::init<int, int, int, double, bool, const std::string&>(),
             nb::arg("na") = 1, nb::arg("nb") = 1, nb::arg("nc") = 1,
             nb::arg("displacement") = kHessianStepAngstrom,
             nb::arg("richardson") = false, nb::kw_only(),
             nb::arg("device") = "cpu",
             "Use a positive finite displacement in Angstrom on either side of "
             "equilibrium. Set richardson=True to include twice that step and "
             "cancel the leading error.")
        .def("run", &PhononHandle::run, nb::arg("frame"),
             "Return a PhononResult without modifying the molpy unit cell. "
             "Masses follow atomic_number (Z=1..18).");
#ifdef ATV_HAS_POTENTIALS
    phonon.def(
        "set_evaluator",
        [](PhononHandle& self, const cpu::task::PairLJCutParams& p) {
#ifdef ATV_PHONON_CUDA
            if (self.gpu) {
                self.configurable();
                if (self.lj.cutoff() != 0 || p.typed() || p.s12 != 1
                    || p.s13 != 1 || p.s14 != 1 || p.tail || !(p.cutoff > 0)
                    || !(p.sigma > 0) || !(p.epsilon >= 0))
                    throw std::invalid_argument(
                        "CUDA Phonon requires one single-type LJCut without "
                        "exclusions or tails");
                self.lj = {p.epsilon, p.sigma * p.sigma, p.cutoff * p.cutoff,
                           0};
                return;
            }
#endif
            self.configurable().set_evaluator(
                cpu::task::internal::make_pair_lj_cut(p));
        },
        nb::arg("comp"), "Append an LJCut force source (eV, Angstrom).");
#endif
#ifdef ATV_HAS_NEIGHBOR
    phonon.def(
        "set_neighbor",
        [](PhononHandle& self, const cpu::task::NeighborListParams& p) {
#ifdef ATV_PHONON_CUDA
            if (self.gpu) {
                self.configurable();
                if (self.cutoff != 0 || !(p.cutoff > 0))
                    throw std::invalid_argument(
                        "CUDA Phonon requires one NeighborList with positive "
                        "cutoff");
                self.cutoff = p.cutoff;
                self.skin = p.skin;
                return;
            }
#endif
            self.configurable().set_neighbor(
                cpu::md::NeighborList<>{p.cutoff, p.skin, 1, 0, true});
        },
        nb::arg("comp"),
        "Install a NeighborList. CUDA extends the search by the largest "
        "displacement.");
#endif

    using Bands = PhononDispersionResult;
    nb::class_<Bands>(m, "PhononDispersionResult",
                      "Unit-cell phonons on a reciprocal path.")
        .def_ro("na", &Bands::na)
        .def_ro("nb", &Bands::nb)
        .def_ro("nc", &Bands::nc)
        .def_ro("n_atoms_unit", &Bands::n_atoms_unit)
        .def_ro("n_branches", &Bands::n_branches)
        .def_prop_ro(
            "qfrac", [](const Bands& r) { return rows_array(r.qfrac, 3); },
            nb::rv_policy::move, "Fractional reciprocal coordinates (Q, 3).")
        .def_prop_ro(
            "frequencies_cm",
            [](const Bands& r) {
                return rows_array(r.frequencies_cm, r.n_branches);
            },
            nb::rv_policy::move,
            "Ascending signed wavenumbers (Q, 3n) in cm^-1.");

    nb::class_<Path>(m, "PhononDispersion",
                     "Interpolate a supercell Hessian using shortest periodic "
                     "images. CUDA requires a periodic orthorhombic cell.")
        .def(nb::init<const std::string&>(), nb::kw_only(),
             nb::arg("device") = "cpu")
        .def_prop_rw(
            "qfrac", [](const Path& p) { return rows_array(p.qfrac, 3); },
            [](Path& p, std::vector<std::array<double, 3>> points) {
                for (const auto& q : points)
                    for (double x : q)
                        if (!std::isfinite(x))
                            throw std::invalid_argument(
                                "qfrac must contain finite fractional "
                                "coordinates");
                p.qfrac = std::move(points);
            },
            nb::rv_policy::move,
            "Assign (Q, 3) fractional reciprocal coordinates. Empty selects "
            "the diamond path.")
        .def(
            "set_diamond_path",
            [](Path& path, int n) { path.set_diamond_path(n); },
            nb::arg("n_seg") = 4,
            "Sample Gamma-X-W-L-Gamma-K with n_seg points per segment.")
        .def(
            "compute",
            [](const Path& path, const R& result, nb::object unit) {
                auto ref = borrow_molpy_frame(unit);
                auto frame = cpu::from_molpy_for_run(*ref, "metal");
                if (frame.nlocal() != result.n_unit)
                    throw std::invalid_argument(
                        "unit atom count must match PhononResult.n_unit");
                auto snapshot = path;
                nb::gil_scoped_release release;
#ifdef ATV_PHONON_CUDA
                if (snapshot.gpu)
                    return ATV::cuda::vib::internal::dispersion(snapshot,
                                                                result, frame);
#endif
                return snapshot.compute(result.hessian, frame, result.na,
                                        result.nb, result.nc);
            },
            nb::arg("result"), nb::arg("unit"),
            "Return PhononDispersionResult using the original unit frame and "
            "atom order.");
}
