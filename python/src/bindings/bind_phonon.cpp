/// @file bind_phonon.cpp
/// @brief Crystal finite displacements and reciprocal-space interpolation.
#include "bind_modules.h"
#include "cartesian_hessian.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <mutex>
#include <utility>

#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/vibration/internal/phonon_dimensions.h"
#include "atomiverse/cpu/vibration/phonon.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/sw.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#endif
#ifdef ATV_HAS_PW
#include "atomiverse/cpu/planewave/pw.h"
#endif
#include "atomiverse/cpu/task/task_spec.h"

using namespace ATV;
using namespace ATV::cpu::vib;

namespace
{

struct PhononHandle
{
    Phonon driver;
    std::mutex running;

    PhononHandle(int a, int b, int c, bool asr) : driver(a, b, c, asr) {}

    Phonon& configurable()
    {
        if (driver.is_built())
            throw std::runtime_error("Configure Phonon before the first run()");
        return driver;
    }

    std::unique_lock<std::mutex> acquire()
    {
        std::unique_lock lock(running, std::try_to_lock);
        if (!lock)
            throw std::runtime_error("This Phonon is already running");
        return lock;
    }

    PhononResult run_from_cartesian(const nb::object& frame, const ATV::python::CartesianInput& input)
    {
        auto lock = acquire();
        auto ref = borrow_molpy_frame(frame);
        auto work = cpu::from_molpy_for_run(*ref, driver.units().name());
        const int n = cpu::vib::internal::supercell_atoms(work.nlocal(), driver.na(), driver.nb(), driver.nc());
        auto h = ATV::python::copy_cartesian_hessian(input, std::size_t{3} * n);
        nb::gil_scoped_release release;
        return driver.run_from_cartesian(work, std::move(h));
    }

    PhononResult run(const nb::object& frame)
    {
        auto lock = acquire();
        auto ref = borrow_molpy_frame(frame);
        auto unit = cpu::from_molpy_for_run(*ref, driver.units().name());
        if (!driver.is_built())
            driver.build();
        nb::gil_scoped_release release;
        return driver.run(unit);
    }
};

cpu::Frame dispersion_frame(const PhononResult& result, const nb::object& unit)
{
    auto ref = borrow_molpy_frame(unit);
    auto frame = cpu::from_molpy_for_run(*ref, "metal");
    if (frame.nlocal() != result.n_unit)
        throw std::invalid_argument("unit atom count must match PhononResult.n_unit");
    return frame;
}

using ModeArray = nb::ndarray<nb::numpy, std::complex<double>, nb::ndim<3>>;

std::optional<ModeArray> mode_array(const std::optional<xt::xtensor<std::complex<double>, 3>>& data)
{
    if (!data)
        return std::nullopt;
    return to_owned_array<ModeArray, std::complex<double>>({data->data(), data->size()},
                                                           {data->shape(0), data->shape(1), data->shape(2)});
}

MatrixArray rows_array(const auto& rows, std::size_t columns)
{
    std::vector<double> data;
    data.reserve(rows.size() * columns);
    for (const auto& row : rows)
        data.insert(data.end(), row.begin(), row.end());
    return to_matrix_array(data, rows.size(), columns);
}

} // namespace

void bind_phonon(nb::module_& m)
{
    using R = PhononResult;
    nb::class_<R>(m, "PhononResult", "Supercell Gamma spectrum with all 3N modes, including translations.")
        .def_ro("n_atoms", &R::n_atoms)
        .def_ro("n_unit", &R::n_unit)
        .def_ro("na", &R::na)
        .def_ro("nb", &R::nb)
        .def_ro("nc", &R::nc)
        .def_ro("frequency_units", &R::frequency_units)
        .def_ro("hessian_units", &R::hessian_units)
        .def_prop_ro(
            "frequencies", [](const R& r) { return to_vector_array({r.frequencies.data(), r.frequencies.size()}); },
            nb::rv_policy::move, "Ascending signed wavenumbers (3N,) in cm^-1.")
        .def_prop_ro(
            "hessian",
            [](const R& r) {
                return to_matrix_array({r.hessian.data(), r.hessian.size()}, r.hessian.shape(0), r.hessian.shape(1));
            },
            nb::rv_policy::move, "Cartesian force constants (3N, 3N) in eV/Angstrom^2.")
        .def_prop_ro(
            "normal_modes",
            [](const R& r) {
                return to_matrix_array({r.normal_modes.data(), r.normal_modes.size()}, r.normal_modes.shape(0),
                                       r.normal_modes.shape(1));
            },
            nb::rv_policy::move, "Mass-weighted eigenvectors as columns (3N, 3N).");

    nb::class_<PhononHandle> phonon(
        m, "Phonon", "Supercell phonons from finite displacements or supplied Cartesian force constants.");
    phonon
        .def(nb::init<int, int, int, bool>(), nb::arg("na") = 1, nb::arg("nb") = 1, nb::arg("nc") = 1, nb::kw_only(),
             nb::arg("acoustic_sum_rule") = false)
        .def_prop_ro(
            "acoustic_sum_rule", [](const PhononHandle& self) { return self.driver.acoustic_sum_rule(); },
            "Project out Cartesian translations before mass weighting and interpolation.")
        .def("run_from_cartesian", &PhononHandle::run_from_cartesian, nb::arg("frame"),
             nb::arg("hessian_ev_ang2").noconvert(),
             "Return all 3N modes from a finite symmetric float64 [3N,3N] supercell matrix in eV/Å². "
             "Order by ia, ib, ic, unit atom, xyz. Masses follow atomic_number (Z = 1–42, 44–60, 62–83 or 90–92). "
             "No evaluator or neighbor list is needed.")
        .def("run", &PhononHandle::run, nb::arg("frame"),
             "Return a PhononResult without modifying the molpy unit cell. "
             "Masses follow atomic_number (Z = 1–42, 44–60, 62–83 or 90–92).");
#ifdef ATV_HAS_POTENTIALS
    phonon.def(
        "set_evaluator",
        [](PhononHandle& self, const cpu::task::PairLJCutParams& p) {
            self.configurable().set_evaluator(cpu::task::internal::make_pair_lj_cut(p));
        },
        nb::arg("comp"), "Append an LJCut force source (eV, Angstrom).");
    phonon.def(
        "set_evaluator",
        [](PhononHandle& self, cpu::StillingerWeber& comp) { self.configurable().set_evaluator_ref(comp); },
        nb::arg("comp"), nb::keep_alive<1, 2>(),
        "Append a Stillinger-Weber force source. Set a NeighborList covering comp.neighbor_cutoff.");
#endif
#ifdef ATV_HAS_PW
    phonon.def(
        "set_evaluator", [](PhononHandle& self, cpu::pw::PW& method) { self.configurable().set_evaluator_ref(method); },
        nb::arg("comp"), nb::keep_alive<1, 2>(),
        "Keep PW alive for all displacements. Configure its grid and k points for the expanded periodic cell. "
        "Every displaced SCF must converge.");
#endif
#ifdef ATV_HAS_NEIGHBOR
    phonon.def(
        "set_neighbor",
        [](PhononHandle& self, const cpu::task::NeighborListParams& p) {
            self.configurable().set_neighbor(cpu::NeighborList<>{p.cutoff, p.skin, 1, 0, true});
        },
        nb::arg("comp"), "Install a NeighborList checked on every displacement.");
#endif

    using Bands = PhononDispersionResult;
    nb::class_<Bands>(m, "PhononDispersionResult", "Unit-cell phonons on a reciprocal path.")
        .def_ro("na", &Bands::na)
        .def_ro("nb", &Bands::nb)
        .def_ro("nc", &Bands::nc)
        .def_ro("n_atoms_unit", &Bands::n_atoms_unit)
        .def_ro("n_branches", &Bands::n_branches)
        .def_prop_ro(
            "qfrac", [](const Bands& r) { return rows_array(r.qfrac, 3); }, nb::rv_policy::move,
            "Fractional reciprocal coordinates (Q, 3).")
        .def_prop_ro(
            "frequencies_cm", [](const Bands& r) { return rows_array(r.frequencies_cm, r.n_branches); },
            nb::rv_policy::move, "Ascending signed wavenumbers (Q, 3n) in cm^-1.")
        .def_prop_ro(
            "dynamical_matrices", [](const Bands& r) { return mode_array(r.dynamical_matrices); }, nb::rv_policy::move,
            "Hermitian complex128 (Q, 3n, 3n) in Hartree/Bohr²/amu, or None.")
        .def_prop_ro(
            "normal_modes", [](const Bands& r) { return mode_array(r.normal_modes); }, nb::rv_policy::move,
            "Dimensionless orthonormal mass-weighted complex128 columns (Q, 3n, 3n) "
            "in signed frequency order, or None. Phases and degenerate bases are arbitrary.");

    using Path = PhononDispersion;
    nb::class_<Path>(m, "PhononDispersion", "Interpolate a supercell Hessian using shortest periodic images.")
        .def(nb::init<>())
        .def_prop_ro(
            "qfrac", [](const Path& p) { return rows_array(p.qfrac(), 3); }, nb::rv_policy::move,
            "Chosen (Q, 3) fractional reciprocal coordinates, empty for the default path.")
        .def("set_qfrac", &Path::set_qfrac, nb::arg("qfrac"),
             "Choose (Q, 3) finite fractional reciprocal coordinates. An empty "
             "list selects the diamond path.")
        .def("set_diamond_path", &Path::set_diamond_path, nb::arg("n_seg") = 4,
             "Sample Gamma-X-W-L-Gamma-K with n_seg points per segment.")
        .def(
            "gamma_frequencies_cm",
            [](const Path& path, const R& result, const nb::object& unit,
               const std::vector<std::array<double, 3>>& directions,
               const std::vector<std::array<std::array<double, 3>, 3>>& born_charges,
               const std::array<std::array<double, 3>, 3>& dielectric) {
                auto frame = dispersion_frame(result, unit);
                std::vector<std::vector<double>> rows;
                {
                    nb::gil_scoped_release release;
                    rows = path.gamma_frequencies_cm(result.hessian, frame, result.na, result.nb, result.nc, directions,
                                                     born_charges, dielectric, result.acoustic_sum_rule);
                }
                return rows_array(rows, std::size_t{3} * result.n_unit);
            },
            nb::arg("result"), nb::arg("unit"), nb::kw_only(), nb::arg("directions"), nb::arg("born_charges"),
            nb::arg("dielectric"), nb::rv_policy::move,
            "Return ascending signed (Q, 3N) Γ limits in cm^-1 from analytic zero-field IFCs of a 3D insulator. "
            "Supply nonzero Cartesian directions (Q, 3), neutral Born tensors (N, 3, 3) in e in unit atom order "
            "(polarization, displacement) and symmetric positive definite relative electronic dielectric (3, 3). "
            "Invalid values raise ValueError. The fractional path is unchanged.")
        .def(
            "compute",
            [](const Path& path, const R& result, const nb::object& unit, bool with_modes) {
                auto frame = dispersion_frame(result, unit);
                // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): set_qfrac may run without our GIL.
                const auto snapshot = path;
                nb::gil_scoped_release release;
                return snapshot.compute(result.hessian, frame, result.na, result.nb, result.nc,
                                        result.acoustic_sum_rule, with_modes);
            },
            nb::arg("result"), nb::arg("unit"), nb::kw_only(), nb::arg("with_modes") = false,
            "Return PhononDispersionResult using the original unit frame and "
            "atom order. Projected results average equivalent cell origins before "
            "interpolation. Raw results use only the home cell. Set with_modes=True for dynamical_matrices and "
            "normal_modes with phase exp(+2πi q·R) and no nonanalytic LO–TO correction.")
        .def(
            "compute_from_cartesian",
            [](const Path& path, const nb::object& unit, const nb::object& supercell,
               const ATV::python::CartesianInput& input, int na, int nb, int nc, const std::string& units) {
                if (units != "eV/Angstrom^2")
                    throw std::invalid_argument("Declare hessian_units='eV/Angstrom^2'");
                auto unit_ref = borrow_molpy_frame(unit);
                auto super_ref = borrow_molpy_frame(supercell);
                auto frame = cpu::from_molpy_for_run(*unit_ref, "metal");
                auto repeated = cpu::from_molpy_for_run(*super_ref, "metal");
                const auto dim = cpu::vib::internal::phonon_dimension(frame.nlocal(), na, nb, nc);
                if (static_cast<std::size_t>(repeated.nlocal()) != dim / 3)
                    throw std::invalid_argument("PhononDispersion: expected N repeated atoms");
                auto h = ATV::python::copy_cartesian_hessian(input, dim);
                // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): set_qfrac may run without our GIL.
                const auto snapshot = path;
                nb::gil_scoped_release release;
                return snapshot.compute_from_cartesian(frame, repeated, h, na, nb, nc);
            },
            nb::arg("unit"), nb::arg("supercell"), nb::arg("hessian").noconvert(), nb::arg("na"), nb::arg("nb"),
            nb::arg("nc"), nb::kw_only(), nb::arg("hessian_units"),
            "Interpolate a full symmetric float64 Cartesian Hessian in eV/Angstrom^2. "
            "Supply periodic frames with atomic_number as for Phonon, ordered by ia, ib, ic, basis, then xyz. "
            "Return all signed branches in cm^-1 without forces or acoustic correction.");
}
