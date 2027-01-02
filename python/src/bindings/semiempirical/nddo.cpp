/// @file python/src/bindings/semiempirical/nddo.cpp
/// @brief AM1, RM1, MNDO, PM3 and the AM1-BCC charges.
#include "semiempirical.h"

#include "../nddo_bindings.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"
#include "atomiverse/cpu/semiempirical/pddg_pm3.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "atomiverse/cpu/task/task_spec.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"
#endif
#ifdef ATV_HAS_MPI
#include <mpi.h>

#include "atomiverse/cpu/task/task_protocol.h"
#endif

using namespace ATV;

namespace
{

/// @brief AM1 energy and charges; the MPI launcher dispatches a task.
///
/// The task solves on the worker ranks, so the `last_*()` accessors read as empty
/// there, and the result holds what the task sends back: energy and charges.
ATV::semiempirical::NDDOResult run_am1(cpu::semiempirical::AM1& method, const nb::object& frame_obj)
{
#ifdef ATV_HAS_MPI
    if (cpu::task::LauncherGate{}.active())
    {
        if (method.sto6g())
            throw std::runtime_error("AM1 with STO-6G overlaps requires "
                                     "a local run");
        auto [frame, work] = import_method_frame(method, frame_obj);
        cpu::task::AM1Params p{};
        p.charge = method.charge();
        p.multiplicity = method.multiplicity();
        p.max_iter = method.max_iter();
        p.density_tol = method.density_tol();
        p.energy_tol = method.energy_tol();
        const std::string profile{units::frame_profile(work)};
        const auto reference = units::reduced_reference(work);
        const auto task_style = profile == "electronic" ? units::Style::metal : units::frame_style(work);
        const bool convert = profile != units::style_name(task_style);
        cpu::task::TaskSpec spec{cpu::task::SinglePointTask{p, task_style}};
        cpu::Frame result(0);
        method.reset_history();
        {
            nb::gil_scoped_release release;
            cpu::task::TaskDispatcher dispatcher(MPI_COMM_WORLD);
            result =
                dispatcher.dispatch(spec, convert ? units::convert(work, units::style_name(task_style)) : work).frame;
            if (convert)
                result = units::convert(std::move(result), profile, reference);
        }
        // The task also computes forces. run() leaves those of the Frame.
        for (auto key : {kEnergy, kEnergyElectronic})
            work.meta.get(key) = result.meta.get(key);
        std::copy_n(result.span(kAtom_charge).data(), work.nlocal(), work.span(kAtom_charge).data());
        // A solve that does not converge fails the task.
        ATV::semiempirical::NDDOResult solved;
        solved.converged = true;
        solved.total_energy_ev = units::convert(work, "electronic").meta.get(kEnergy);
        solved.energy_ha = solved.total_energy_ev * units::kEvInHartree;
        solved.mulliken_charges.assign(work.span(kAtom_charge).data(), work.span(kAtom_charge).data() + work.nlocal());
        publish_energy(work, *frame);
        return solved;
    }
#endif
    return method_energy(method, frame_obj);
}

MatrixArray density_matrix(const std::vector<double>& packed, std::size_t n)
{
    if (packed.empty())
        return to_matrix_array({}, 0, 0);
    auto dense = cpu::linalg::RealMatrix::from_shape({n, n});
    cpu::semiempirical::NDDOMatrixBuilder{}.packed_to_dense(packed, static_cast<int>(n), dense);
    // A symmetric matrix has the same contiguous layout by rows and by columns.
    return to_matrix_array({dense.data(), dense.size()}, n, n);
}

template <class AM1BCCCharges>
void bind_bcc(nb::module_& m, const char* name)
{
    using cpu::semiempirical::AM1;
    // Molecular charge models accept the chemical graph, not a compute Frame.
    nb::class_<AM1BCCCharges>(m, name,
                              "AM1-BCC or ABCG2 charges at the molecule's current geometry. "
                              "assign(molecule) returns an owned float64 array in graph atom order "
                              "without modifying the input molpy.Atomistic. Geometry optimization "
                              "is a separate operation; correction is independent of GAFF "
                              "generation.")
        .def(nb::init<AM1, std::string_view>(), nb::arg("method") = AM1{}, nb::arg("correction") = "bcc")
        .def(
            "assign",
            [](AM1BCCCharges& self, const nb::object& molecule, const std::string& source_units, nb::object reference) {
                auto atomistic = nb::module_::import_("molpy").attr("Atomistic");
                if (!nb::isinstance(molecule, atomistic))
                {
                    throw nb::type_error("AM1BCCCharges.assign expects a "
                                         "molpy.Atomistic molecular graph");
                }
                // Atomistic.to_frame fills a coordinate one atom lacks with
                // 0.0, which would put that atom at the origin silently.
                // Refuse on the graph, before the frame exists.
                std::size_t index = 0;
                for (nb::handle atom : molecule.attr("atoms"))
                {
                    nb::object keys = atom.attr("keys")();
                    for (const char* axis : {"x", "y", "z"})
                    {
                        if (!nb::cast<bool>(keys.attr("__contains__")(axis)))
                        {
                            throw nb::value_error(("AM1BCCCharges: atom " + std::to_string(index) + " has no '" + axis +
                                                   "' coordinate [A]; every atom needs x, y "
                                                   "and z")
                                                      .c_str());
                        }
                    }
                    ++index;
                }
                auto frame = molecule.attr("to_frame")();
                // A coordinate an atom lacks is a null cell of its column;
                // the native frame would read it as 0, so refuse it here.
                nb::object atoms = frame.attr("__getitem__")("atoms");
                for (const char* axis : {"x", "y", "z"})
                {
                    // An absent column is refused natively, by name.
                    if (PyObject_IsTrue(atoms.attr("keys")().attr("__contains__")(axis).ptr()) != 1)
                        continue;
                    nb::object mask = atoms.attr("validity")(axis);
                    if (mask.is_none())
                        continue;
                    for (nb::handle held : mask)
                    {
                        if (PyObject_IsTrue(held.ptr()) != 1)
                        {
                            throw nb::value_error(
                                (std::string("AM1BCCCharges: coordinate atoms.") + axis + " is missing on some atoms")
                                    .c_str());
                        }
                    }
                }
                nb::module_::import_("atomiverse.units")
                    .attr("annotate")(frame, source_units, nb::arg("reference") = reference);
                auto transport = borrow_molpy_frame(frame);
                std::vector<double> charges;
                {
                    nb::gil_scoped_release release;
                    charges = self.assign(*transport);
                }
                return to_vector_array(charges);
            },
            nb::arg("molecule"), nb::arg("units") = "electronic", nb::arg("reference") = nb::none(),
            "Return partial charges [source charge units] in molecule atom "
            "order without "
            "mutation. "
            "Requires a complete molpy.Atomistic with x/y/z coordinates [A].")
        .def("last_am1_result", &AM1BCCCharges::last_am1_result, nb::rv_policy::reference_internal,
             "AM1 result before equivalencing and correction; borrowed.")
        .def_prop_ro("correction", &AM1BCCCharges::correction)
        .def("needs_equivalencing", &AM1BCCCharges::needs_equivalencing);
}

} // namespace

void bind_nddo(nb::module_& m)
{
    using cpu::semiempirical::AM1;
    using cpu::semiempirical::AM1BCCCharges;
    using cpu::semiempirical::AM1Result;

    bind_nddo_method<AM1>(m, "AM1", "cpu", true, &run_am1);
    bind_nddo_method<cpu::semiempirical::RM1>(m, "RM1", "cpu", true);
    bind_nddo_method<cpu::semiempirical::MNDO>(m, "MNDO", "cpu");
    bind_nddo_method<cpu::semiempirical::PDDGPM3>(m, "PDDGPM3", "cpu");
    bind_nddo_method<cpu::semiempirical::PM3>(m, "PM3", "cpu");

    // ── AM1Result (= NDDOResult) ──
    nb::class_<AM1Result, ATV::electronic::EnergyResult>(
        m, "AM1Result", "NDDO result. Unavailable orbital channels have empty arrays and NaN gaps.")
        .def_ro("heat_of_formation_kcal_mol", &AM1Result::heat_of_formation_kcal_mol,
                "Heat of formation [kcal/mol]: the energy released or "
                "consumed in forming this molecule from its elements in their "
                "standard states — the quantity AM1 was parameterized "
                "against, built here from the total energy by the standard "
                "recipe (subtract the tabulated isolated-atom energies, add "
                "the experimental atomic heats of formation).")
        .def_ro("total_energy_ev", &AM1Result::total_energy_ev,
                "Total energy [eV]: electrons plus core-core repulsion, energy_ha in eV.")
        .def_prop_ro(
            "orbital_energies_ev", [](const AM1Result& r) { return to_vector_array(r.orbital_energies_ev); },
            nb::rv_policy::move, "Restricted orbital energies in ascending order [eV]. Returns a copy.")
        .def_prop_ro(
            "occupations", [](const AM1Result& r) { return to_vector_array(r.occupations); }, nb::rv_policy::move,
            "Restricted occupations in orbital order [e]. Returns a copy.")
        .def_ro("homo_lumo_gap_ev", &AM1Result::homo_lumo_gap_ev,
                "Restricted LUMO minus HOMO [eV]. NaN if either level is missing.")
        .def_prop_ro(
            "alpha_orbital_energies_ev",
            [](const AM1Result& r) { return to_vector_array(r.alpha_orbital_energies_ev); }, nb::rv_policy::move,
            "Alpha orbital energies in ascending order [eV]. Returns a copy.")
        .def_prop_ro(
            "alpha_occupations", [](const AM1Result& r) { return to_vector_array(r.alpha_occupations); },
            nb::rv_policy::move, "Alpha occupations in orbital order [e]. Returns a copy.")
        .def_ro("alpha_homo_lumo_gap_ev", &AM1Result::alpha_homo_lumo_gap_ev,
                "Alpha LUMO minus HOMO [eV]. NaN if either level is missing.")
        .def_prop_ro(
            "beta_orbital_energies_ev", [](const AM1Result& r) { return to_vector_array(r.beta_orbital_energies_ev); },
            nb::rv_policy::move, "Beta orbital energies in ascending order [eV]. Returns a copy.")
        .def_prop_ro(
            "beta_occupations", [](const AM1Result& r) { return to_vector_array(r.beta_occupations); },
            nb::rv_policy::move, "Beta occupations in orbital order [e]. Returns a copy.")
        .def_ro("beta_homo_lumo_gap_ev", &AM1Result::beta_homo_lumo_gap_ev,
                "Beta LUMO minus HOMO [eV]. NaN if either level is missing.")
        .def_prop_ro(
            "density_matrix",
            [](const AM1Result& r) {
                return density_matrix(r.packed_density, r.occupations.size() + r.alpha_occupations.size());
            },
            nb::rv_policy::move, "Copy of the spin-summed AO density [e] in Frame atom order, or (0, 0) if absent.")
        .def_prop_ro(
            "alpha_density_matrix",
            [](const AM1Result& r) { return density_matrix(r.packed_alpha_density, r.alpha_occupations.size()); },
            nb::rv_policy::move, "Copy of the unrestricted alpha AO density [e], or (0, 0) if absent.")
        .def_prop_ro(
            "beta_density_matrix",
            [](const AM1Result& r) { return density_matrix(r.packed_beta_density, r.beta_occupations.size()); },
            nb::rv_policy::move, "Copy of the unrestricted beta AO density [e], or (0, 0) if absent.")
        .def_ro("n_alpha", &AM1Result::n_alpha, "Alpha valence electron count [e] for UHF, or None.")
        .def_ro("n_beta", &AM1Result::n_beta, "Beta valence electron count [e] for UHF, or None.")
        .def_prop_ro(
            "spin_populations", [](const AM1Result& r) { return to_vector_array(r.spin_populations); },
            nb::rv_policy::move, "Alpha minus beta population [e] per atom in Frame order, or an empty array.")
        .def_ro("spin_squared", &AM1Result::spin_squared, "UHF expectation of total spin squared [ℏ²], or None.")
        .def_ro("mulliken_charges", &AM1Result::mulliken_charges,
                "Per-atom partial charges [e] by Mulliken population "
                "analysis — each electron's population is split among the "
                "atomic orbitals it occupies and summed per atom, then "
                "subtracted from the atom's valence-electron count. Always "
                "double precision, unlike the frame's charge column.")
        .def_prop_ro(
            "dipole_debye",
            [](const AM1Result& result) -> std::optional<VectorArray> {
                if (!result.dipole_debye)
                    return std::nullopt;
                return to_vector_array(*result.dipole_debye);
            },
            nb::rv_policy::move, "Cartesian molecular dipole [D] about the input origin, or None if unavailable.")
        .def_prop_ro("dipole_norm_debye", &AM1Result::dipole_norm_debye,
                     "Magnitude of the molecular dipole [D], or None if unavailable.")
        .def_ro("forces_ev_a", &AM1Result::forces_ev_a,
                "Nuclear forces [eV/A], flat (fx0, fy0, fz0, fx1, ...) over "
                "3 * n_atoms. Empty until a force evaluation ran on THIS "
                "object. Energy-only run() clears this channel.")
        .def_ro("reference", &AM1Result::reference, "Literature reference for the parameterization.");

    // All method aliases refer to the one canonical NDDOResult C++ type.
    m.attr("RM1Result") = m.attr("AM1Result");
    m.attr("MNDOResult") = m.attr("AM1Result");
    m.attr("PDDGPM3Result") = m.attr("AM1Result");
    m.attr("PM3Result") = m.attr("AM1Result");

    bind_bcc<AM1BCCCharges>(m, "AM1BCCCharges");
#ifdef ATV_HAS_CUDA
    bind_bcc<cuda::semiempirical::AM1BCCCharges>(m, "_CudaAM1BCCCharges");
#endif
}
