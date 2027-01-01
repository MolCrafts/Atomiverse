/// @file python/src/bindings/bind_semiempirical.cpp
/// @brief Semiempirical bindings: the NDDO methods, GFN-xTB, IPEA-xTB, DFTB
///        and the AM1-BCC / ABCG2 charge model.
///
/// StdaXtb solves a singlet eigenproblem on an owned snapshot. For evaluators, `calc_energy(frame)` writes energy and charges
/// to the borrowed molpy.Frame, `calc_forces(frame)` also writes and returns the
/// forces, and the `last_*()` methods read the results of the last evaluation
/// (`method_entry.h`).

#include "bind_modules.h"
#include "energy_result.h"
#include "k_points.h"
#include "method_entry.h"
#include "molpy_frame_bridge.h"
#include "nddo_bindings.h"
#include "result_array.h"

#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#endif
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/semiempirical/mndo.h"
#include "atomiverse/cpu/semiempirical/pm3.h"
#include "atomiverse/cpu/semiempirical/rm1.h"
#include "atomiverse/cpu/semiempirical/stda_xtb.h"
#include "atomiverse/cpu/task/task_spec.h"

#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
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
        auto frame = borrow_molpy_frame(frame_obj);
        cpu::Frame work = cpu::from_molpy(*frame);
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

template <class Class>
void bind_cell_stress(Class& cls)
{
    cls.def(
        "calc_stress",
        [](Class::Type& self, nb::object frame_obj) {
            require_no_launcher();
            auto fref = borrow_molpy_frame(std::move(frame_obj));
            auto work = cpu::from_molpy(*fref);
            std::array<double, 6> stress{};
            {
                nb::gil_scoped_release release;
                stress = self.calc_stress(work);
            }
            publish_energy(work, *fref);
            return stress;
        },
        nb::arg("frame"),
        "Write energy, charges and extensive virial in Frame units. "
        "Return intensive stress (xx, yy, zz, xy, xz, yz) in the "
        "Frame pressure unit (eV/A^3 for electronic units). "
        "Shear components are tensor entries at Gamma and on supported k meshes.");
}

/// @brief Convergence, iteration cap and mixing of an SCC method.
template <class Class>
void bind_scc_controls(Class& cls)
{
    using Method = Class::Type;
    cls.def("set_convergence", &Method::set_convergence, nb::arg("tol"),
            "Set the largest accepted change of a charge in one iteration [e].")
        .def("set_max_iter", &Method::set_max_iter, nb::arg("max_iter"),
             "Set the iteration cap. A solve that reaches it raises RuntimeError.")
        .def("set_mixing", &Method::set_mixing, nb::arg("fraction"),
             "Set the share of the output charges in the next input, in (0, 1].")
        .def_prop_ro("tol", &Method::tol, "Largest accepted charge change [e].")
        .def_prop_ro("max_iter", &Method::max_iter, "Iteration cap.")
        .def_prop_ro("mix_beta", &Method::mix_beta, "Mixing fraction.");
}

template <class Class>
void bind_last_bond_orders(Class& cls)
{
    using Method = Class::Type;
    cls.def(
        "last_bond_orders",
        [](const Method& self) {
            const auto n = self.last_charges().size();
            return to_matrix_array(self.last_bond_orders(), n, n);
        },
        "Dimensionless Wiberg bond orders in Frame order. Returns a symmetric (N, N) copy with zero diagonal, "
        "or an empty (0, 0) array when no converged result is available.");
}

template <class Method, class... Base>
void bind_gfn1(nb::module_& m, const char* name, const char* device)
{
    nb::class_<Method, Base...> cls(m, name,
                                    "GFN1-xTB for H/C/N/O, plus P and S on CPU. The energy is "
                                    "the electronic Helmholtz free energy.");
    cls.def_prop_ro("device", [device](const Method&) { return device; })
        .def(nb::init<int, int, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.)
        .def_prop_ro("charge", &Method::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &Method::multiplicity, "One plus the unpaired electron count. CUDA requires one.")
        .def_prop_ro("electronic_temperature", &Method::electronic_temperature, "Electronic temperature in kelvin.");
    bind_scc_controls(cls);
    bind_entries(cls);
    bind_last_results(cls);
    bind_last_scc(cls);
    bind_last_thermal(cls);
    if constexpr (std::is_same_v<Method, cpu::semiempirical::GFN1>)
    {
        bind_last_bond_orders(cls);
        bind_cell_stress(cls);
        cls.def(nb::init<int, int, double, cpu::semiempirical::DftbBoundary>(), nb::arg("charge"),
                nb::arg("multiplicity"), nb::arg("electronic_temperature"), nb::arg("boundary"))
            .def_prop_ro("boundary", &Method::boundary, "Isolated cluster or neutral periodic cell at Gamma.")
            .def("set_solvation", &Method::set_solvation, nb::arg("model").none(),
                 "Pass GBSA('water') for aqueous GBSA with the GFN1 fit. "
                 "Use an ALPB solvent during molecular SCC or None for vacuum.")
            .def_prop_ro("solvation", &Method::solvation, nb::rv_policy::copy)
            .def("last_solvation_energy", &Method::last_solvation_energy,
                 "Solvent free energy at the accepted density in Frame units.");
        cls.def("set_electric_field", &Method::set_electric_field, nb::arg("field"),
                "Apply a uniform field [Eh/(e Bohr)] at the input origin. Set (0, 0, 0) to disable.")
            .def_prop_ro("electric_field", &Method::electric_field, "Cartesian field [Eh/(e Bohr)], initially zero.");
        cls.def(
               "last_orbital_energies",
               [](const Method& method) { return to_vector_array(method.last_orbital_energies()); },
               "Owned copy of all accepted spatial levels in ascending order [eV]. Empty before success, "
               "after failure or after an SCC control change.")
            .def("last_homo_lumo_gap", &Method::last_homo_lumo_gap,
                 "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.");
    }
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

void bind_semiempirical(nb::module_& m)
{
    using cpu::semiempirical::AM1;
    using cpu::semiempirical::AM1BCCCharges;
    using cpu::semiempirical::AM1Result;
    using cpu::semiempirical::DFTB0;
    using cpu::semiempirical::DFTB2;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbOnsiteIntegral;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::GFN0;
    using cpu::semiempirical::SlaterKosterSet;
    using cpu::semiempirical::TdDftbChannel;
    using cpu::semiempirical::TdDftbResult;
    using cpu::semiempirical::basis_data::DftbSpinConstant;

    using cpu::semiempirical::ALPB;
    nb::class_<ALPB>(m, "ALPB", "Implicit solvent in the equal-volume standard state.")
        .def(nb::init<std::string_view>(), nb::arg("solvent"))
        .def_prop_ro("solvent", &ALPB::solvent);

    using cpu::semiempirical::GBSA;
    nb::class_<GBSA>(m, "GBSA", "Molecular reaction field and solvent-accessible surface.")
        .def(nb::init<std::string_view>(), nb::arg("solvent"),
             "GFN1 selects its own equal-volume fit when set_solvation reads the name. "
             "Fitted GFN2 solvent in the equal-volume standard state.")
        .def_ro("solvent", &GBSA::solvent, "Solvent name for GFN2 or None for DFTB2.")
        .def(nb::init<double, std::map<int, double>, double, double, double>(), nb::arg("dielectric"), nb::arg("radii"),
             nb::arg("surface_tension"), nb::arg("probe_radius") = 1.4, nb::arg("smoothing") = 0.)
        .def_prop_ro(
            "dielectric", [](const GBSA& model) -> double { return model.dielectric; },
            "Relative solvent permittivity.")
        .def_ro("radii", &GBSA::radii, "Intrinsic radii by atomic number [Å].")
        .def_ro("surface_tension", &GBSA::surface_tension, "Surface free energy per area [eV/Å²].")
        .def_ro("smoothing", &GBSA::smoothing, "Surface half-width [Å]. Zero uses exact patches.")
        .def_ro("probe_radius", &GBSA::probe_radius, "Probe radius [Å].");

    bind_energy_result(m);
    bind_gfn1<cpu::semiempirical::GFN1, cpu::Component>(m, "GFN1", "cpu");
#ifdef ATV_HAS_CUDA
    bind_gfn1<cuda::semiempirical::GFN1>(m, "_CudaGFN1", "cuda");
#endif
    bind_nddo_method<AM1>(m, "AM1", "cpu", true, &run_am1);
    bind_nddo_method<cpu::semiempirical::RM1>(m, "RM1", "cpu", true);
    bind_nddo_method<cpu::semiempirical::MNDO>(m, "MNDO", "cpu");
    bind_nddo_method<cpu::semiempirical::PM3>(m, "PM3", "cpu");

    // ── AM1Result (= NDDOResult) ──
    nb::class_<AM1Result, ATV::electronic::EnergyResult>(m, "AM1Result", "Converged AM1 solve results (read-only).")
        .def_ro("heat_of_formation_kcal_mol", &AM1Result::heat_of_formation_kcal_mol,
                "Heat of formation [kcal/mol]: the energy released or "
                "consumed in forming this molecule from its elements in their "
                "standard states — the quantity AM1 was parameterized "
                "against, built here from the total energy by the standard "
                "recipe (subtract the tabulated isolated-atom energies, add "
                "the experimental atomic heats of formation).")
        .def_ro("total_energy_ev", &AM1Result::total_energy_ev,
                "Total energy [eV]: electrons plus core-core repulsion, energy_ha in eV.")
        .def_ro("mulliken_charges", &AM1Result::mulliken_charges,
                "Per-atom partial charges [e] by Mulliken population "
                "analysis — each electron's population is split among the "
                "atomic orbitals it occupies and summed per atom, then "
                "subtracted from the atom's valence-electron count. Always "
                "double precision, unlike the frame's charge column.")
        .def_ro("forces_ev_a", &AM1Result::forces_ev_a,
                "Nuclear forces [eV/A], flat (fx0, fy0, fz0, fx1, ...) over "
                "3 * n_atoms. Empty until a force evaluation ran on THIS "
                "object. Energy-only run() clears this channel.")
        .def_ro("reference", &AM1Result::reference, "Literature reference for the parameterization.");

    // Both method aliases refer to the one canonical NDDOResult C++ type.
    m.attr("RM1Result") = m.attr("AM1Result");
    m.attr("MNDOResult") = m.attr("AM1Result");
    m.attr("PM3Result") = m.attr("AM1Result");

    bind_bcc<AM1BCCCharges>(m, "AM1BCCCharges");
#ifdef ATV_HAS_CUDA
    bind_bcc<cuda::semiempirical::AM1BCCCharges>(m, "_CudaAM1BCCCharges");
#endif

    nb::class_<GFN0, cpu::Component> gfn0(
        m, "GFN0",
        "Non-SCC GFN0-xTB for isolated H/C/N/O/P/S molecules with restricted "
        "orbitals. The energy is the electronic Helmholtz free energy. Every evaluation "
        "replaces the atom charges with Hamiltonian EEQ charges (e).");
    gfn0.def(nb::init<int, int, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.)
        .def_prop_ro("electronic_temperature", &GFN0::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("charge", &GFN0::charge, "Net molecular charge (e).")
        .def_prop_ro("multiplicity", &GFN0::multiplicity, "Spin multiplicity 2S+1.");
    bind_entries(gfn0);
    bind_last_results(gfn0);
    bind_last_thermal(gfn0);

    using cpu::semiempirical::IPEA;
    nb::class_<IPEA, cpu::Component> ipea(m, "IPEA",
                                          "Restricted H/C/N/O IPEA-xTB free energy at 300 K, including open shells. "
                                          "P and S are also supported, with all five 3d orbitals. "
                                          "SCC failure raises RuntimeError. Call "
                                          "set_compute_vip or set_compute_vea for the vertical ionization energy or "
                                          "electron affinity. For isolated NVE dynamics pass the method to "
                                          "MD.set_evaluator, for vibrations to Hessian.set_evaluator, which "
                                          "copies the ground-state settings.");
    ipea.def(nb::init<int, int>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def_prop_ro("charge", &IPEA::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &IPEA::multiplicity, "Parent spin multiplicity 2S+1.")
        .def("set_compute_vip", &IPEA::set_compute_vip, nb::arg("enabled"),
             nb::arg("daughter_multiplicity") = nb::none(),
             "Choose parent multiplicity ±1 (default lower positive value). Omit when disabled. "
             "Also solve the ion with one electron less for the vertical ionization energy.")
        .def("set_compute_vea", &IPEA::set_compute_vea, nb::arg("enabled"),
             nb::arg("daughter_multiplicity") = nb::none(),
             "Choose parent multiplicity ±1 (default lower positive value). Omit when disabled. "
             "Also solve the ion with one electron more for the vertical electron affinity.")
        .def_prop_ro("vip_multiplicity", &IPEA::vip_multiplicity,
                     "Resolved daughter multiplicity or None when disabled.")
        .def_prop_ro("compute_vip", &IPEA::compute_vip, "Whether the ionization energy is computed.")
        .def_prop_ro("vea_multiplicity", &IPEA::vea_multiplicity,
                     "Resolved daughter multiplicity or None when disabled.")
        .def_prop_ro("compute_vea", &IPEA::compute_vea, "Whether the electron affinity is computed.")
        .def("last_vip", &IPEA::last_vip,
             "Vertical ionization energy in the units of last_energy(); NaN "
             "without compute_vip.")
        .def("last_vea", &IPEA::last_vea,
             "Vertical electron affinity in the units of last_energy(); NaN "
             "without compute_vea.");
    bind_scc_controls(ipea);
    bind_entries(ipea);
    bind_last_results(ipea);
    bind_last_scc(ipea);

    // ── SCC-DFTB2 ─────────────────────────────────────────────────────
    nb::enum_<DftbBoundary>(m, "DftbBoundary",
                            "Cluster or lattice Hamiltonian — an isolated molecule or a "
                            "supercell. These are DIFFERENT Hamiltonians, not an approximation of "
                            "one another: in SCC methods the lattice second-order term carries the "
                            "Ewald-summed 1/R interaction of every periodic image, which does not "
                            "vanish for a neutral cell because the charge distribution still has "
                            "a dipole. A large empty box is therefore NOT a way to get an "
                            "isolated molecule.")
        .value("cluster", DftbBoundary::cluster,
               "Molecule without a lattice sum. DFTB0 uses one minimum image per pair in a periodic box.")
        .value("lattice", DftbBoundary::lattice,
               "3-D lattice: image-summed H0/S/repulsive and, for SCC only, an Ewald-summed "
               "charge kernel.");

    using cpu::semiempirical::CPCMX;
    nb::class_<CPCMX>(m, "CPCMX", "CPCM-X free energy in water at 298.15 K (1 M gas and solution).")
        .def(nb::init<std::string_view>(), nb::arg("solvent"))
        .def_prop_ro("solvent", &CPCMX::solvent);
    using cpu::semiempirical::GFN2;
    nb::class_<GFN2, cpu::Component> gfn2(
        m, "GFN2",
        "Open shells at finite temperature use separate alpha and beta chemical potentials at spin_scale=0. "
        "Set electronic_temperature [K] for molecular Helmholtz free energy and forces. Default: "
        "H/C/N/O/F/P/S GFN2-xTB at 0 K. Set multiplicity to one plus the number of unpaired electrons. "
        "Use spin_scale=1 for collinear molecular spin polarization. Zero shares spatial orbitals. "
        "Lattice mode requires zero scale and a neutral singlet in a 3D periodic cell at Gamma.");
    gfn2.def(nb::init<int, int, DftbBoundary, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("boundary") = DftbBoundary::cluster, nb::arg("spin_scale") = 0.)
        .def(nb::init<int, int, DftbBoundary, double, double>(), nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("boundary") = DftbBoundary::cluster, nb::arg("spin_scale") = 0., nb::kw_only(),
             nb::arg("electronic_temperature"))
        .def_prop_ro("electronic_temperature", &GFN2::electronic_temperature, "Electronic temperature [K].")
        .def("set_spin_polarization", &GFN2::set_spin_polarization, nb::arg("scale"),
             "Replace the dimensionless shell spin coupling at fixed multiplicity. "
             "Use 1 for full molecular spin polarization or 0 to share spatial orbitals. "
             "Fermi filling requires zero scale.")
        .def(
            "last_dipole", [](const GFN2& method) { return to_vector_array(method.last_dipole()); },
            "Converged cluster dipole about the input origin [e·Bohr], x, y, z.")
        .def(
            "last_quadrupole", [](const GFN2& method) { return to_vector_array(method.last_quadrupole()); },
            "Traceless cluster quadrupole about the input origin [e·Bohr²], xx, xy, yy, xz, yz, zz.")
        .def_prop_ro("spin_scale", &GFN2::spin_scale, "Dimensionless shell spin coupling.")
        .def_prop_ro("boundary", &GFN2::boundary)
        .def_prop_ro("multiplicity", &GFN2::multiplicity, "Spin multiplicity 2S+1.")
        .def_prop_ro("charge", &GFN2::charge, "Net molecular charge [e].")
        .def("set_electric_field", &GFN2::set_electric_field, nb::arg("field"),
             "Replace the static Cartesian electric field [Eh/(e·Bohr)] at the input coordinate origin. "
             "Pass (0, 0, 0) to remove it. Nonzero fields require cluster boundary.")
        .def_prop_ro("electric_field", &GFN2::electric_field, "Uniform electric field [Eh/(e·Bohr)], initially zero.");
    bind_last_bond_orders(gfn2);
    gfn2.def("set_solvation", &GFN2::set_solvation, nb::arg("model").none(),
             "Use ALPB or fitted GBSA during molecular SCC, CPCMX for energies with integer occupations, "
             "or None for vacuum. CPCM-X gradients are unavailable.")
        .def_prop_ro("solvation", &GFN2::solvation, nb::rv_policy::copy)
        .def("last_gas_energy", &GFN2::last_gas_energy, "CPCM-X gas energy in Frame units.")
        .def("last_screened_energy", &GFN2::last_screened_energy, "CPCM-X conductor energy in Frame units.")
        .def("last_solvation_energy", &GFN2::last_solvation_energy,
             "ALPB or GBSA energy at the accepted density or CPCM-X solution minus gas energy in Frame units.");
    bind_scc_controls(gfn2);
    bind_entries(gfn2);
    bind_cell_stress(gfn2);
    bind_last_results(gfn2);
    bind_last_scc(gfn2);
    gfn2.def(
            "last_orbital_energies", [](const GFN2& method) { return to_vector_array(method.last_orbital_energies()); },
            "Ascending levels [eV], alpha for separate spin channels. Owned copy, empty without a result.")
        .def("last_homo_lumo_gap", &GFN2::last_homo_lumo_gap,
             "Gap [eV] at the integer alpha count before smearing. NaN without a spectrum or frontier pair.");
    bind_last_thermal(gfn2);
    gfn2.def(
            "last_alpha_occupations",
            [](const GFN2& method) { return to_vector_array(method.last_alpha_occupations()); },
            "Alpha occupations [e] in orbital energy order, with the count fixed by charge and multiplicity.")
        .def(
            "last_beta_occupations", [](const GFN2& method) { return to_vector_array(method.last_beta_occupations()); },
            "Beta occupations [e] in orbital energy order, with the count fixed by charge and multiplicity.");

    nb::class_<SlaterKosterSet>(m, "SlaterKosterSet",
                                "Read simple H/C/N/O SKF grids and spline repulsion once. Include both directions.")
        .def(nb::init<const std::filesystem::path&>(), nb::arg("directory"));
    nb::enum_<DftbSkSet>(m, "DftbSkSet",
                         "Which static Slater-Koster parameter set DFTB0 / DFTB2 / "
                         "DFTB3 uses. Both mio and 3ob are transcribed into "
                         "the library; there is no runtime .skf reader. "
                         "Hubbard U^d and collinear W are NOT part of the "
                         "SK set; give them through DFTB2.set_spin and "
                         "DFTB3.set_hubbard_derivatives.")
        .value("mio", DftbSkSet::MioSketch,
               "DFTB.org mio-1-1 H/C/N/O — onsite energies, Hubbard U, the "
               "two-centre grids and the spline repulsive.")
        .value("threeob", DftbSkSet::ThreeOb,
               "DFTB.org 3ob-3-1 organic CHNO. DFTB0 accepts neutral closed-shell clusters. "
               "DFTB0 also accepts closed-shell ions. "
               "DFTB3 also includes phosphorus and sulfur with d orbitals. "
               "DFTB2 accepts closed-shell molecules and ions, and open-shell clusters at 0 K with set_spin. "
               "For neutral closed-shell DFTB2 lattices at 0 K, set_k_points selects a mesh beyond Gamma.");

    nb::class_<DftbOnsiteIntegral>(
        m, "DftbOnsiteIntegral",
        "Symmetric on-site shell matrices [Hartree], flattened ss, sp, ps, pp or just ss for H.")
        .def(nb::init<int, std::vector<double>, std::vector<double>>(), nb::arg("z"), nb::arg("uu_ha"),
             nb::arg("ud_ha"))
        .def_ro("z", &DftbOnsiteIntegral::z, "Atomic number.")
        .def_ro("uu_ha", &DftbOnsiteIntegral::uu_ha, "Parallel-spin integrals [Hartree].")
        .def_ro("ud_ha", &DftbOnsiteIntegral::ud_ha, "Opposite-spin integrals [Hartree].");

    nb::class_<DftbSpinConstant>(m, "DftbSpinConstant",
                                 "One element's shell-resolved collinear spin constants W^A_ll' "
                                 "[Hartree], in the order (w_ss, w_sp, w_ps, w_pp). Give a table of "
                                 "these to DFTB2.set_spin; the published PBE set is "
                                 "kDftbSpinConstantsPbeHa.")
        .def(
            "__init__",
            [](DftbSpinConstant* self, int z, int n_shell, const std::array<std::array<double, 2>, 2>& w_ha) {
                new (self) DftbSpinConstant{z, n_shell, {{w_ha[0][0], w_ha[0][1]}, {w_ha[1][0], w_ha[1][1]}}};
            },
            nb::arg("z"), nb::arg("n_shell"), nb::arg("w_ha"))
        .def_ro("z", &DftbSpinConstant::z, "Atomic number Z (dimensionless).")
        .def_ro("n_shell", &DftbSpinConstant::n_shell, "Valence shells: 1 (s only) or 2 (s+p).")
        .def_prop_ro(
            "w_ha",
            [](const DftbSpinConstant& s) {
                return std::array<std::array<double, 2>, 2>{{std::array<double, 2>{s.w_ha[0][0], s.w_ha[0][1]},
                                                             std::array<double, 2>{s.w_ha[1][0], s.w_ha[1][1]}}};
            },
            "Shell-resolved W_ll' [Ha]; row-major [[ss, sp], [ps, pp]].");

    m.attr("kDftbSpinConstantsPbeHa") = nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
    m.attr("kDftbSpinConstantsLdaHa") = nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsLdaHa);

    using cpu::semiempirical::StdaXtb;
    using cpu::semiempirical::StdaXtbResult;
    nb::class_<StdaXtbResult>(m, "StdaXtbResult", "Vertical singlet sticks and selected configurations.")
        .def_prop_ro("pair_occ", &StdaXtbResult::pair_occ, "Zero-based occupied MO indices, primary pairs first.")
        .def_prop_ro("pair_virt", &StdaXtbResult::pair_virt, "Zero-based virtual MO indices in the full basis.")
        .def_prop_ro("n_primary", &StdaXtbResult::n_primary, "Pair count before perturbative promotion.")
        .def_prop_ro("gap_ev", &StdaXtbResult::gap_ev, "Shifted gaps [eV] in selected pair order.")
        .def_prop_ro("energy_ev", &StdaXtbResult::energy_ev, "Ascending excitation energies [eV].")
        .def_prop_ro("oscillator_strength", &StdaXtbResult::oscillator_strength,
                     "Dimensionless strengths including dark roots.")
        .def_prop_ro("residual_ha", &StdaXtbResult::residual_ha, "Residual norm per root [Ha].");
    nb::class_<StdaXtb>(m, "StdaXtb",
                        "Prepare isolated neutral H/C/N/O closed-shell singlets at 0 K from a Frame snapshot.")
        .def(
            "__init__",
            [](StdaXtb* self, nb::object frame_obj, double cutoff, double threshold) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                new (self) StdaXtb(work, cutoff, threshold);
            },
            nb::arg("frame"), nb::arg("energy_cutoff_ev"), nb::arg("pt_threshold_ha") = 1e-4,
            "Use a positive cutoff [eV] and nonnegative PT2 promotion threshold [Ha]. Leaves the Frame unchanged.")
        .def_prop_ro("energy_cutoff_ev", &StdaXtb::energy_cutoff_ev, "Inclusive upper energy bound [eV].")
        .def_prop_ro("pt_threshold_ha", &StdaXtb::pt_threshold_ha, "PT2 promotion threshold [Ha].")
        .def("solve", &StdaXtb::solve, nb::arg("n_states"), nb::call_guard<nb::gil_scoped_release>(),
             "Return the lowest positive singlets through the cutoff. Raises ValueError for unavailable counts.");

    nb::enum_<TdDftbChannel>(m, "TdDftbChannel", "Closed-shell TD-DFTB spin symmetry.")
        .value("singlet", TdDftbChannel::singlet)
        .value("triplet", TdDftbChannel::triplet);
    nb::class_<TdDftbResult>(m, "TdDftbResult", "Vertical excitations in eV. Matrices are flat row-major lists.")
        .def_ro("energy_ev", &TdDftbResult::energy_ev)
        .def_ro("oscillator_strength", &TdDftbResult::oscillator_strength)
        .def_ro("transition_dipole", &TdDftbResult::transition_dipole)
        .def_ro("ks_gap_ev", &TdDftbResult::ks_gap_ev)
        .def_ro("pair_occ", &TdDftbResult::pair_occ)
        .def_ro("pair_virt", &TdDftbResult::pair_virt)
        .def_ro("transition_charge", &TdDftbResult::transition_charge)
        .def_ro("casida_ev2", &TdDftbResult::casida_ev2)
        .def_ro("bloch_transition_charge", &TdDftbResult::bloch_transition_charge, "Mesh charges [e], pair by atom.")
        .def_ro("bloch_casida_ev2", &TdDftbResult::bloch_casida_ev2, "Hermitian mesh response [eV²], pair by pair.")
        .def_ro("pair_k_frac", &TdDftbResult::pair_k_frac, "Three fractional k coordinates per mesh pair.")
        .def_ro("pair_k_weight", &TdDftbResult::pair_k_weight, "Unfolded point weight per mesh pair.")
        .def_ro("n_pair", &TdDftbResult::n_pair)
        .def_ro("n_atoms", &TdDftbResult::n_atoms)
        .def_ro("channel", &TdDftbResult::channel)
        .def_ro("coupling_scale", &TdDftbResult::coupling_scale);

    bind_monkhorst_pack(m);
    bind_k_point_list(m);
    using cpu::semiempirical::DFTB3;
    using cpu::semiempirical::DftbThirdOrder;
    nb::enum_<DftbThirdOrder>(m, "DftbThirdOrder")
        .value("full", DftbThirdOrder::full, "On-site and off-site cubic terms.")
        .value("diagonal", DftbThirdOrder::diagonal, "On-site cubic terms only.");
    m.attr("k3obHubbardDerivsHa") = nb::cast(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
    nb::class_<DFTB3> dftb3(m, "DFTB3",
                            "Threeob frames containing P or S use s, p and d orbitals on those atoms "
                            "and the published Hubbard derivatives unless explicitly overridden. "
                            "For a mounted P or S lattice register a full NeighborList even at Gamma. "
                            "For CHNO choose threeob for a cluster (default) or lattice Ewald "
                            "(Gamma by default). For ions pass charge in e (positive removes electrons). "
                            "Use multiplicity > 1 and set_spin for open-shell threeob molecules at 0 K. "
                            "For a neutral closed shell pass electronic_temperature [K] to obtain Mermin "
                            "free energy and its forces. Ions, open shells and clusters with an explicit "
                            "temperature use the published Hubbard derivatives. Otherwise call "
                            "set_hubbard_derivatives. "
                            "For a lattice, calc_stress uses the sampling set by set_k_points. "
                            "Both 3ob boundaries use hydrogen damping with exponent 4.0 by default. "
                            "MD, Minimize, MC and Hessian borrow the method via set_evaluator. "
                            "Give NEB one method per image. "
                            "Call set_hydrogen_damping(3.5) or set_hydrogen_damping(None). Pass the "
                            "method to Evaluate.set_evaluator for a driver run.");
    dftb3.def(nb::init<DftbSkSet, int, int>(), nb::arg("sk_set"), nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, DftbBoundary, int, int>(), nb::arg("sk_set"), nb::arg("boundary"),
             nb::arg("charge") = 0, nb::arg("multiplicity") = 1)
        .def(nb::init<DftbSkSet, double>(), nb::arg("sk_set"), nb::kw_only(), nb::arg("electronic_temperature"))
        .def(nb::init<DftbSkSet, DftbBoundary, double>(), nb::arg("sk_set"), nb::arg("boundary"), nb::kw_only(),
             nb::arg("electronic_temperature"))
        .def_prop_ro("charge", &DFTB3::charge, "Total molecular charge in e. Positive removes electrons.")
        .def_prop_ro("electronic_temperature", &DFTB3::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("multiplicity", &DFTB3::multiplicity, "Spin multiplicity 2S+1.")
        .def("set_spin", &DFTB3::set_spin, nb::arg("w_ha"), nb::arg("shell_resolved") = false,
             "For open-shell threeob molecules at 0 K, supply spin constants [Ha], e.g. kDftbSpinConstantsPbeHa. "
             "Use the outer-shell diagonal by default or full shell matrices with shell_resolved=True. "
             "Open shells start with k3obHubbardDerivsHa and need a full molecular NeighborList in a driver.")
        .def_prop_ro("shell_resolved_spin", &DFTB3::shell_resolved_spin, "Separate s and p spin populations.")
        .def_prop_ro("spin_w_ha", &DFTB3::spin_w_ha, nb::rv_policy::copy, "Spin constants [Ha].")
        .def("last_mulliken_spin", &DFTB3::last_mulliken_spin, "Atomic alpha minus beta populations [e].")
        .def_prop_ro("sk_set", &DFTB3::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("boundary", &DFTB3::boundary, "Cluster or periodic lattice. MioSketch requires Gamma.")
        .def_prop_ro("neighbor_cutoff", &DFTB3::neighbor_cutoff,
                     "Periodic SCC and D3 cutoff [Å]. Open shells also need a list spanning the molecule.")
        .def("set_k_points", &DFTB3::set_k_points, nb::arg("sampling"),
             "Sample periodic threeob at 0 K with a MonkhorstPack mesh or a KPointList of nonnegative weights.")
        .def_prop_ro("k_points", &DFTB3::k_points, nb::rv_policy::copy, "Configured sampling, Gamma by default.")
        .def("set_third_order", &DFTB3::set_third_order, nb::arg("order"),
             "Select full (default) or diagonal third order for 3ob. Hydrogen damping is independent.")
        .def_prop_ro("third_order", &DFTB3::third_order, "Cubic charge approximation.")
        .def("set_hydrogen_damping", &DFTB3::set_hydrogen_damping, nb::arg("exponent").none(),
             "Set a finite positive exponent for 3ob X-H and H-H screening (default 4.0) in clusters or lattices. "
             "Pass None to keep full third order without damping. MioSketch accepts only None.")
        .def_prop_ro("hydrogen_damping", &DFTB3::hydrogen_damping, "Dimensionless damping exponent or None.")
        .def("set_hubbard_derivatives", &DFTB3::set_hubbard_derivatives, nb::arg("derivatives_ha"),
             "Set the Hubbard derivatives by atomic number [Ha]. Every element of the "
             "frame needs one. Use k3obHubbardDerivsHa for 3ob. Only a threeob cluster accepts "
             "an explicit table of 96 zeros for the second-order limit.")
        .def_prop_ro("hubbard_du_ha", &DFTB3::hubbard_du_ha,
                     "Hubbard derivatives by atomic number [Ha], or None until a table is set.")
        .def(
            "td_casida",
            [](const DFTB3& self, nb::object frame_obj, int n_states, int n_occ_window, int n_virt_window) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, n_occ_window, n_virt_window);
            },
            nb::arg("frame"), nb::arg("n_states"), nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0,
            "Return the lowest neutral closed-shell threeob singlets [eV] at 0 K with the full SCC charge Hessian. "
            "Uses Frame lengths and preserves the Frame and last results. Windows count frontier orbitals "
            "(0 means all, 512 pairs maximum). A zero or negative squared excitation energy raises RuntimeError.")
        .def("last_e2", &DFTB3::last_e2, "Quadratic SCC energy in the units of last_energy().")
        .def("last_e3", &DFTB3::last_e3, "Cubic SCC energy in the units of last_energy().");
    bind_scc_controls(dftb3);
    bind_entries(dftb3);
    bind_cell_stress(dftb3);
    bind_last_results(dftb3);
    bind_last_scc(dftb3);
    bind_last_thermal(dftb3);

    using cpu::semiempirical::DftbD4;
    nb::class_<DftbD4>(m, "DftbD4",
                       "Molecular D4(BJ) with EEQ2019 charges summing to DFTB2.charge. "
                       "Use method.set_dispersion(DftbD4(...)) to replace D3. "
                       "Omitted coefficients use the mio or 3ob fit for the selected terms.")
        .def(nb::init<bool, double, std::optional<double>, std::optional<double>, std::optional<double>>(),
             nb::arg("three_body") = false, nb::arg("s6") = 1., nb::arg("s8").none() = nb::none(),
             nb::arg("a1").none() = nb::none(), nb::arg("a2").none() = nb::none())
        .def_ro("three_body", &DftbD4::three_body, "Include neutral ATM triples (s9=1).")
        .def_ro("s6", &DftbD4::s6, "C6 scale (dimensionless).")
        .def_ro("s8", &DftbD4::s8, "C8 scale (dimensionless).")
        .def_ro("a1", &DftbD4::a1, "BJ radius scale (dimensionless).")
        .def_ro("a2", &DftbD4::a2, "BJ radius offset [Bohr].");

    using cpu::semiempirical::DftbD3;
    nb::class_<DftbD3>(m, "DftbD3",
                       "D3(BJ) dispersion for DFTB2 and DFTB3. The defaults are the published "
                       "DFTB3-D3(BJ) damping for an isolated cluster.")
        .def(
            "__init__",
            [](DftbD3* self, bool periodic, bool three_body, double cutoff, double s6, double s8, double a1,
               double a2) { new (self) DftbD3{periodic, three_body, cutoff, s6, s8, a1, a2}; },
            nb::arg("periodic") = DftbD3{}.periodic, nb::arg("three_body") = DftbD3{}.three_body,
            nb::arg("cutoff") = DftbD3{}.cutoff, nb::arg("s6") = DftbD3{}.s6, nb::arg("s8") = DftbD3{}.s8,
            nb::arg("a1") = DftbD3{}.a1, nb::arg("a2") = DftbD3{}.a2)
        .def_ro("periodic", &DftbD3::periodic,
                "Sum all images within the cutoff in a fully periodic cell, including triclinic cells.")
        .def_ro("three_body", &DftbD3::three_body, "Include Axilrod-Teller-Muto triples (s9=1).")
        .def_ro("cutoff", &DftbD3::cutoff, "Pair cutoff [Å]. CN and ATM edges are capped at 40 Bohr.")
        .def_ro("s6", &DftbD3::s6, "C6 scale (dimensionless).")
        .def_ro("s8", &DftbD3::s8, "C8 scale (dimensionless).")
        .def_ro("a1", &DftbD3::a1, "BJ radius scale (dimensionless).")
        .def_ro("a2", &DftbD3::a2, "BJ radius offset [Bohr].");
    dftb3
        .def("set_dispersion", &DFTB3::set_dispersion, nb::arg("d3").none(),
             "Add D3(BJ) energy, forces and lattice stress for threeob. Match periodic to the boundary or pass None.")
        .def_prop_ro("dispersion", &DFTB3::dispersion, nb::rv_policy::copy, "DftbD3 parameters or None.");
    nb::class_<DFTB0, cpu::Component> dftb0(
        m, "DFTB0",
        "Neutral closed-shell tight binding with mio-1-1 (default) or 3ob-3-1 (clusters only). "
        "For closed-shell molecular ions, pass charge in e. "
        "A mio lattice requires a global gap above 1e-8 Hartree.");
    dftb0
        .def(nb::init<DftbBoundary, DftbSkSet, int, double>(), nb::arg("boundary") = DftbBoundary::cluster,
             nb::arg("sk_set") = DftbSkSet::MioSketch, nb::kw_only(), nb::arg("charge") = 0,
             nb::arg("electronic_temperature") = 0.,
             "Positive electronic_temperature [K] selects molecular Fermi-Dirac filling at fixed electron "
             "count. Energy and forces then refer to the Mermin free energy. In a driver register a full "
             "NeighborList covering neighbor_cutoff.")
        .def_prop_ro("charge", &DFTB0::charge, "Molecular charge in e. Positive removes electrons. Default zero.")
        .def_prop_ro("electronic_temperature", &DFTB0::electronic_temperature, "Electronic temperature [K].")
        .def_prop_ro("sk_set", &DFTB0::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("neighbor_cutoff", &DFTB0::neighbor_cutoff,
                     "Cluster reach in Å, available before build. Zero for neutral mio clusters at 0 K. "
                     "For mio lattices, zero until prepared, then in Frame length units.")
        .def_prop_ro("boundary", &DFTB0::boundary, "Cluster or lattice Hamiltonian.")
        .def("set_k_points", &DFTB0::set_k_points, nb::arg("k_points"),
             "Select a Monkhorst-Pack mesh. Clusters accept only an unshifted 1x1x1 mesh at Gamma.")
        .def_prop_ro("k_points", &DFTB0::k_points, nb::rv_policy::copy, "Mesh, Gamma by default.")
        .def("last_stress", &DFTB0::last_stress, "Intensive tensor in Frame pressure units, zero when unrequested.")
        .def(
            "last_eigenvalues",
            [](const DFTB0& self) {
                const auto rows = self.last_eigenvalues();
                const auto cols = rows.empty() ? 0 : rows.front().size();
                std::vector<double> values;
                values.reserve(rows.size() * cols);
                for (const auto& row : rows)
                    values.insert(values.end(), row.begin(), row.end());
                return to_matrix_array(values, rows.size(), cols);
            },
            "Sampled k points by ascending band, in Frame energy units.");
    bind_entries(dftb0);
    bind_last_results(dftb0);
    bind_last_thermal(dftb0);
    bind_cell_stress(dftb0);

    // No Python base: DFTB2's cpu::Component base is not its first base
    // (Driver<scc::Phase> is), and the binding's base cast applies no pointer
    // offset. Drivers take it through concrete DFTB2& setters instead.
    nb::class_<DFTB2> dftb2(m, "DFTB2",
                            "SCC-DFTB2 (self-consistent-charge density-functional tight binding) "
                            "for H/C/N/O — Elstner et al., Phys. Rev. B 58, 7260 (1998). A "
                            "tight-binding valence Hamiltonian built from tabulated two-centre "
                            "integrals, with the atomic charges relaxed self-consistently. Costs "
                            "roughly a thousandth of a Gaussian-basis DFT solve and agrees with "
                            "reference energies on the same parameter set.\n\n"
                            "For mio clusters with atomic SCC and atomic spin, P and S use s, p and d orbitals. "
                            "See required mio-1-1 citations in benchmarks/perf/semiempirical/MIO.md.\n\n"
                            "SK set, boundary, charge, multiplicity and temperature are given at "
                            "construction, the other settings through the set_* methods. The same "
                            "object is a force source for MD and geometry optimisation.");
    dftb2
        .def(nb::init<SlaterKosterSet, DftbBoundary, int, int, double>(), nb::arg("sk_set"), nb::arg("boundary"),
             nb::arg("charge") = 0, nb::arg("multiplicity") = 1, nb::arg("electronic_temperature") = 0.,
             "Use imported SKF tables for a closed-shell cluster. Charge in e, temperature in K.")
        .def(nb::init<DftbSkSet, DftbBoundary, int, int, double>(), nb::arg("sk_set"),
             nb::arg("boundary") = DftbBoundary::lattice, nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.,
             "Construct with the Slater-Koster parameter set (DftbSkSet.mio "
             "or DftbSkSet.threeob), the boundary, net molecular charge [e], "
             "spin multiplicity 2S+1 and electronic_temperature [K]. A "
             "declared cell counts as a lattice, so an isolated molecule must "
             "say boundary=cluster. A positive temperature needs a "
             "mio cluster with fixed spin counts or a "
             "closed shell. Lattice mio shares one chemical potential across k points. "
             "For thermal open shells call set_spin(kDftbSpinConstantsPbeHa) before evaluation. "
             "Each spin has its own chemical potential. last_occupations() gives all alpha "
             "then all beta orbitals in increasing energy order within each spin [0 to 1 e]. "
             "For threeob, positive charge removes electrons and negative charge "
             "adds them. The singlet count must be even and fit the basis. At positive temperature "
             "energy, forces and stress use the Mermin free energy at fixed electron count. "
             "Open-shell threeob molecules need set_spin at 0 K. In a driver, register a full "
             "NeighborList covering the molecule. Standalone calls provide their own list. "
             "A threeob lattice must be neutral and closed-shell at 0 K. It uses undamped second-order "
             "SCC and needs a full NeighborList in a driver. Use set_k_points to sample threeob "
             "beyond the default Gamma point.")
        .def_prop_ro("neighbor_cutoff", &DFTB2::neighbor_cutoff, "Maximum periodic 3ob and D3 cutoff [Å].")
        .def_prop_ro("sk_set", &DFTB2::sk_set, "Slater-Koster parameter set.")
        .def_prop_ro("boundary", &DFTB2::boundary, "Cluster or lattice Hamiltonian (see DftbBoundary).")
        .def_prop_ro("charge", &DFTB2::charge, "Net molecular charge [e].")
        .def_prop_ro("multiplicity", &DFTB2::multiplicity,
                     "Spin multiplicity 2S+1. Anything but 1 runs the collinear "
                     "spin-polarized path and needs the constants of set_spin.")
        .def_prop_ro("electronic_temperature", &DFTB2::electronic_temperature, "Electronic temperature [K].")
        .def("set_range_separation", &DFTB2::set_range_separation, nb::arg("omega").none(),
             "calc_forces includes analytic long-range exchange derivatives in Frame units. "
             "Switch a restricted mio cluster to OB2 base LC-DFTB (omega=0.3 per Bohr), or restore mio with None.")
        .def_prop_ro("range_separation", &DFTB2::range_separation, "Inverse screening length [1/Bohr], or None.")
        .def("last_e_exchange", &DFTB2::last_e_exchange, "Long-range exchange in Frame energy units.")
        .def("last_homo_lumo_gap", &DFTB2::last_homo_lumo_gap, "LC HOMO-LUMO gap in Frame energy units, or None.")
        .def("set_shell_resolved_scc", &DFTB2::set_shell_resolved_scc, nb::arg("enabled"),
             "Mix mio cluster charge fluctuations by valence shell, independently of spin resolution.")
        .def_prop_ro("shell_resolved_scc", &DFTB2::shell_resolved_scc, "Whether SCC resolves valence shells.")
        .def("last_shell_populations", &DFTB2::last_shell_populations,
             "Gross Mulliken populations [e] by atom, s then p (only s for H). Available with shell SCC or FLL.")
        .def("set_hubbard_correction", &DFTB2::set_hubbard_correction, nb::arg("blocks"),
             "Self-consistent FLL for restricted mio H/C/N/O clusters at 0 K. Map atomic number to "
             "('s', 'p' or 'sp', U-J in eV). Use {} to disable. Enables last_shell_populations().")
        .def_prop_ro("hubbard_correction", &DFTB2::hubbard_correction, nb::rv_policy::copy,
                     "Selected FLL blocks and U-J [eV] by atomic number.")
        .def("set_onsite_correction", &DFTB2::set_onsite_correction, nb::arg("rows").none(),
             "Supply DftbOnsiteIntegral rows for every element or None to disable. Restricted mio clusters at 0 K "
             "without U, periodic D3, stress or TD response. Both ss entries must be zero. "
             "The SCC tolerance applies to each block entry and each atomic charge (block trace change).")
        .def_prop_ro("onsite_correction", &DFTB2::onsite_correction, nb::rv_policy::copy,
                     "Copy of the on-site integral rows [Hartree], or None.")
        .def("set_spin", &DFTB2::set_spin, nb::arg("w_ha") = std::vector<DftbSpinConstant>{},
             nb::arg("shell_resolved") = false, nb::arg("u_eff") = std::array<double, 96>{},
             "Set the on-site spin and Hubbard parameters together. w_ha are the "
             "collinear spin constants per element [Hartree], needed for "
             "multiplicity != 1 and for triplet td_casida; "
             "kDftbSpinConstantsPbeHa fits both SK sets. The atomic spin energy "
             "uses the diagonal of the highest occupied shell (H W_ss, C/N/O "
             "W_pp); shell_resolved uses the full matrices, for open-shell mio "
             "and threeob "
             "clusters. u_eff is the DFTB+U parameter per atomic number [eV], for "
             "mio at 0 K. Changing the mesh or u_eff clears corrected results. "
             "On a mesh, the equal-filling correction applies once to the weighted "
             "Mulliken populations. Forces use central differences of the corrected energy. "
             "With u_eff, calc_stress requires a Gamma-only lattice and includes the "
             "response of the SCC charges. An omitted argument is off.")
        .def_prop_ro("spin_w_ha", &DFTB2::spin_w_ha, "Spin constants per element [Hartree].")
        .def_prop_ro("shell_resolved_spin", &DFTB2::shell_resolved_spin,
                     "Whether open shells resolve the spin by shell.")
        .def_prop_ro("u_eff", &DFTB2::u_eff, "Effective Hubbard parameter per atomic number [eV].")
        .def("set_k_points", &DFTB2::set_k_points, nb::arg("k_points"),
             "Sample the Brillouin zone on a MonkhorstPack mesh. More than Gamma "
             "for a collinear open shell needs mio with boundary=lattice. "
             "For threeob, with +U or at positive electronic temperature, changing "
             "the mesh clears the last results and SCC convergence status.")
        .def_prop_ro("k_points", &DFTB2::k_points, nb::rv_policy::copy, "Monkhorst-Pack mesh; Gamma by default.")
        .def("set_solvation", &DFTB2::set_solvation, nb::arg("solvent").none(),
             "Couple GBSA to the molecular SCC loop. None restores vacuum.")
        .def_prop_ro("solvation", &DFTB2::solvation, nb::rv_policy::copy, "GBSA parameters or None.")
        .def("last_e_gb", &DFTB2::last_e_gb, "Electrostatic reaction energy in Frame energy units.")
        .def("last_e_surface", &DFTB2::last_e_surface, "Cavity surface energy in Frame energy units.")
        .def(
            "bands",
            [](const DFTB2& self, const std::vector<std::array<double, 3>>& path) {
                std::vector<double> values;
                {
                    nb::gil_scoped_release release;
                    values = self.bands(path);
                }
                return to_matrix_array(values, path.size(), values.size() / path.size());
            },
            nb::arg("path"),
            "After calc_energy, evaluate fractional reciprocal points at fixed density. Rows follow path order. "
            "Columns are ascending eigenvalues in Frame energy units, alpha then beta for open shells. No Fermi shift.")
        .def(
            "set_dispersion", [](DFTB2& self, DftbD4 d4) { self.set_dispersion(d4); }, nb::arg("d4"),
            "Replace any previous correction with molecular D4(BJ). Read resolved parameters from dispersion.")
        .def("set_dispersion", &DFTB2::set_dispersion, nb::arg("d3").none(),
             "Add the DFT-D3(BJ) correction with the given DftbD3 parameters; None removes it.")
        .def_prop_ro("dispersion", &DFTB2::dispersion, nb::rv_policy::copy, "DftbD3 or DftbD4 parameters, or None.")
        .def("set_electric_field", &DFTB2::set_electric_field, nb::arg("vector"),
             "Apply a uniform field [V/Å] during cluster SCC. The potential is zero at the Cartesian origin. "
             "Pass (0, 0, 0) to turn it off.")
        .def_prop_ro("electric_field", &DFTB2::electric_field, "Cartesian electric field [V/Å].")
        .def("set_ewald", &DFTB2::set_ewald, nb::arg("cutoff"), nb::arg("accuracy") = 1e-8,
             "Set the real-space cutoff [Å] and the relative accuracy in (0, 1) "
             "of the periodic charge kernel. The energy does not depend on the "
             "cutoff, only the split of the work.")
        .def_prop_ro("ewald_cutoff", &DFTB2::ewald_cutoff, "Real-space Ewald cutoff [Å].")
        .def_prop_ro("ewald_accuracy", &DFTB2::ewald_accuracy, "Relative Ewald accuracy.")
        .def("set_predictor", &DFTB2::set_predictor, nb::arg("order") = 3,
             "Extrapolate the starting charges from previous solves (Kolafa "
             "ASPC). Along a trajectory the converged Mulliken charges are a "
             "smooth function of time, so earlier steps predict the next "
             "one. This changes WHERE THE SCC STARTS, never where it "
             "converges: the residual gate is untouched, so the energy is "
             "the same and only the iteration count moves — about 1.5x fewer "
             "under thermal MD. Off by default; a single point has no "
             "history to extrapolate from.")
        .def_prop_ro("predictor_order", &DFTB2::predictor_order, "Order of the armed predictor, or None.")
        .def("reset_predictor", &DFTB2::reset_predictor,
             "Drop the extrapolation history — after a geometry "
             "discontinuity or a restart. History also resets on its own "
             "when the atoms or a parameter of the Hamiltonian change.")
        .def(
            "td_casida",
            [](const DFTB2& self, nb::object frame_obj, int n_states, TdDftbChannel channel, int n_occ_window,
               int n_virt_window, double coupling_scale) {
                require_no_launcher();
                auto fref = borrow_molpy_frame(std::move(frame_obj));
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, channel, n_occ_window, n_virt_window, coupling_scale);
            },
            nb::arg("frame"), nb::arg("n_states"), nb::arg("channel") = TdDftbChannel::singlet,
            nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0, nb::arg("coupling_scale") = 1.0,
            "Return the lowest closed-shell mio vertical excitations [eV] without "
            "writing to frame. Geometry uses Frame units (Å if unspecified). "
            "On insulating meshes only the Bloch arrays carry charges and response. Length-form optics are empty. "
            "Windows count frontier orbitals per k (0 means all, "
            "512 pairs maximum). Scale 0 gives bare gaps. Triplets require "
            "the constants of set_spin. A zero or negative squared excitation energy raises RuntimeError.")
        .def("last_e_band", &DFTB2::last_e_band,
             "Band-structure energy sum(w_k n_ki eps_ki). This and the other "
             "last_e_* terms use the units of last_energy().")
        .def("last_e_scc", &DFTB2::last_e_scc, "Second-order charge-fluctuation energy.")
        .def("last_e_rep", &DFTB2::last_e_rep,
             "Pair repulsive energy. Without +U, the electronic energy is "
             "d.last_internal_energy() - d.last_e_rep() - d.last_e_disp().")
        .def("last_e_u", &DFTB2::last_e_u, "FLL or equal-filling correction in the units of last_energy().")
        .def("last_e_disp", &DFTB2::last_e_disp, "D3(BJ) energy including optional ATM; 0 without a correction.")
        .def("last_stress", &DFTB2::last_stress,
             "Intensive cell stress of the last evaluation as returned by "
             "calc_stress(frame). Zero when stress was not requested.")
        .def("last_mulliken_spin", &DFTB2::last_mulliken_spin,
             "Per-atom Mulliken spin population m = N_alpha - N_beta [e].");
    bind_scc_controls(dftb2);
    bind_cell_stress(dftb2);
    bind_entries(dftb2);
    bind_last_results(dftb2);
    bind_last_scc(dftb2);
    bind_last_thermal(dftb2);

#ifdef ATV_HAS_POTENTIALS
    using cpu::QmmmOniom;
    nb::class_<QmmmOniom, cpu::Component> oniom(
        m, "QmmmOniom",
        "Mechanical ONIOM. Supply LJTypeCoeff pairs or diagonals and a common "
        "cutoff in run units, which the NeighborList of the driver "
        "must cover. The optional truncated Coulomb terms require "
        "atoms.charge. The fixed atoms.qm mask selects the vacuum model. "
        "In a fixed periodic cell keep each molecular layer compact about its "
        "first atom. Link bonds use nearest images. No cell virial or lattice sum.");
    oniom
        .def(nb::init<std::vector<LJTypeCoeff>, double, bool>(), nb::arg("coeffs"), nb::arg("cutoff"),
             nb::arg("with_coulomb") = false)
        .def_prop_ro("device", [](const QmmmOniom&) { return "cpu"; })
        .def_prop_ro("with_coulomb", &QmmmOniom::with_coulomb)
        .def_prop_ro("link_scale", &QmmmOniom::link_scale)
        .def("set_link_scale", &QmmmOniom::set_link_scale, nb::arg("g"),
             "Place each link hydrogen the fraction g (0 < g < 1) from its QM atom to its MM partner.")
        .def_prop_ro("reset_history_each_launch", &QmmmOniom::reset_history_each_launch)
        .def("set_reset_history_each_launch", &QmmmOniom::set_reset_history_each_launch, nb::arg("reset"),
             "Drop the electronic history before each normal evaluation.")
        .def("last_high_energy", &QmmmOniom::last_high_energy, "Vacuum model energy in run units.")
        .def("last_low_real_energy", &QmmmOniom::last_low_real_energy, "Full classical energy in run units.")
        .def("last_low_model_energy", &QmmmOniom::last_low_model_energy, "Classical energy subtracted in run units.")
        .def("last_middle_model_energy", &QmmmOniom::last_middle_model_energy, "M(S) before subtraction in run units.")
        .def("last_middle_intermediate_energy", &QmmmOniom::last_middle_intermediate_energy, "M(I) in run units.")
        .def("last_low_intermediate_energy", &QmmmOniom::last_low_intermediate_energy,
             "L(I) before subtraction in run units.")
        .def("last_n_intermediate_links", &QmmmOniom::last_n_intermediate_links,
             "Number of intermediate link hydrogens.")
        .def("last_n_links", &QmmmOniom::last_n_links, "Number of high-level link hydrogens.");
    auto bind_engine = [&]<typename E> {
        oniom.def(
            "set_evaluator",
            [](QmmmOniom& self, E& engine) -> QmmmOniom& {
                self.set_evaluator_ref(engine);
                return self;
            },
            nb::arg("engine"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
            "Borrow a vacuum engine for the lifetime of this evaluator.");
    };
    bind_engine.operator()<AM1>();
    bind_engine.operator()<cpu::semiempirical::RM1>();
    bind_engine.operator()<cpu::semiempirical::MNDO>();
    bind_engine.operator()<cpu::semiempirical::PM3>();
    bind_engine.operator()<cpu::semiempirical::DFTB0>();
    bind_engine.operator()<DFTB2>();
    bind_engine.operator()<cpu::semiempirical::DFTB3>();
    bind_engine.operator()<cpu::semiempirical::GFN0>();
#endif
}
