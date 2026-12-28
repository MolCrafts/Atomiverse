/// @file python/src/bindings/bind_semiempirical.cpp
/// @brief AM1 semiempirical bindings: AM1, AM1Result, the `single_point`
///        entry, `AM1.forces`, and the AM1-BCC / ABCG2 charge model
///        `AM1BCCCharges`.
///
/// AM1 — *Austin Model 1* — is a **semiempirical** electronic-structure
/// method: it solves an approximate quantum-mechanical model of the valence
/// electrons in which most of the expensive electron-electron integrals are
/// dropped (the NDDO approximation, *neglect of diatomic differential
/// overlap*) and the survivors are replaced by numbers fitted once per
/// chemical element. That buys a cost between a classical force field and a
/// Gaussian-basis Hartree-Fock solve, at the price of transferability.
///
/// `AM1` publishes energy [eV], Mulliken charges [e] and nuclear forces
/// [eV/Å], so it serves two workflows: `cpu::single_point` for a one-shot
/// solve, and the MD driver as a nested force source — semiempirical
/// Born-Oppenheimer dynamics, wired on the Python side through
/// `MD.set_evaluator` (`bind_md.cpp`, `set_evaluator_am1`).
///
/// Every result channel writes back into the borrowed molpy.Frame per the
/// pinned to_molpy round-trip contract: energy onto typed meta, charges onto
/// the atoms charge column, forces onto fx/fy/fz.

#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "nddo_bindings.h"
#include "result_array.h"

#include <string>
#include <utility>
#include <vector>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/single_point.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/multiscale/qmmm_oniom.h"
#endif
#include "atomiverse/cpu/semiempirical/am1_bcc_charges.h"
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cpu/semiempirical/mndo_solver.h"
#include "atomiverse/cpu/semiempirical/pm3_solver.h"
#include "atomiverse/cpu/semiempirical/rm1_solver.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/task/task_spec.h"

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/semiempirical/am1_bcc_charges.h"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#endif

#ifdef ATV_HAS_MPI
#include <mpi.h>

#include "atomiverse/cpu/task/task_protocol.h"
#endif

using namespace ATV;

namespace {

/// @brief Evaluate energy and charges over a borrowed molpy.Frame.
///
/// Calls the method's Frame entry and publishes through the existing molpy
/// bridge. Existing force columns are preserved by run().
///
/// @param dftb  Borrowed method; its `last_*()` accessors are populated.
/// @param frame_obj A `molpy.Frame`.
/// @throws std::runtime_error (Python `RuntimeError`) when the SCC does not
///         converge within `max_scc`, when the frame carries an element
///         outside H/C/N/O, or on any of the boundary/k-mesh conflicts the
///         method rejects.
template <class Method>
void dftb_run(Method& dftb, nb::object frame_obj) {
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("DFTB has no MPI single-point task payload; "
                                 "run without the launcher");
    auto fref = borrow_molpy_frame(frame_obj);
    cpu::Frame work = cpu::from_molpy(*fref);
    {
        nb::gil_scoped_release release;
        dftb.run(work);
    }
    cpu::to_molpy(work, *fref);
}

/// @brief Solve and also return the forces as an (n_atoms, 3) array in Frame units.
template <class Method>
ForceArray dftb_forces(Method& dftb, nb::object frame_obj) {
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("DFTB has no MPI single-point task payload; "
                                 "run without the launcher");
    auto fref = borrow_molpy_frame(frame_obj);
    cpu::Frame work = cpu::from_molpy(*fref);
    {
        nb::gil_scoped_release release;
        dftb.forces(work);
    }
    const int n = work.nlocal();
    std::vector<double> flat(static_cast<std::size_t>(3 * n));
    for (int i = 0; i < n; ++i) {
        flat[static_cast<std::size_t>(3 * i + 0)] = work.span(kAtom_fx)[i];
        flat[static_cast<std::size_t>(3 * i + 1)] = work.span(kAtom_fy)[i];
        flat[static_cast<std::size_t>(3 * i + 2)] = work.span(kAtom_fz)[i];
    }
    cpu::to_molpy(work, *fref);
    return to_force_array(flat);
}

template <class Method, class... Base>
void bind_gfn1(nb::module_& m, const char* name, const char* device) {
    nb::class_<Method, Base...>(m, name, "Molecular GFN1-xTB for H/C/N/O.")
        .def_prop_ro("device", [device](const Method&) { return device; })
        .def_rw("with_forces", &Method::with_forces,
                "Add analytic forces when mounted on a driver.")
        .def(nb::init<int, int, double>(), nb::arg("charge") = 0,
             nb::arg("multiplicity") = 1,
             nb::arg("electronic_temperature") = 0.)
        .def_ro("charge", &Method::charge)
        .def_ro("multiplicity", &Method::multiplicity,
                "One plus the unpaired electron count. CUDA requires one.")
        .def_ro("electronic_temperature", &Method::electronic_temperature,
                "Electronic temperature in kelvin.")
        .def_rw("scc_tol", &Method::scc_tol,
                "Maximum shell residual in electrons.")
        .def_rw("max_scc", &Method::max_scc, "SCC iteration limit.")
        .def_rw("mix_beta", &Method::mix_beta,
                "Charge mixing fraction in (0, 1].")
        .def("run", &dftb_run<Method>, nb::arg("frame"),
             "Write Helmholtz free energy and preserve existing forces.")
        .def("forces", &dftb_forces<Method>, nb::arg("frame"),
             "Write free energy and forces and return the (N, 3) forces.")
        .def("last_energy", &Method::last_energy, "Free energy in eV.")
        .def("last_internal_energy", &Method::last_internal_energy,
             "Internal energy in eV.")
        .def("last_entropy", &Method::last_entropy,
             "Electronic entropy in k_B.")
        .def("last_electron_count", &Method::last_electron_count,
             "Density trace.")
        .def("last_scc_iterations", &Method::last_scc_iterations)
        .def("last_scc_residual", &Method::last_scc_residual)
        .def(
            "last_occupations",
            [](const Method& method) {
                return to_vector_array(method.last_occupations());
            },
            "Orbital occupations in electrons, copied in energy order.")
        .def(
            "last_charges",
            [](const Method& method) {
                return to_vector_array(method.last_charges());
            },
            "Mulliken charges in e, copied in Frame order.");
}

template <class AM1BCCCharges>
void bind_bcc(nb::module_& m, const char* name) {
    using cpu::semiempirical::AM1;
    // Molecular charge models accept the chemical graph, not a compute Frame.
    nb::class_<AM1BCCCharges>(
        m, name,
        "AM1-BCC or ABCG2 charges at the molecule's current geometry. "
        "assign(molecule) returns an owned float64 array in graph atom order "
        "without modifying the input molpy.Atomistic. Geometry optimization "
        "is a separate operation; correction is independent of GAFF "
        "generation.")
        .def(nb::init<AM1, std::string_view>(), nb::arg("method") = AM1{},
             nb::arg("correction") = "bcc")
        .def(
            "assign",
            [](AM1BCCCharges& self, nb::object molecule,
               const std::string& source_units, nb::object reference) {
                auto atomistic =
                    nb::module_::import_("molpy").attr("Atomistic");
                if (!nb::isinstance(molecule, atomistic))
                    throw nb::type_error("AM1BCCCharges.assign expects a "
                                         "molpy.Atomistic molecular graph");
                // Atomistic.to_frame fills a coordinate one atom lacks with
                // 0.0, which would put that atom at the origin silently.
                // Refuse on the graph, before the frame exists.
                std::size_t index = 0;
                for (nb::handle atom : molecule.attr("atoms")) {
                    nb::object keys = atom.attr("keys")();
                    for (const char* axis : {"x", "y", "z"})
                        if (!nb::cast<bool>(keys.attr("__contains__")(axis)))
                            throw nb::value_error(
                                ("AM1BCCCharges: atom " + std::to_string(index)
                                 + " has no '" + axis
                                 + "' coordinate [A]; every atom needs x, y "
                                   "and z")
                                    .c_str());
                    ++index;
                }
                auto frame = molecule.attr("to_frame")();
                // A coordinate an atom lacks is a null cell of its column;
                // the native frame would read it as 0, so refuse it here.
                nb::object atoms = frame.attr("__getitem__")("atoms");
                for (const char* axis : {"x", "y", "z"}) {
                    // An absent column is refused natively, by name.
                    if (PyObject_IsTrue(atoms.attr("keys")()
                                            .attr("__contains__")(axis)
                                            .ptr())
                        != 1)
                        continue;
                    nb::object mask = atoms.attr("validity")(axis);
                    if (mask.is_none())
                        continue;
                    for (nb::handle held : mask)
                        if (PyObject_IsTrue(held.ptr()) != 1)
                            throw nb::value_error(
                                (std::string("AM1BCCCharges: coordinate atoms.")
                                 + axis + " is missing on some atoms")
                                    .c_str());
                }
                nb::module_::import_("atomiverse.units")
                    .attr("annotate")(frame, source_units,
                                      nb::arg("reference") = reference);
                auto transport = borrow_molpy_frame(frame);
                std::vector<double> charges;
                {
                    nb::gil_scoped_release release;
                    charges = self.assign(*transport);
                }
                return to_vector_array(charges);
            },
            nb::arg("molecule"), nb::arg("units") = "electronic",
            nb::arg("reference") = nb::none(),
            "Return partial charges [source charge units] in molecule atom "
            "order without "
            "mutation. "
            "Requires a complete molpy.Atomistic with x/y/z coordinates [A].")
        .def("last_am1_result", &AM1BCCCharges::last_am1_result,
             nb::rv_policy::reference_internal,
             "AM1 result before equivalencing and correction; borrowed.")
        .def_prop_ro("correction", &AM1BCCCharges::correction)
        .def("needs_equivalencing", &AM1BCCCharges::needs_equivalencing);
}

} // namespace

void bind_semiempirical(nb::module_& m) {
    using cpu::semiempirical::AM1;
    using cpu::semiempirical::AM1BCCCharges;
    using cpu::semiempirical::AM1Result;
    using cpu::semiempirical::DFTB0;
    using cpu::semiempirical::DFTB2;
    using cpu::semiempirical::DftbBoundary;
    using cpu::semiempirical::DftbSkSet;
    using cpu::semiempirical::GFN0;
    using cpu::semiempirical::TdDftbChannel;
    using cpu::semiempirical::TdDftbResult;
    using cpu::semiempirical::basis_data::DftbSpinConstant;

    bind_gfn1<cpu::semiempirical::GFN1, cpu::Component>(m, "GFN1", "cpu");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_gfn1<cuda::semiempirical::GFN1>(m, "_CudaGFN1", "cuda");
#endif
    bind_nddo_method<AM1>(m, "AM1", "cpu", true);
    bind_nddo_method<cpu::semiempirical::RM1>(m, "RM1", "cpu", true);
    bind_nddo_method<cpu::semiempirical::MNDO>(m, "MNDO", "cpu");
    bind_nddo_method<cpu::semiempirical::PM3>(m, "PM3", "cpu");

    // ── AM1Result (= NDDOResult) ──
    nb::class_<AM1Result>(m, "AM1Result",
                          "Converged AM1 solve results (read-only).")
        .def_ro("converged", &AM1Result::converged,
                "True only when both density_tol and energy_tol are met. "
                "Failed calculations clear convergence and do not publish "
                "Frame results.")
        .def_ro("iterations", &AM1Result::iterations,
                "SCF iterations performed.")
        .def_ro("electronic_energy_hartree",
                &AM1Result::electronic_energy_hartree,
                "Total energy [Hartree] — electrons plus core-core "
                "repulsion, i.e. the SAME quantity as total_energy_ev in the "
                "atomic unit of energy (1 Hartree = 27.211386 eV). The field "
                "name says 'electronic' for historical reasons; it is not an "
                "electrons-only energy.")
        .def_ro("heat_of_formation_kcal_mol",
                &AM1Result::heat_of_formation_kcal_mol,
                "Heat of formation [kcal/mol]: the energy released or "
                "consumed in forming this molecule from its elements in "
                "their standard states — the quantity AM1 was parameterized "
                "against, built here from the total energy by the MOPAC "
                "recipe (subtract the tabulated isolated-atom energies, add "
                "the experimental atomic heats of formation).")
        .def_ro("total_energy_ev", &AM1Result::total_energy_ev,
                "Total energy [eV] — the number AM1 writes to "
                "frame.meta['energy'].")
        .def_ro("mulliken_charges", &AM1Result::mulliken_charges,
                "Per-atom partial charges [e] by Mulliken population "
                "analysis — each electron's population is split among the "
                "atomic orbitals it occupies and summed per atom, then "
                "subtracted from the atom's valence-electron count. Always "
                "double precision, unlike the frame's charge column.")
        .def_ro("forces_ev_a", &AM1Result::forces_ev_a,
                "Nuclear forces [eV/A], flat (fx0, fy0, fz0, fx1, ...) over "
                "3 * n_atoms. Empty until a force evaluation ran on THIS "
                "object: AM1.forces(frame), or single_point(frame, method) — "
                "the Evaluate pass requests gradients, so it fills this too. "
                "Energy-only run() clears this channel. Native borrowed "
                "driver mounts retain results on the original method object.")
        .def_ro("reference", &AM1Result::reference,
                "Literature reference for the parameterization.");

    // Both method aliases refer to the one canonical NDDOResult C++ type.
    m.attr("RM1Result") = m.attr("AM1Result");
    m.attr("MNDOResult") = m.attr("AM1Result");
    m.attr("PM3Result") = m.attr("AM1Result");

    bind_bcc<AM1BCCCharges>(m, "AM1BCCCharges");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_bcc<cuda::semiempirical::AM1BCCCharges>(m, "_CudaAM1BCCCharges");
#endif

    // ── single_point: one Evaluate pass over a borrowed molpy.Frame ──
    m.def(
        "single_point",
        [](nb::object frame_obj, AM1& method) {
            const cpu::task::LauncherGate gate;
            auto fref = borrow_molpy_frame(frame_obj);
            cpu::Frame work = cpu::from_molpy(*fref);
            if (!gate.active()) {
                {
                    nb::gil_scoped_release release;
                    cpu::single_point(work, method);
                }
                // Unlike the PW path, AM1 writes a per-atom output (the
                // Mulliken charge column, plus fx/fy/fz), so the work frame
                // must return to the SAME molpy.Frame via the pinned
                // to_molpy round-trip contract.
                cpu::to_molpy(work, *fref);
                return;
            }
#ifdef ATV_HAS_MPI
            // Launcher-hosted rank 0: dispatch a SinglePoint task. Results
            // (energy [eV] + charges [e]) come back through the Frame;
            // NOTE the borrowed method's last_result() is NOT populated on
            // this path — the solve ran inside the per-rank materializers.
            if (method.sqm)
                throw std::runtime_error("AM1 SQM requires a local run");
            cpu::task::AM1Params p{};
            p.charge = method.charge;
            p.multiplicity = method.multiplicity;
            p.max_iter = method.max_iter;
            p.density_tol = method.density_tol;
            p.energy_tol = method.energy_tol;
            const auto task_style = units::frame_profile(work) == "electronic"
                                        ? units::Style::metal
                                        : units::frame_style(work);
            if (units::frame_profile(work) != units::style_name(task_style))
                work = units::convert(std::move(work),
                                      units::style_name(task_style));
            cpu::task::TaskSpec spec{cpu::task::SinglePointTask{p, task_style}};
            cpu::Frame result(0);
            {
                nb::gil_scoped_release release;
                cpu::task::TaskDispatcher dispatcher(MPI_COMM_WORLD);
                result = dispatcher.dispatch(spec, std::move(work)).frame;
            }
            cpu::to_molpy(result, *fref);
#endif
        },
        nb::arg("frame"), nb::arg("method"),
        "Run one AM1 single-point — one SCF solve at the geometry the frame "
        "already holds, with nothing moved afterwards. Results land back on "
        "the same molpy.Frame: total energy [eV] on frame.meta['energy'], "
        "Mulliken charges [e] on the atoms charge column, and nuclear forces "
        "[eV/A] on fx/fy/fz (the Evaluate pass requests gradients, so this "
        "entry computes them too — AM1.forces(frame) is the one that also "
        "RETURNS them as an array). The global interpreter lock is released "
        "during compute; read method.last_result() for the "
        "Hartree / kcal-mol detail (serial path only — under the MPI "
        "launcher the solve runs on the worker ranks and only the Frame "
        "comes back).");

    nb::class_<GFN0, cpu::Component>(
        m, "GFN0",
        "Non-SCC GFN0-xTB for isolated closed-shell H/C/N/O molecules with "
        "integer occupations. Pass the net charge in e. Evaluate in metal "
        "units writes energy (eV) and replaces atom charges with Hamiltonian "
        "EEQ charges (e) on every call.")
        .def(nb::init<int>(), nb::arg("charge") = 0)
        .def_ro("charge", &GFN0::charge, "Net molecular charge (e).")
        .def_rw("with_forces", &GFN0::with_forces,
                "Include analytic forces (eV/Å). Default is False.")
        .def("last_energy", &GFN0::last_energy, "Last total energy (eV).");

    using cpu::semiempirical::IPEA;
    nb::class_<IPEA, cpu::Component>(
        m, "IPEA",
        "Closed-shell H/C/N/O IPEA-xTB. Use single_point(frame, method). "
        "For isolated NVE dynamics, set with_forces=True before "
        "MD.set_evaluator "
        "and use metal units (ps, angstrom, eV). SCC failure raises "
        "RuntimeError. "
        "Set with_forces for analytic forces, compute_vip or compute_vea "
        "for vertical ionization energy or electron affinity (eV). "
        "Hessian.set_evaluator(method) enables forces on a private copy "
        "of the ground-state settings.")
        .def(nb::init<int, int>(), nb::arg("charge") = 0,
             nb::arg("multiplicity") = 1)
        .def_ro("charge", &IPEA::charge)
        .def_ro("multiplicity", &IPEA::multiplicity)
        .def_rw("with_forces", &IPEA::with_forces)
        .def_rw("compute_vip", &IPEA::compute_vip)
        .def_rw("compute_vea", &IPEA::compute_vea)
        .def_rw("scc_tol", &IPEA::scc_tol)
        .def_rw("max_scc", &IPEA::max_scc)
        .def_rw("mix_beta", &IPEA::mix_beta)
        .def("last_energy", &IPEA::last_energy)
        .def("last_vip", &IPEA::last_vip)
        .def("last_vea", &IPEA::last_vea)
        .def("last_scc_residual", &IPEA::last_scc_residual)
        .def("last_scc_iterations", &IPEA::last_scc_iterations);

    nb::class_<DFTB0, cpu::Component>(m, "DFTB0",
                                      "Non-SCC mio-1-1 tight binding for "
                                      "neutral closed-shell CHNO molecules.")
        .def(nb::init<>())
        .def("run", &dftb_run<DFTB0>, nb::arg("frame"),
             "Overwrite energy [eV] and charges [e]; preserve existing forces.")
        .def("forces", &dftb_forces<DFTB0>, nb::arg("frame"),
             "Overwrite energy, charges and forces; return forces [eV/A].")
        .def("last_energy", &DFTB0::last_energy)
        .def("last_charges", [](const DFTB0& self) {
            const auto q = self.last_charges();
            return std::vector<double>(q.begin(), q.end());
        });

    using cpu::semiempirical::GFN2;
    nb::class_<GFN2, cpu::Component>(m, "GFN2",
                                     "Closed-shell molecular GFN2-xTB for "
                                     "H/C/N/O/F. Use single_point(frame, "
                                     "method).")
        .def(nb::init<int>(), nb::arg("charge") = 0)
        .def_ro("charge", &GFN2::charge, "Net molecular charge [e].")
        .def_rw("scc_tol", &GFN2::scc_tol,
                "Maximum population and multipole change in atomic units.")
        .def_rw("max_scc", &GFN2::max_scc,
                "SCC iteration limit. Exhaustion raises RuntimeError.")
        .def_rw("mix_beta", &GFN2::mix_beta,
                "Anderson mixing factor in (0, 1].")
        .def_rw("with_forces", &GFN2::with_forces,
                "Request analytic forces in Frame units (default False).")
        .def_prop_ro("last_energy", &GFN2::last_energy, "Total energy [eV].")
        .def_prop_ro("last_scc_residual", &GFN2::last_scc_residual,
                     "Final maximum SCC change in atomic units.")
        .def_prop_ro("last_scc_iterations", &GFN2::last_scc_iterations,
                     "SCC iterations in the last solve.")
        .def_prop_ro("last_mulliken_dq", &GFN2::last_mulliken_dq,
                     "Mulliken charges [e] in Frame order.");

    // ── SCC-DFTB2 ─────────────────────────────────────────────────────
    nb::enum_<DftbBoundary>(
        m, "DftbBoundary",
        "Cluster or lattice Hamiltonian — the same fork DFTB+ makes through "
        "its geometry block (a `C` geometry is an isolated molecule, an `S` "
        "geometry is a supercell). These are DIFFERENT Hamiltonians, not an "
        "approximation of one another: under `lattice` the second-order term "
        "carries the Ewald-summed 1/R interaction of every periodic image, "
        "which does not vanish for a neutral cell because the charge "
        "distribution still has a dipole. A large empty box is therefore NOT "
        "a way to get an isolated molecule.")
        .value("cluster", DftbBoundary::cluster,
               "Isolated molecule: no lattice images anywhere.")
        .value("lattice", DftbBoundary::lattice,
               "3-D lattice: image-summed H0/S/repulsive and an Ewald-summed "
               "charge kernel.");

    nb::enum_<DftbSkSet>(m, "DftbSkSet",
                         "Which static Slater-Koster parameter set DFTB2 / "
                         "DFTB3 uses. Both mio and 3ob are transcribed into "
                         "the library; there is no runtime .skf reader. "
                         "Hubbard U^d and collinear W are NOT part of the "
                         "SK set — they are explicit members "
                         "(DFTB2.spin_w_ha, DFTB3.hubbard_du_ha).")
        .value("unset", DftbSkSet::Unset,
               "Sentinel: no SK set chosen. A DFTB2 constructed with it "
               "throws from launch.")
        .value("mio", DftbSkSet::MioSketch,
               "DFTB.org mio-1-1 H/C/N/O — onsite energies, Hubbard U, the "
               "two-centre grids and the spline repulsive.")
        .value("threeob", DftbSkSet::ThreeOb,
               "DFTB.org 3ob-3-1 organic CHNO. Molecular clusters only: it "
               "has no lattice sum, so it rejects boundary=lattice and any "
               "k-mesh beyond Gamma.");

    nb::class_<DftbSpinConstant>(
        m, "DftbSpinConstant",
        "One element's shell-resolved collinear spin constants W^A_ll' "
        "[Hartree], matching DFTB+ SpinConstants input order "
        "(w_ss, w_sp, w_ps, w_pp). Assign a table of these onto "
        "DFTB2.spin_w_ha; the published PBE set is "
        "kDftbSpinConstantsPbeHa.")
        .def(nb::init<>())
        .def_rw("z", &DftbSpinConstant::z, "Atomic number Z (dimensionless).")
        .def_rw("n_shell", &DftbSpinConstant::n_shell,
                "Valence shells: 1 (s only) or 2 (s+p).")
        .def_prop_rw(
            "w_ha",
            [](const DftbSpinConstant& s) {
                return std::array<std::array<double, 2>, 2>{
                    {std::array<double, 2>{s.w_ha[0][0], s.w_ha[0][1]},
                     std::array<double, 2>{s.w_ha[1][0], s.w_ha[1][1]}}};
            },
            [](DftbSpinConstant& s,
               const std::array<std::array<double, 2>, 2>& w) {
                s.w_ha[0][0] = w[0][0];
                s.w_ha[0][1] = w[0][1];
                s.w_ha[1][0] = w[1][0];
                s.w_ha[1][1] = w[1][1];
            },
            "Shell-resolved W_ll' [Ha]; row-major [[ss, sp], [ps, pp]].");

    m.attr("kDftbSpinConstantsPbeHa") =
        nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);
    m.attr("kDftbSpinConstantsLdaHa") =
        nb::cast(cpu::semiempirical::basis_data::kDftbSpinConstantsLdaHa);

    nb::enum_<TdDftbChannel>(m, "TdDftbChannel",
                             "Closed-shell TD-DFTB spin symmetry.")
        .value("singlet", TdDftbChannel::singlet)
        .value("triplet", TdDftbChannel::triplet);
    nb::class_<TdDftbResult>(
        m, "TdDftbResult",
        "Vertical excitations in eV. Matrices are flat row-major lists.")
        .def_ro("energy_ev", &TdDftbResult::energy_ev)
        .def_ro("oscillator_strength", &TdDftbResult::oscillator_strength)
        .def_ro("transition_dipole", &TdDftbResult::transition_dipole)
        .def_ro("ks_gap_ev", &TdDftbResult::ks_gap_ev)
        .def_ro("pair_occ", &TdDftbResult::pair_occ)
        .def_ro("pair_virt", &TdDftbResult::pair_virt)
        .def_ro("transition_charge", &TdDftbResult::transition_charge)
        .def_ro("casida_ev2", &TdDftbResult::casida_ev2)
        .def_ro("n_pair", &TdDftbResult::n_pair)
        .def_ro("n_atoms", &TdDftbResult::n_atoms)
        .def_ro("channel", &TdDftbResult::channel)
        .def_ro("coupling_scale", &TdDftbResult::coupling_scale);

    using cpu::semiempirical::DFTB3;
    m.attr("k3obHubbardDerivsHa") =
        nb::cast(cpu::semiempirical::basis_data::k3obHubbardDerivsHa);
    nb::class_<DFTB3>(m, "DFTB3",
                      "Neutral closed-shell CHNO. Choose threeob for cluster "
                      "(default) or lattice Γ Ewald "
                      "DampXH and assign hubbard_du_ha explicitly. Pass the "
                      "method to Evaluate.set_evaluator for a driver run.")
        .def(nb::init<DftbSkSet>(), nb::arg("sk_set"))
        .def(nb::init<DftbSkSet, DftbBoundary>(), nb::arg("sk_set"),
             nb::arg("boundary"))
        .def_ro("boundary", &DFTB3::boundary,
                "ThreeOb cluster or periodic Γ lattice. MioSketch retains its "
                "legacy lattice sum.")
        .def_rw("hubbard_du_ha", &DFTB3::hubbard_du_ha,
                "Hubbard derivatives by atomic number [Ha].")
        .def_rw("scc_tol", &DFTB3::scc_tol, "Maximum charge residual [e].")
        .def_rw("max_scc", &DFTB3::max_scc, "Iteration budget.")
        .def_rw("mix_beta", &DFTB3::mix_beta, "Anderson relaxation in (0,1].")
        .def("run", &dftb_run<DFTB3>, nb::arg("frame"),
             "Replace energy and gross charges, preserving forces.")
        .def("forces", &dftb_forces<DFTB3>, nb::arg("frame"),
             "Replace energy, charges and forces. Return (N,3) forces in Frame "
             "units.")
        .def("last_scc_iterations", &DFTB3::last_scc_iterations,
             "Last SCC iteration count.")
        .def("last_scc_residual", &DFTB3::last_scc_residual,
             "Last maximum charge residual [e].")
        .def("last_energy", &DFTB3::last_energy, "Total energy [eV].")
        .def("last_e2", &DFTB3::last_e2, "Quadratic SCC energy [eV].")
        .def("last_e3", &DFTB3::last_e3, "Cubic SCC energy [eV].");

    // No Python base: DFTB2's cpu::Component base is not its first base
    // (Driver<scc::Phase> is), and nanobind's base cast applies no pointer
    // offset. Drivers take it through concrete DFTB2& setters instead.
    nb::class_<DFTB2>(
        m, "DFTB2",
        "SCC-DFTB2 (self-consistent-charge density-functional tight binding) "
        "for H/C/N/O — Elstner et al., Phys. Rev. B 58, 7260 (1998). A "
        "tight-binding valence Hamiltonian built from tabulated two-centre "
        "integrals, with the atomic charges relaxed self-consistently. Costs "
        "roughly a thousandth of a Gaussian-basis DFT solve and reproduces "
        "DFTB+ on the same parameter set.\n\n"
        "SK set, charge, multiplicity and temperature are fixed. The "
        "other settings are plain writable members, not a config object. "
        "Drives single_point(frame, method) for one solve and forces(frame) "
        "for the gradient; the same object is a force source for MD and "
        "geometry optimisation.")
        .def(
            nb::init<DftbSkSet, int, int, double, bool>(), nb::arg("sk_set"),
            nb::arg("charge") = 0, nb::arg("multiplicity") = 1,
            nb::arg("electronic_temperature") = 0., nb::arg("d3_atm") = false,
            "Construct with the Slater-Koster parameter set (DftbSkSet.mio "
            "or DftbSkSet.threeob), net molecular charge [e] and spin "
            "multiplicity 2S+1 and electronic_temperature [K]. "
            "Positive temperatures require restricted cluster Gamma SCC. Other "
            "settings are writable members defaulting to boundary=lattice, "
            "Gamma point, forces on, stress off, scc_tol 1e-8.")
        .def_ro("electronic_temperature", &DFTB2::electronic_temperature,
                "Electronic temperature [K].")
        .def_prop_ro("occupations", &DFTB2::occupations,
                     "Restricted Gamma occupations [e].")
        .def_prop_ro("electron_count", &DFTB2::electron_count,
                     "Sum of restricted occupations [e].")
        .def_prop_ro("entropy", &DFTB2::entropy, "Electronic entropy in kB.")
        .def_prop_ro("internal_energy", &DFTB2::internal_energy,
                     "Internal energy [eV].")
        .def_rw("boundary", &DFTB2::boundary,
                "Cluster or lattice Hamiltonian (see DftbBoundary). Default "
                "lattice — a declared cell is a declared lattice, so an "
                "isolated molecule must say so.")
        .def_ro("sk_set", &DFTB2::sk_set,
                "Slater-Koster parameter set fixed at construction "
                "(read-only).")
        .def_ro("charge", &DFTB2::charge,
                "Net molecular charge [e], subtracted from the valence "
                "electron count; fixed at construction (read-only).")
        .def_ro("multiplicity", &DFTB2::multiplicity,
                "Spin multiplicity 2S+1, fixed at construction (read-only). "
                "1 = closed shell (the default); anything else runs the "
                "collinear spin-polarized path and requires spin_w_ha "
                "(typically kDftbSpinConstantsPbeHa).")
        .def_rw(
            "spin_w_ha", &DFTB2::spin_w_ha,
            "Per-element collinear spin constants W^A_ll' [Hartree], as "
            "in DFTB+ SpinConstants — NOT eV. Empty = unset. Required "
            "for multiplicity != 1 or triplet td_casida. Assign "
            "kDftbSpinConstantsPbeHa (mio / 3ob are PBE-parameterized). "
            "By default launch() collapses each element's matrix to the HOAO "
            "diagonal (H W_ss, C/N/O W_pp) and converts Ha→eV, which is "
            "DFTB+ ShellResolvedSpin = No.")
        .def_rw(
            "shell_resolved_spin", &DFTB2::shell_resolved_spin,
            "Use full symmetric spin_w_ha matrices for open-shell mio "
            "clusters. False uses the HOAO diagonal. Closed shells ignore "
            "this flag at 0 K. Positive electronic temperatures, triplet TD "
            "and periodic spin require False.")
        .def_rw("scc_tol", &DFTB2::scc_tol,
                "Tolerance on the largest absolute SCC input-output change [e] "
                "in atomic charge or active spin (atomic for HOAO, per shell "
                "for resolved spin). DFTB+'s "
                "default SCCTolerance is 1e-5; this defaults tighter, at "
                "1e-8. Exhausting max_scc raises RuntimeError rather than "
                "returning an unconverged result.")
        .def_rw("max_scc", &DFTB2::max_scc, "Cap on SCC iterations.")
        .def_rw("mix_beta", &DFTB2::mix_beta,
                "Anderson/Pulay charge-mixing relaxation in (0, 1]. The 0.3 "
                "default converges every in-tree case; larger is faster but "
                "stops converging for hydrogen-bonded systems around 0.7.")
        .def_rw("k_mesh", &DFTB2::k_mesh,
                "Monkhorst-Pack mesh subdivisions per reciprocal axis, "
                "(1, 1, 1) = Gamma only. Requires boundary=lattice.")
        .def_rw("k_time_reversal", &DFTB2::k_time_reversal,
                "Fold +/-k pairs (double weight). Exact for a "
                "real-Hamiltonian closed-shell density; energy and forces do "
                "not depend on it.")
        .def_rw("d3", &DFTB2::d3,
                "Add Grimme DFT-D3(BJ) dispersion with the DFTB3-D3(BJ) "
                "damping set.")
        .def_rw("d3_periodic", &DFTB2::d3_periodic,
                "Lattice-sum the D3 correction over an orthorhombic box.")
        .def_rw("d3_atm", &DFTB2::d3_atm,
                "Include Axilrod-Teller-Muto triples (s9=1) when d3 is on.")
        .def_rw("d3_cutoff", &DFTB2::d3_cutoff,
                "D3 pair cutoff [Å]. CN and ATM edges are capped at 40 Bohr.")
        .def_rw("d3_s6", &DFTB2::d3_s6, "D3 C6 scale (dimensionless).")
        .def_rw("d3_s8", &DFTB2::d3_s8, "D3 C8 scale (dimensionless).")
        .def_rw("d3_a1", &DFTB2::d3_a1, "BJ radius scale (dimensionless).")
        .def_rw("d3_a2", &DFTB2::d3_a2, "BJ radius offset [Bohr].")
        .def_rw("ewald_cutoff", &DFTB2::ewald_cutoff,
                "Real-space cutoff for the periodic charge kernel [A]; also "
                "fixes the Ewald splitting parameter. The energy does not "
                "depend on it, only the real/reciprocal work split.")
        .def_rw("ewald_accuracy", &DFTB2::ewald_accuracy,
                "Ewald relative accuracy in (0, 1); sets the |k| cutoff.")
        // Ref-qualified overloads (lvalue / rvalue): nb::overload_cast
        // cannot pick between them, so name the lvalue one directly.
        .def(
            "predictor",
            [](DFTB2& self, int order) -> DFTB2& {
                return self.predictor(order);
            },
            nb::arg("order") = 3, nb::rv_policy::reference_internal,
            "Extrapolate the starting charges from previous solves (Kolafa "
            "ASPC). Along a trajectory the converged Mulliken charges are a "
            "smooth function of time, so earlier steps predict the next "
            "one. This changes WHERE THE SCC STARTS, never where it "
            "converges: the residual gate is untouched, so the energy is "
            "the same and only the iteration count moves — about 1.5x fewer "
            "under thermal MD. Off by default; a single point has no "
            "history to extrapolate from. Returns self, so it chains.")
        .def("reset_predictor", &DFTB2::reset_predictor,
             "Drop the extrapolation history — after a geometry "
             "discontinuity or a restart. History also resets on its own "
             "when the atom count changes.")
        .def("run", &dftb_run<DFTB2>, nb::arg("frame"),
             "Overwrite energy [eV] and charges [e]; preserve existing forces.")
        .def("forces", &dftb_forces<DFTB2>, nb::arg("frame"),
             "Overwrite energy, charges and forces; return an (n_atoms, 3) "
             "force array [eV/A].")
        .def(
            "stress",
            [](DFTB2& self, nb::object frame_obj) {
                if (cpu::task::LauncherGate{}.active())
                    throw std::runtime_error(
                        "DFTB has no MPI single-point task payload; "
                        "run without the launcher");
                auto fref = borrow_molpy_frame(frame_obj);
                auto work = cpu::from_molpy(*fref);
                std::array<double, 6> stress;
                {
                    nb::gil_scoped_release release;
                    stress = self.stress(work);
                }
                cpu::to_molpy(work, *fref);
                return stress;
            },
            nb::arg("frame"),
            "Write energy, charges and extensive virial in Frame units. "
            "Return intensive stress (xx, yy, zz, xy, xz, yz) in the "
            "Frame pressure unit (eV/A^3 for electronic units). "
            "Shear components are tensor entries at Gamma and on k meshes.")
        .def(
            "td_casida",
            [](const DFTB2& self, nb::object frame_obj, int n_states,
               TdDftbChannel channel, int n_occ_window, int n_virt_window,
               double coupling_scale) {
                if (cpu::task::LauncherGate{}.active())
                    throw std::runtime_error(
                        "DFTB has no MPI single-point task payload; "
                        "run without the launcher");
                auto fref = borrow_molpy_frame(frame_obj);
                auto work = cpu::from_molpy(*fref);
                nb::gil_scoped_release release;
                return self.td_casida(work, n_states, channel, n_occ_window,
                                      n_virt_window, coupling_scale);
            },
            nb::arg("frame"), nb::arg("n_states"),
            nb::arg("channel") = TdDftbChannel::singlet,
            nb::arg("n_occ_window") = 0, nb::arg("n_virt_window") = 0,
            nb::arg("coupling_scale") = 1.0,
            "Return the lowest closed-shell mio Gamma excitations [eV] without "
            "writing to frame. Geometry uses Frame units (Å if unspecified). "
            "Windows count frontier orbitals (0 means all, "
            "512 pairs maximum). Scale 0 gives bare gaps. Triplets require "
            "spin_w_ha.")
        .def("last_energy", &DFTB2::last_energy,
             "Mermin free energy of the most recent solve [eV].")
        .def("last_e_band", &DFTB2::last_e_band,
             "Band-structure energy sum(n_i eps_i) [eV] — the DFTB+ "
             "'Band energy' line.")
        .def("last_e_scc", &DFTB2::last_e_scc,
             "Second-order charge-fluctuation energy [eV] — the DFTB+ "
             "'Energy SCC' line.")
        .def(
            "last_e_rep", &DFTB2::last_e_rep,
            "Pair repulsive energy [eV]. Without +U, DFTB+'s 'Total Electronic "
            "energy' is d.internal_energy - d.last_e_rep() - d.last_e_disp().")
        .def("last_e_disp", &DFTB2::last_e_disp,
             "D3(BJ) energy including optional ATM [eV]; 0 when d3 is off.")
        .def("last_scc_iterations", &DFTB2::last_scc_iterations,
             "SCC iterations the last solve took.")
        .def("last_scc_residual", &DFTB2::last_scc_residual,
             "Largest absolute SCC input-output change at exit [e] over atomic "
             "charges and active spins (atomic for HOAO, per shell for "
             "resolved spin).")
        .def("last_stress", &DFTB2::last_stress,
             "Intensive cell stress of the last solve, Voigt "
             "(xx, yy, zz, xy, xz, yz) [eV/A^3]. Zero when stress was not "
             "requested.")
        .def("last_mulliken_dq", &DFTB2::last_mulliken_dq,
             "Per-atom Mulliken charge fluctuation dq [e] after the last "
             "solve. NOTE the sign convention: this is population minus "
             "reference, so it is the NEGATIVE of the 'atomic gross charge' "
             "DFTB+ prints.")
        .def("last_mulliken_spin", &DFTB2::last_mulliken_spin,
             "Per-atom Mulliken spin population m = N_alpha - N_beta [e].");

#ifdef ATV_HAS_POTENTIALS
    using cpu::QmmmOniom;
    nb::class_<QmmmOniom, cpu::Component> oniom(
        m, "QmmmOniom",
        "Mechanical ONIOM. Supply LJTypeCoeff pairs or diagonals and a common "
        "cutoff in run units. The optional truncated Coulomb terms require "
        "atoms.charge. The fixed atoms.qm mask selects the vacuum model.");
    oniom
        .def(nb::init<std::vector<LJTypeCoeff>, double, bool>(),
             nb::arg("coeffs"), nb::arg("cutoff"),
             nb::arg("with_coulomb") = false)
        .def_prop_ro("device", [](const QmmmOniom&) { return "cpu"; })
        .def_prop_ro("with_coulomb", &QmmmOniom::with_coulomb)
        .def_prop_rw(
            "link_scale", [](QmmmOniom& self) { return self.link_scale(); },
            [](QmmmOniom& self, double g) { self.link_scale() = g; },
            "Fraction along each cut from QM to MM (0 < g < 1).")
        .def_prop_rw(
            "reset_history_each_launch",
            [](QmmmOniom& self) { return self.reset_history_each_launch(); },
            [](QmmmOniom& self, bool reset) {
                self.reset_history_each_launch() = reset;
            },
            "Reset electronic history before each normal evaluation.")
        .def("last_high_energy", &QmmmOniom::last_high_energy,
             "Vacuum model energy in run units.")
        .def("last_low_real_energy", &QmmmOniom::last_low_real_energy,
             "Full classical energy in run units.")
        .def("last_low_model_energy", &QmmmOniom::last_low_model_energy,
             "Classical energy subtracted in run units.")
        .def("last_middle_model_energy", &QmmmOniom::last_middle_model_energy,
             "M(S) before subtraction in run units.")
        .def("last_middle_intermediate_energy",
             &QmmmOniom::last_middle_intermediate_energy, "M(I) in run units.")
        .def("last_low_intermediate_energy",
             &QmmmOniom::last_low_intermediate_energy,
             "L(I) before subtraction in run units.")
        .def("last_n_intermediate_links", &QmmmOniom::last_n_intermediate_links,
             "Number of intermediate link hydrogens.")
        .def("last_n_links", &QmmmOniom::last_n_links,
             "Number of high-level link hydrogens.");
    auto bind_engine = [&]<typename E>() {
        oniom.def("set_engine", &QmmmOniom::set_engine_ref<E>,
                  nb::arg("engine"), nb::rv_policy::reference_internal,
                  nb::keep_alive<1, 2>(),
                  "Borrow a vacuum engine for the lifetime of this evaluator.");
    };
    bind_engine.operator()<AM1>();
    bind_engine.operator()<cpu::semiempirical::RM1>();
    bind_engine.operator()<cpu::semiempirical::MNDO>();
    bind_engine.operator()<cpu::semiempirical::PM3>();
    bind_engine.operator()<DFTB2>();
#endif
}
