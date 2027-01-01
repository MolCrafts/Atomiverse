/// @file python/src/bindings/bind_pw.cpp
/// @brief Plane-wave DFT bindings for the native PW methods.
///
/// The basis is defined by the cell, so every entry point refuses a frame with no box.
///
/// The surface is that of C++: construct `PW` from its identity (pseudopotentials, `ecut_ry`, `xc`,
/// `dispersion`), tune it
/// with the `set_*` methods, `build(frame)` once,
/// then ask for what you need at a geometry —
///
/// | Call | Returns | Writes back to the frame |
/// | ---- | ------- | ------------------------ |
/// | `calc_energy(frame)` | `PWResult` (energies [Ry]/[Ha], smearing channels) | energy [eV] |
/// | `calc_forces(frame)` | `(n_atoms, 3)` [eV/Å] | fx/fy/fz [eV/Å] + energy [eV] |
/// | `calc_stress(frame)` | Voigt 6-vector [eV/Å³] | stress [eV], energy [eV] |
///
/// Units are the solver's on `PWResult` (Rydberg, the plane-wave convention:
/// 1 Ry = ½ Hartree, and 1 Ry = 13.605693 eV exactly as this engine spells it
/// — `cpu::pw::rounded_units::rydberg_to_ev`, a rounded value)
/// and the engine's everywhere else (eV, Å) — forces in eV/Å, stress in
/// eV/Å³, `frame.meta['energy']` in eV.
///
/// Every entry point reads the frame's per-atom `atomic_number` column [Z]
/// (that is what selects the pseudopotential and the valence-electron count)
/// plus positions [Å] and the box; a frame missing that column is refused by
/// the molpy → Frame conversion before any solve starts.
///
/// Hand a norm-conserving `PW` to `MD.set_evaluator` and the run becomes plane-wave
/// Born-Oppenheimer dynamics: the driver borrows the same method as a
/// nested node, which re-converges the electrons at every geometry and
/// accumulates energy and analytic forces from that one SCF.

#include "bind_modules.h"
#include "energy_result.h"
#include "force_array.h"
#include "k_points.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#ifdef ATV_HAS_PW
// The functional-name table is shared with the Gaussian SCF binding.
#include "xc_names.h"

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/planewave/bands_dos.h"
#include "atomiverse/cpu/planewave/berry_polarization.h"
#include "atomiverse/cpu/planewave/dfpt_phonon.h"
#include "atomiverse/cpu/planewave/periodic_wannier.h"
#include "atomiverse/cpu/planewave/projected_bands.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#ifdef ATV_HAS_CUDA
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/planewave/pw.cuh"
#endif

namespace
{

using ATV::cpu::pw::PW;
using ATV::cpu::pw::PWResult;
using ATV::electronic::Smearing;

/// @brief Metallic-smearing kinds and the names Python spells them with.
///
/// *Smearing* replaces the sharp occupied/empty step at the Fermi level by a
/// smooth occupation function of a chosen width, which is what makes a metal
/// converge at a finite k-mesh. Names are the enumerators of
/// `ATV::electronic::Smearing`, `none` being fixed (insulating) occupations.
constexpr std::pair<const char*, ATV::electronic::Smearing> kSmearingNames[] = {
    {"none", ATV::electronic::Smearing::none},
    {"fermi_dirac", ATV::electronic::Smearing::fermi_dirac},
    {"methfessel_paxton", ATV::electronic::Smearing::methfessel_paxton},
    {"gaussian", ATV::electronic::Smearing::gaussian},
};

/// @brief Smearing name → `Smearing`.
/// @param name One of the names in `kSmearingNames`.
/// @return The matching enumerator.
/// @throws std::invalid_argument (Python `ValueError`) on any other name,
///         listing the supported ones — no fallback occupation scheme.
ATV::electronic::Smearing smearing_from_name(const std::string& name)
{
    std::string supported;
    for (const auto& [key, value] : kSmearingNames)
    {
        if (name == key)
            return value;
        if (!supported.empty())
            supported += ", ";
        supported += key;
    }
    throw std::invalid_argument("unknown smearing '" + name + "'; supported: " + supported);
}

/// @brief `Smearing` → the name `smearing_from_name` accepts for it.
/// @param smearing A smearing enumerator.
/// @return Its published name.
/// @throws std::invalid_argument when the enumerator is missing from the
///         table — a binding left behind by a new smearing kind, which would
///         otherwise make the property round-trip lie.
std::string smearing_name(ATV::electronic::Smearing smearing)
{
    for (const auto& [key, value] : kSmearingNames)
    {
        if (smearing == value)
            return key;
    }
    throw std::invalid_argument("smearing enumerator " + std::to_string(static_cast<int>(smearing)) +
                                " has no name in the Python binding table (bind_pw.cpp)");
}

/// @brief Materialize a borrowed molpy.Frame and refuse a non-periodic one.
///
/// The plane waves are those commensurate with the cell, so without one there is no basis. The
/// check is on the materialized Frame, where "no box" and "a box with zero volume" are the same.
///
/// @param src Borrowed molpy.Frame.
/// @return The materialized execution Frame (positions [Å], Z, cell).
/// @throws std::runtime_error (Python `RuntimeError`) when the frame carries
///         no cell, naming the attribute to set.
ATV::cpu::Frame periodic_frame(const molrs::FrameRef& src)
{
    ATV::cpu::Frame work = ATV::cpu::from_molpy(src);
    if (!(work.box.volume() > 0.0))
    {
        throw std::runtime_error("plane-wave DFT requires a periodic cell, but this molpy.Frame "
                                 "has no box (or one of zero volume). Set frame.box before "
                                 "build()/run()/forces()/stress(), e.g. "
                                 "frame.box = molpy.Box.cube(10.0).");
    }
    return work;
}

// Python always uses the built-in plan. Check the filling at each solve so
// that no later `set_smearing` can select the host-stepped SCF.
template <class Method>
void validate_execution([[maybe_unused]] const Method& solver)
{
#ifdef ATV_HAS_CUDA
    if constexpr (std::is_same_v<Method, ATV::cuda::pw::PW>)
    {
#if CUDART_VERSION < 12040
        throw std::invalid_argument("CudaPW requires CUDA 12.4 or later");
#else
        if (solver.smearing() != Smearing::fermi_dirac && solver.smearing() != Smearing::none)
            throw std::invalid_argument("CudaPW requires resident SCF: use set_smearing with "
                                        "'none' or 'fermi_dirac'.");
#endif
    }
#endif
}

/// @brief Reuse or run the plane-wave SCF, take the analytic ionic forces, and write
///        both back to the borrowed molpy.Frame.
///
/// `PW::calc_forces` writes both the forces and the energy of
/// that same SCF onto the frame, so the number and the forces describe the
/// same converged density; `PW::last_result()` holds that SCF afterwards.
///
/// @param solver    Configured plane-wave method (already built, or built
///                  lazily inside the force path).
/// @param frame_obj A `molpy.Frame`; fx/fy/fz [eV/Å] and energy [eV] land on
///                  it.
/// @return Forces [eV/Å], shape (n_atoms, 3).
/// @throws std::runtime_error (Python `RuntimeError`) on a frame with no
///         cell, on an unconverged CPU SCF, and if the solver returns a force
///         count that disagrees with the atom count.
/// @throws std::invalid_argument (Python `ValueError`) from
///         `PW::calc_forces`: odd valence-electron count on the
///         restricted fixed-occupation path, incompatible multiplicity
///         parity, empty frame.
template <class Method>
ForceArray pw_forces(Method& solver, const nb::object& frame_obj)
{
    validate_execution(solver);
    auto fref = borrow_molpy_frame(frame_obj);
    ATV::cpu::Frame work = periodic_frame(*fref);
    std::vector<double> flat;
    {
        nb::gil_scoped_release release;
        solver.calc_forces(work);
        const auto fx = work.span(ATV::kAtom_fx);
        const auto fy = work.span(ATV::kAtom_fy);
        const auto fz = work.span(ATV::kAtom_fz);
        flat.reserve(3 * static_cast<std::size_t>(work.nlocal()));
        for (int i = 0; i < work.nlocal(); ++i)
        {
            flat.push_back(static_cast<double>(fx[i]));
            flat.push_back(static_cast<double>(fy[i]));
            flat.push_back(static_cast<double>(fz[i]));
        }
    }
    ATV::cpu::to_molpy(work, *fref);
    return to_force_array(std::span<const double>(flat.data(), flat.size()));
}

/// @brief Return cell stress, reusing the final state at unchanged inputs.
///
/// Stress is the derivative of the energy with respect to a *strain* of the
/// cell. Writes extensive virial and energy back while preserving geometry.
/// Mechanical sign convention,
/// \(\sigma = -(1/\Omega)\,\partial E/\partial\varepsilon\) — positive under
/// compression.
///
/// @param solver    Configured plane-wave method.
/// @param frame_obj A `molpy.Frame`; energy and extensive virial are overwritten.
/// @return Voigt stress (xx, yy, zz, xy, xz, yz) [eV/Å³].
/// @throws std::runtime_error (Python `RuntimeError`) on a frame with no
///         cell or an unconverged reference SCF.
/// @throws std::invalid_argument (Python `ValueError`) from `PW::calc_stress`:
///         odd valence-electron count on the restricted fixed-occupation
///         path, incompatible multiplicity parity, empty frame.
template <class Method>
VectorArray pw_cell_stress(Method& solver, const nb::object& frame_obj)
{
    validate_execution(solver);
    auto fref = borrow_molpy_frame(frame_obj);
    ATV::cpu::Frame work = periodic_frame(*fref);
    std::array<double, 6> stress{};
    {
        nb::gil_scoped_release release;
        stress = solver.calc_stress(work);
    }
    ATV::cpu::to_molpy(work, *fref);
    return to_vector_array(std::span<const double>(stress.data(), stress.size()));
}

template <class Spectrum>
auto compute_spectrum(const Spectrum& self, const ATV::cpu::pw::PW& method, const nb::object& frame)
{
    auto ref = borrow_molpy_frame(frame);
    auto work = periodic_frame(*ref);
    nb::gil_scoped_release release;
    return self.compute(method, work);
}

template <class PW>
void bind_method(nb::module_& m, const char* name)
{
    using ATV::electronic::NormConservingPotential;
    using ATV::pw::D2;
    using Potentials = std::vector<std::shared_ptr<const NormConservingPotential>>;
    constexpr bool cpu = std::is_same_v<PW, ATV::cpu::pw::PW>;
    constexpr auto scope = cpu ? XCScope::CpuPw : XCScope::Shared;
    nb::class_<PW> method(m, name,
                          "Plane-wave density-functional theory (DFT) for a periodic cell: the "
                          "Kohn-Sham orbitals are expanded in plane waves e^{i(k+G)r}, the "
                          "basis a periodic system asks for. The pseudopotentials, cutoff "
                          "and functional are constructor arguments, fixed afterwards; "
                          "the set_* methods tune the SCF and the read-only properties report "
                          "the values in use. Construct, then build(frame) / calc_energy(frame) / "
                          "calc_forces(frame) / calc_stress(frame).\n\n"
                          "CudaPW requires CUDA 12.4+ and smearing 'none' or "
                          "'fermi_dirac'. On CUDA, PZ81 and TS need Gamma alone. TS also needs "
                          "restricted 'fermi_dirac' occupations. PZ81 needs smearing or set_spin(True). "
                          "calc_forces and calc_stress raise RuntimeError for an unconverged SCF.\n\n"
                          "Every entry point reads the frame's per-atom 'atomic_number' column "
                          "[Z], the positions [A] and the box, and refuses a frame with no box.");
    const auto dispersion_model = [](const nb::object& dispersion) {
        ATV::pw::Dispersion model;
        if (nb::isinstance<ATV::pw::TS>(dispersion))
        {
            model = nb::cast<ATV::pw::TS>(dispersion);
        }
        else if (!dispersion.is_none())
        {
            if (!nb::isinstance<D2>(dispersion))
                throw nb::type_error("dispersion must be D2, TS or None");
            model = nb::cast<D2>(dispersion);
        }
        return model;
    };
    constexpr const char* init_doc = "Construct with ordered immutable NC potentials. Optional "
                                     "atoms.pw_species (uint64) indexes potentials from zero and must match "
                                     "atomic_number. Otherwise supply one per element. Pass cutoff "
                                     "[Ry]. Pass dispersion=D2(...) for periodic Grimme D2, "
                                     "TS() for self-consistent PBE dispersion, "
                                     "or leave it None to omit dispersion. For Slater exchange, select "
                                     "xc='PZ81' "
                                     "for Perdew-Zunger correlation or xc='LSDA' for VWN5.";
    if constexpr (cpu)
    {
        const std::string cpu_init_doc =
            std::string(init_doc) + " xc='PW92' adds the original Perdew-Wang correlation to Slater exchange.";
        method
            .def(
                "__init__",
                [dispersion_model](PW* self, Potentials potentials, double ecut_ry, const std::string& xc,
                                   const nb::object& dispersion, bool rounded_pw92, std::optional<double> ecutrho_ry) {
                    new (self) PW(std::move(potentials), ecut_ry, xc_from_name(xc, scope), dispersion_model(dispersion),
                                  rounded_pw92, ecutrho_ry);
                },
                nb::kw_only(), nb::arg("potentials"), nb::arg("ecut_ry"), nb::arg("xc") = "PBE",
                nb::arg("dispersion") = nb::none(), nb::arg("rounded_pw92") = false, nb::arg("ecutrho_ry") = nb::none(),
                cpu_init_doc.c_str())
            .def(
                "__init__",
                [](PW* self, std::vector<std::shared_ptr<const ATV::cpu::pw::PawPseudopotential>> potentials,
                   double ecut_ry, const std::string& xc, const nb::object& dispersion, bool rounded_pw92,
                   std::optional<double> ecutrho_ry) {
                    if (!dispersion.is_none() || xc_from_name(xc, scope) != ATV::cpu::xc::XCType::PBE)
                        throw nb::value_error("PAW requires PBE without dispersion");
                    new (self) PW(std::move(potentials), ecut_ry, rounded_pw92, ecutrho_ry);
                },
                nb::kw_only(), nb::arg("potentials"), nb::arg("ecut_ry"), nb::arg("xc") = "PBE",
                nb::arg("dispersion") = nb::none(), nb::arg("rounded_pw92") = false, nb::arg("ecutrho_ry") = nb::none(),
                "Restricted scalar PAW energies with PBE and fixed or Fermi-Dirac occupations. "
                "PAW cannot supply forces to MD.")
            .def_prop_ro("ecutrho_ry", &PW::ecutrho_ry, "Density cutoff in Ry (default and minimum 4 * ecut_ry).")
            .def_prop_ro("rounded_pw92", &PW::rounded_pw92,
                         "Use the published PW92 rounding in PBE-family correlation "
                         "(default False). Restricted PBE also takes the local limit at squared "
                         "total density gradients up to 1e-10 Bohr^-8 on the FFT grid. "
                         "Spin-polarized MP1 with PBE, PBEsol, "
                         "RevPBE or RPBE always uses it. For these four functionals, True also "
                         "retains signed spin densities with fixed or Gaussian occupations. "
                         "PW86PBE accepts rounding but still projects negative spin densities to zero.");
    }
    else
    {
        method.def(
            "__init__",
            [dispersion_model](PW* self, Potentials potentials, double ecut_ry, const std::string& xc,
                               const nb::object& dispersion) {
                new (self) PW(std::move(potentials), ecut_ry, xc_from_name(xc, scope), dispersion_model(dispersion));
            },
            nb::kw_only(), nb::arg("potentials"), nb::arg("ecut_ry"), nb::arg("xc") = "PBE",
            nb::arg("dispersion") = nb::none(), init_doc);
    }
    std::string stress_doc = "Reuse a matching SCF or solve again. Return the compression-positive "
                             "cell stress as a Voigt 6-vector (xx, yy, zz, xy, xz, yz) [eV/A^3]. "
                             "Mechanical sign, sigma = -(1/V) dE/d(strain), so a compressed cell "
                             "gives a positive diagonal. Reports on the cell without moving atoms: "
                             "energy [eV] and the extensive virial [eV] overwrite frame metadata; "
                             "last_result holds that SCF.\n\n"
                             "Consecutive forces and stress calls with unchanged inputs share one "
                             "SCF. PBE-family Fermi-Dirac stress supports both restricted and "
                             "spin-polarized calculations.\n\n";
    if constexpr (cpu)
    {
        stress_doc += "Restricted and collinear BLYP use analytic stress with fixed, "
                      "Fermi-Dirac, Gaussian or first-order Methfessel-Paxton occupations. "
                      "Multiplicity fixes the spin imbalance for fixed occupations and "
                      "seeds it for smearing, which uses one chemical potential.\n\n";
    }
    stress_doc += "Collinear LSDA with first-order Methfessel-Paxton smearing "
                  "uses the analytic tensor with signed occupations. Other "
                  "settings may require strained diagonalizations.\n\n"
                  "Raises RuntimeError on a frame with no box (or one of zero "
                  "volume), and ValueError on an odd valence-electron count "
                  "without set_spin(True) or smearing, on incompatible spin "
                  "multiplicity or on a frame with no atoms.";
    method
        .def_prop_ro(
            "dispersion",
            [](const PW& pw) -> nb::object {
                if (const auto* ts = std::get_if<ATV::pw::TS>(&pw.dispersion()))
                    return nb::cast(*ts, nb::rv_policy::copy);
                return nb::cast(std::get_if<D2>(&pw.dispersion()), nb::rv_policy::copy);
            },
            "Periodic D2 or TS model or None.")
        .def_prop_ro(
            "potentials",
            [](const PW& pw) {
                if constexpr (cpu)
                {
                    if (!pw.paw_potentials().empty())
                        return nb::cast(pw.paw_potentials());
                }
                return nb::cast(pw.potentials());
            },
            "The immutable potentials shared by this method.")
        .def_prop_ro("ecut_ry", &PW::ecut_ry, "Wavefunction cutoff [Ry] fixed at construction (read-only).")
        .def("set_k_points", &PW::set_k_points, nb::arg("mesh"),
             "Sample a MonkhorstPack mesh (default Gamma alone). Use offsets=(1, 0, 1) for half steps on "
             "axes one and three. Folding by time reversal leaves the energy, "
             "forces and stress as they are and saves up to half the work.")
        .def_prop_ro("k_points", &PW::k_points, "The sampled mesh.")
        .def_prop_ro(
            "xc", [](const PW& solver) { return xc_name(solver.xc(), scope); },
            "Exchange-correlation functional name fixed at construction "
            "(read-only).")
        .def("set_convergence", &PW::set_convergence, nb::arg("tol"),
             "Stop the SCF when the L2 norm of the density change between two "
             "iterations (dimensionless) is below tol > 0 (default 1e-6). "
             "For PAW both the Fourier and on-site density residuals must pass. "
             "Self-consistent field (SCF) means the potential is rebuilt from "
             "the density it produced until the two agree.")
        .def_prop_ro("tol", &PW::tol, "SCF convergence threshold on the density change.")
        .def("set_max_iter", &PW::set_max_iter, nb::arg("max_iter"),
             "Cap on SCF iterations, at least 1 (default 50). Check "
             "result.converged after calc_energy. Forces, stress and a nested "
             "evaluation raise RuntimeError for an unconverged SCF.")
        .def_prop_ro("max_iter", &PW::max_iter, "Cap on SCF iterations.")
        .def("set_mixing", &PW::set_mixing, nb::arg("fraction"), nb::arg("history") = 5,
             "Pulay/DIIS density mixing. fraction > 0 (default 0.7) of the "
             "output density is blended in: feeding it back whole would "
             "oscillate, and a smaller part is slower but steadier. history "
             ">= 1 (default 5) previous densities extrapolate the next input.")
        .def_prop_ro("mix_beta", &PW::mix_beta, "Density-mixing fraction.")
        .def_prop_ro("pulay_depth", &PW::pulay_depth, "Number of previous densities the mixer keeps.")
        .def("set_spin", &PW::set_spin, nb::arg("polarized"), nb::arg("multiplicity") = nb::none(),
             "Restricted (False, the default: every band doubly occupied, an "
             "even valence-electron count without smearing) or collinear "
             "spin-polarized (True) Kohn-Sham, which solves for the spin-up "
             "and spin-down densities separately. PAW requires polarized=False.\n\n"
             "multiplicity M = 2S + 1 needs polarized=True. With fixed "
             "occupations it sets the magnetization exactly: N_up - N_down = "
             "M - 1. With smearing it only seeds the initial spin split. "
             "Omitted, it is the lowest one the electron count allows: 1 for "
             "an even count, 2 for an odd one.")
        .def_prop_ro("spin_polarized", &PW::spin_polarized, "Whether both spin densities are solved for.")
        .def_prop_ro("multiplicity", &PW::multiplicity,
                     "Requested spin multiplicity, None when the electron count decides.")
        .def(
            "set_smearing",
            [](PW& solver, const std::string& kind, double width_ry, int order) {
                solver.set_smearing(smearing_from_name(kind), width_ry, order);
            },
            nb::arg("kind"), nb::arg("width_ry") = 0.02, nb::arg("order") = 1,
            "Occupations by NAME: 'none' (default) keeps fixed insulating "
            "occupations; 'fermi_dirac', 'methfessel_paxton' and 'gaussian' "
            "spread them over a window of width_ry > 0 [Ry] around the Fermi "
            "level, which is what lets a metal converge on a finite k-mesh. "
            "PAW and TS accept only 'none' and 'fermi_dirac'. An unknown name raises ValueError listing the four.\n\n"
            "order is the Methfessel-Paxton expansion order, read only by "
            "that kind. At order 1, collinear LSDA, PBE, PBEsol, RevPBE and "
            "RPBE retain signed densities. Local polarization is clipped. "
            "Gradient correlation vanishes outside the physical polarization "
            "interval.")
        .def_prop_ro(
            "smearing", [](const PW& solver) { return smearing_name(solver.smearing()); }, "Name of the smearing kind.")
        .def_prop_ro("degauss", &PW::degauss, "Smearing width [Ry].")
        .def_prop_ro("mp_order", &PW::mp_order, "Methfessel-Paxton expansion order.")
        .def("set_extra_bands", &PW::set_extra_bands, nb::arg("count"),
             "Empty bands beyond ceil(N_e/2) to solve for when smearing is on, "
             "at least 0 (default 4, per spin channel when collinear). "
             "Fractional occupations need states above the Fermi level to put "
             "electrons in.")
        .def_prop_ro("extra_bands", &PW::extra_bands, "Empty bands solved for when smearing is on.")
        .def("set_grid", &PW::set_grid, nb::arg("fft_grid"),
             "Explicit density/XC FFT grid (nx, ny, nz) in points; each even "
             "and at least the automatic grid for norm-conserving potentials. "
             "For PAW the minimum per axis is 2(1 + max |h|) over retained "
             "density indices h along that axis. XC is then integrated on this "
             "grid. Without this call the size is automatic, with padded XC "
             "quadrature.")
        .def_prop_ro("fft_grid", &PW::fft_grid, "Explicit density/XC FFT grid, None when automatic.")
        .def(
            "build",
            [](PW& solver, const nb::object& frame_obj) {
                auto fref = borrow_molpy_frame(frame_obj);
                ATV::cpu::Frame work = periodic_frame(*fref);
                nb::gil_scoped_release release;
                solver.build(work);
            },
            nb::arg("frame"),
            "Validate the reference frame and perform one-time setup: it "
            "checks that the pseudopotential source resolves (the UPF file "
            "parses, or the GTH name exists for "
            "this frame's element). calc_energy()/calc_forces()/calc_stress() call it lazily, "
            "so build() is only about failing early.\n\n"
            "Raises RuntimeError when the frame carries no box — a "
            "plane-wave basis is defined by the cell — and ValueError when "
            "the named potential is unknown or unreadable.")
        .def(
            "calc_energy",
            [](PW& solver, const nb::object& frame_obj) {
                validate_execution(solver);
                auto fref = borrow_molpy_frame(frame_obj);
                ATV::cpu::Frame work = periodic_frame(*fref);
                PWResult result;
                {
                    nb::gil_scoped_release release;
                    result = solver.calc_energy(work);
                }
                ATV::cpu::to_molpy(work, *fref);
                return result;
            },
            nb::arg("frame"),
            "Run SCF at the frame's current geometry and return the "
            "PWResult (Ry / Hartree), and overwrite frame.meta['energy'] "
            "in eV. The GIL is released during the solve, "
            "so other Python threads keep running.\n\n"
            "Failing to converge within max_iter is NOT an error: the result "
            "comes back with converged = False and the last density's "
            "energy, so check the flag.\n\n"
            "Raises RuntimeError on a frame with no box, and ValueError when "
            "a restricted run is asked for an odd valence-electron count "
            "(use set_spin(True) or a smearing), when multiplicity and the "
            "electron count have incompatible parity, or Frame species differ "
            "from the provider atomic number.")
        .def("calc_forces", &pw_forces<PW>, nb::arg("frame"),
             "Reuse a matching SCF or solve again. Return the analytic ionic "
             "forces F = -dE/dR as "
             "an (n_atoms, 3) array [eV/A] — local Hellmann-Feynman + Ewald "
             "ion-ion + Kleinman-Bylander nonlocal, computed from the "
             "converged density rather than by differencing energies. The "
             "same values are written to the frame's fx/fy/fz columns and "
             "that SCF's total energy [eV] to frame.meta['energy'] "
             "(replacing any previous value); last_result holds that SCF.\n\n"
             "Raises RuntimeError on a frame with no box or, on PW, when the "
             "SCF does not converge within max_iter, and ValueError "
             "when the restricted fixed-occupation path is asked for an odd "
             "valence-electron count (use set_spin(True) or a smearing), "
             "or when the frame has no atoms.")
        .def("calc_stress", &pw_cell_stress<PW>, nb::arg("frame"), stress_doc.c_str())
        .def_prop_ro(
            "last_result", [](const PW& solver) { return solver.last_result(); },
            "Copy of the most recent calc_energy(), calc_forces() or calc_stress() SCF result. "
            "Before the first solve this is a default PWResult (energy 0, "
            "converged "
            "False, iterations 0).");
}

} // namespace
#endif // ATV_HAS_PW

/// @brief Register the plane-wave classes on the `_atomiverse` module.
///        Everything below is compiled only with `ATV_BUILD_PW=ON`, so on any
///        other build the module carries no `PW` attribute — which is what
///        `atomiverse.pw` probes for before populating its `__all__`.
/// @param m The extension module under construction.
void bind_pw(nb::module_& m)
{
#ifdef ATV_HAS_PW
    bind_monkhorst_pack(m);
    using ATV::cpu::pw::PeriodicWannier;
    using ATV::cpu::pw::PeriodicWannierResult;
    nb::class_<PeriodicWannierResult>(m, "PeriodicWannierResult",
                                      "Owned localization results for the occupied manifold.")
        .def_ro("centers", &PeriodicWannierResult::centers, "Cartesian centers [Å].")
        .def_ro("spreads", &PeriodicWannierResult::spreads, "Orbital spreads [Å²].")
        .def_ro("invariant_spread", &PeriodicWannierResult::invariant_spread, "Gauge-invariant spread in Å².")
        .def_ro("spin", &PeriodicWannierResult::spin, "Spin labels, empty for restricted calculations.")
        .def_ro("n_wann_up", &PeriodicWannierResult::n_wann_up, "Alpha count, zero for restricted calculations.")
        .def_ro("n_wann_dn", &PeriodicWannierResult::n_wann_dn, "Beta count, zero for restricted calculations.")
        .def_ro("total_spread", &PeriodicWannierResult::total_spread, "Best total spread [Å²].")
        .def_ro("total_spread_initial", &PeriodicWannierResult::total_spread_initial,
                "Identity-gauge spread before projection [Å²].")
        .def_ro("scf_iterations", &PeriodicWannierResult::scf_iterations, "Number of density SCF iterations.")
        .def_ro("iterations", &PeriodicWannierResult::iterations, "Localization iterations.")
        .def_ro("converged", &PeriodicWannierResult::converged, "Localization stopping flag.")
        .def_ro("scf_converged", &PeriodicWannierResult::scf_converged, "Density SCF convergence.")
        .def_ro("energy_ry", &PeriodicWannierResult::energy_ry,
                "SCF total energy [Ry], including D2 or D3 when configured.")
        .def_ro("n_wann", &PeriodicWannierResult::n_wann, "Occupied band count.");
    nb::class_<PeriodicWannier>(m, "PeriodicWannier", "Localize the occupied bands of a restricted insulator.")
        .def(nb::init<>())
        .def("set_k_points", &PeriodicWannier::set_k_points, nb::arg("mesh"),
             "MonkhorstPack mesh of the localization with time_reversal=False (default 2x2x2 with Gamma), "
             "independent of the SCF mesh.")
        .def_prop_ro("k_points", &PeriodicWannier::k_points, "MonkhorstPack mesh of the localization.")
        .def("set_convergence", &PeriodicWannier::set_convergence, nb::arg("tol"),
             "Stop when the largest gradient element [Å²] is below tol > 0 (default 1e-8).")
        .def_prop_ro("tol", &PeriodicWannier::tol, "Limit of the largest gradient element [Å²].")
        .def("set_max_iter", &PeriodicWannier::set_max_iter, nb::arg("max_iter"),
             "Maximum line searches (default 200). 0 evaluates the first gauge.")
        .def_prop_ro("max_iter", &PeriodicWannier::max_iter, "Maximum line searches.")
        .def("set_step", &PeriodicWannier::set_step, nb::arg("step"),
             "First trial step > 0 in units of 1/(4 Σ w_b) (default 0.5).")
        .def_prop_ro("step", &PeriodicWannier::step, "First trial step in units of 1/(4 Σ w_b).")
        .def(
            "set_projection",
            [](PeriodicWannier& self, std::optional<double> alpha_ang, std::vector<std::array<double, 3>> centers) {
                if (alpha_ang)
                {
                    self.set_projection(ATV::cpu::electronic::GaussianProjection{*alpha_ang, std::move(centers)});
                }
                else if (centers.empty())
                {
                    self.set_projection(std::nullopt);
                }
                else
                {
                    throw std::invalid_argument("PeriodicWannier: projection centers need an alpha_ang");
                }
            },
            nb::arg("alpha_ang") = 1.0, nb::arg("centers") = std::vector<std::array<double, 3>>{},
            "Start from projections onto Gaussians exp(−α|r−τ|²) with α = "
            "alpha_ang [Å⁻²]. centers holds one Cartesian triple [Å] per "
            "occupied band; empty selects the bond midpoints of a two-atom "
            "diamond cell. alpha_ang=None starts from the bands themselves.")
        .def_prop_ro(
            "projection",
            [](const PeriodicWannier& self) {
                using Centers = std::vector<std::array<double, 3>>;
                std::optional<std::pair<double, Centers>> out;
                if (const auto& projection = self.projection())
                    out.emplace(projection->alpha_ang, projection->centers);
                return out;
            },
            "Pair (alpha_ang, centers) of the projection, None when the bands start.")
        .def(
            "compute",
            [](const PeriodicWannier& self, const PW& method, const nb::object& frame) {
                if (method.spin_polarized())
                    throw std::invalid_argument("PeriodicWannier requires a restricted PW");
                return compute_spectrum(self, method, frame);
            },
            nb::arg("method"), nb::arg("frame"),
            "Run SCF once and localize fixed occupations without changing "
            "frame. Self-consistent TS dispersion is unsupported.");

    using ATV::cpu::pw::BerryPolarization;
    using ATV::cpu::pw::BerryPolarizationResult;
    nb::class_<BerryPolarizationResult>(m, "BerryPolarizationResult",
                                        "Owned Berry phases and polarization in the direct lattice basis.")
        .def_ro("phase_el", &BerryPolarizationResult::phase_el, "Electronic phase [rad], averaged over spins.")
        .def_ro("p_el_frac", &BerryPolarizationResult::p_el_frac, "Spin-summed electronic contribution [e].")
        .def_ro("p_ion_frac", &BerryPolarizationResult::p_ion_frac, "Unreduced ionic sum in all directions [e].")
        .def_ro("p_frac", &BerryPolarizationResult::p_frac,
                "Centered total [e], period 2 for restricted even valences, 1 "
                "otherwise.")
        .def_ro("dipole_e_ang", &BerryPolarizationResult::dipole_e_ang,
                "Cartesian dipole from selected directions [e Angstrom].")
        .def_ro("computed", &BerryPolarizationResult::computed, "Directions included in the total.")
        .def_ro("scf_converged", &BerryPolarizationResult::scf_converged, "Whether the density converged.")
        .def_ro("energy_ry", &BerryPolarizationResult::energy_ry,
                "SCF energy [Ry], including D2 or D3 when configured.");
    nb::class_<BerryPolarization>(m, "BerryPolarization",
                                  "Formal polarization for fixed-occupation "
                                  "insulators. Requires a resolved gap across "
                                  "the sampled strings and spins.")
        .def(nb::init<>())
        .def("set_strings", &BerryPolarization::set_strings, nb::arg("k_perp"), nb::arg("k_string"),
             "Transverse mesh size per axis (>= 1, default 2) and points per "
             "string excluding the repeated endpoint (>= 2, default 4).")
        .def_prop_ro("k_perp", &BerryPolarization::k_perp, "Transverse mesh size per axis.")
        .def_prop_ro("k_string", &BerryPolarization::k_string, "Points per string.")
        .def("set_directions", &BerryPolarization::set_directions, nb::arg("directions"),
             "Three lattice-axis flags (default all). Omitted phases and totals are zero.")
        .def_prop_ro("directions", &BerryPolarization::directions, "Three lattice-axis flags.")
        .def(
            "compute",
            [](const BerryPolarization& berry, const PW& method, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                const auto work = periodic_frame(*ref);
                nb::gil_scoped_release release;
                return berry.compute(method, work);
            },
            nb::arg("method"), nb::arg("frame"),
            "Run SCF and frozen-potential strings without writing to the "
            "periodic Frame. Restricted calculations require an even number "
            "of valence electrons. Increase ecut_ry if the basis cannot fit "
            "the SCF bands or an extra empty band on the strings.");

    bind_energy_result(m);
    nb::class_<PWResult, ATV::electronic::EnergyResult>(m, "PWResult", "Result of a plane-wave DFT calculation.")
        .def_ro("paw_terms_ha", &PWResult::paw_terms_ha, "Signed AE and PS Hartree, then AE and PS XC [Ha].")
        .def_ro("paw_energy_ha", &PWResult::paw_energy_ha, "Sum of one-centre terms [Ha].")
        .def_ro("paw_density", &PWResult::paw_density,
                "Packed on-site matrices, upper row order with doubled off-diagonals.")
        .def_ro("paw_residual", &PWResult::paw_residual, "Unmixed on-site residual norm.")
        .def_ro("ts_energy_ha", &PWResult::ts_energy_ha,
                "Explicit TS correction included in the total [Ha], zero "
                "without TS.")
        .def_ro("ts_volumes", &PWResult::ts_volumes, "Effective volumes [Bohr³] in atom order, empty without TS.")
        .def_ro("ts_ratios", &PWResult::ts_ratios, "Effective/free volume ratios in atom order, empty without TS.")
        .def_prop_ro(
            "energy", [](const PWResult& r) { return r.energy; },
            "Total energy [Ry]. With metallic smearing this is the Mermin "
            "free energy E - TS, the quantity the forces and stress are the "
            "derivatives of.")
        .def_prop_ro(
            "magnetization", [](const PWResult& r) { return r.magnetization; },
            "Collinear magnetization N_up - N_down [electrons]. Exactly 0 on "
            "a restricted (not spin-polarized) run. With fixed "
            "occupations it is exactly multiplicity - 1; with metallic "
            "smearing it is self-consistent and need not be an integer.")
        .def_prop_ro(
            "e_fermi", [](const PWResult& r) { return r.e_fermi; },
            "Fermi level [Ry] — the chemical potential the smearing search "
            "converged to. 0 with fixed occupations, which have no such "
            "search.")
        .def_prop_ro(
            "n_elec_occ", [](const PWResult& r) { return r.n_elec_occ; },
            "Electron count sum(w f) recovered from the occupations of the "
            "last iteration, including fixed occupations.")
        .def_ro("n_dn", &PWResult::n_dn,
                "Spin-down electrons, fixed beta count for fixed spin, half "
                "the total if restricted.")
        .def_ro("final_eigenvalues_ha", &PWResult::final_eigenvalues_ha,
                "Certified smeared collinear levels [Ha] in spin/k/band order. "
                "Empty until derivative band extraction or for other fillings.")
        .def_ro("final_occupations", &PWResult::final_occupations,
                "Signed unweighted occupations aligned with final_eigenvalues_ha.")
        .def_ro("scf_occupations", &PWResult::scf_occupations,
                "Unweighted last SCF occupations in spin, k, band order for "
                "smeared collinear runs. Empty otherwise.")
        .def_prop_ro(
            "e_entropy", [](const PWResult& r) { return r.e_entropy; },
            "The -TS term [Ry] already included in `energy`. Nonzero only "
            "with metallic smearing: fractional occupations carry an "
            "electronic entropy, fixed ones do not.")
        .def_prop_ro(
            "n_kpts", [](const PWResult& r) { return r.n_kpts; },
            "Solved k points of this run. A mesh with time reversal counts one point of each pair k, -k.")
        .def("__repr__", [](const PWResult& r) {
            std::string conv = r.converged ? "converged" : "NOT converged";
            return "PWResult(" + conv + ", E=" + std::to_string(r.energy) +
                   " Ry, iters=" + std::to_string(r.iterations) + ")";
        });

    using ATV::cpu::pw::CoulombIon;
    using ATV::cpu::pw::GthPseudopotential;
    using ATV::cpu::pw::UpfPseudopotential;
    using ATV::electronic::NormConservingPotential;
    nb::class_<NormConservingPotential>(m, "NormConservingPotential")
        .def_prop_ro("atomic_number", &NormConservingPotential::atomic_number)
        .def_prop_ro("valence", &NormConservingPotential::valence);
    nb::class_<CoulombIon, NormConservingPotential>(
        m, "CoulombIon", "Bare point nucleus with potential -Z/r in atomic units. All Z electrons are explicit.")
        .def(nb::init<int>(), nb::arg("atomic_number"));
    nb::class_<GthPseudopotential, NormConservingPotential>(m, "GthPseudopotential")
        .def(
            "__init__",
            [](GthPseudopotential* self, int z, const std::string& name) {
                new (self) GthPseudopotential(static_cast<molrs::Element>(z), name);
            },
            nb::arg("atomic_number"), nb::arg("name"));
    using ATV::cpu::pw::PawPseudopotential;
    nb::class_<PawPseudopotential>(m, "PawPseudopotential", "Immutable scalar PBE PAW dataset from UPF v2.")
        .def(nb::init<const std::string&>(), nb::arg("path"))
        .def_prop_ro("atomic_number", &PawPseudopotential::atomic_number)
        .def_prop_ro("valence", &PawPseudopotential::valence);
    nb::class_<UpfPseudopotential, NormConservingPotential>(m, "UpfPseudopotential")
        .def(nb::init<const std::string&>(), nb::arg("path"));

    using ATV::pw::D2;
    using Elements = std::map<int, std::pair<double, double>>;
    nb::class_<D2>(m, "D2",
                   "Periodic Grimme D2. Pass as PW(dispersion=...). PW validates the "
                   "scale, cutoff and overrides at construction.")
        .def(
            "__init__",
            [](D2* self, double scale, double cutoff_bohr, const Elements& elements) {
                D2 model{scale, cutoff_bohr, {}};
                for (const auto& [z, pair] : elements)
                    model.elements.try_emplace(z, pair.first, pair.second);
                new (self) D2(std::move(model));
            },
            nb::kw_only(), nb::arg("scale") = ATV::pw::kD2PbeScale,
            nb::arg("cutoff_bohr") = ATV::pw::kD2DefaultCutoffBohr, nb::arg("elements") = Elements{})
        .def_ro("scale", &D2::scale, "Dimensionless s6 (default for PBE).")
        .def_ro("cutoff_bohr", &D2::cutoff_bohr, "Inclusive image cutoff [Bohr].")
        .def_prop_ro(
            "elements",
            [](const D2& model) {
                Elements pairs;
                for (const auto& [z, element] : model.elements)
                    pairs.emplace(z, std::pair{element.c6_ry_bohr6, element.radius_bohr});
                return pairs;
            },
            "Copy of overrides keyed by atomic number (1..86), each a pair "
            "(C6 [Ry Bohr^6], radius [Bohr]). Zero C6 disables that element.");

    using ATV::pw::TS;
    nb::class_<TS>(m, "TS",
                   "Self-consistent Tkatchenko–Scheffler dispersion for PBE with NC UPF atomic densities. "
                   "PW accepts fixed or Fermi–Dirac occupations on any supported k mesh, restricted or "
                   "collinear. CudaPW requires standalone restricted Gamma with Fermi–Dirac occupations.")
        .def(nb::init<double>(), nb::arg("shell_tolerance_ha") = TS{}.shell_tolerance_ha)
        .def_ro("shell_tolerance_ha", &TS::shell_tolerance_ha, "Absolute image-shell energy threshold [Ha].");

    bind_method<PW>(m, "PW");
#ifdef ATV_HAS_CUDA
    bind_method<ATV::cuda::pw::PW>(m, "CudaPW");
#endif

    using ATV::cpu::pw::ProjectedBands;
    using ATV::cpu::pw::ProjectedBandsResult;
    nb::class_<ProjectedBandsResult>(m, "ProjectedBandsResult",
                                     "Global-axis orbital weights and site electron populations on the SCF mesh.")
        .def_ro("energy_ha", &ProjectedBandsResult::energy_ha)
        .def_ro("e_entropy_ha", &ProjectedBandsResult::e_entropy_ha)
        .def_ro("scf_converged", &ProjectedBandsResult::scf_converged)
        .def_ro("kfrac", &ProjectedBandsResult::kfrac)
        .def_ro("k_weights", &ProjectedBandsResult::k_weights)
        .def_ro("spins", &ProjectedBandsResult::spins)
        .def_ro("atom_indices", &ProjectedBandsResult::atom_indices)
        .def_ro("atomic_numbers", &ProjectedBandsResult::atomic_numbers)
        .def_ro("radial_ordinals", &ProjectedBandsResult::radial_ordinals)
        .def_ro("angular_momenta", &ProjectedBandsResult::angular_momenta)
        .def_ro("harmonics", &ProjectedBandsResult::harmonics)
        .def_ro("band_counts", &ProjectedBandsResult::band_counts)
        .def_prop_ro(
            "eigenvalues_ha",
            [](const ProjectedBandsResult& result) {
                const auto& x = result.eigenvalues_ha;
                return to_owned_array<nb::ndarray<nb::numpy, const double, nb::ndim<3>>>(
                    std::span(x.data(), x.size()), {x.shape()[0], x.shape()[1], x.shape()[2]});
            },
            nb::rv_policy::move, "Band energies [Ha] by spin, k and band. Absent bands are NaN.")
        .def_prop_ro(
            "occupations",
            [](const ProjectedBandsResult& result) {
                const auto& x = result.occupations;
                return to_owned_array<nb::ndarray<nb::numpy, const double, nb::ndim<3>>>(
                    std::span(x.data(), x.size()), {x.shape()[0], x.shape()[1], x.shape()[2]});
            },
            nb::rv_policy::move, "Signed occupations including spin degeneracy, before k weighting.")
        .def_prop_ro(
            "weights",
            [](const ProjectedBandsResult& result) {
                const auto& x = result.weights;
                return to_owned_array<nb::ndarray<nb::numpy, const double, nb::ndim<4>>>(
                    std::span(x.data(), x.size()), {x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]});
            },
            nb::rv_policy::move, "Squared projections by spin, k, band and orbital.")
        .def_prop_ro(
            "populations",
            [](const ProjectedBandsResult& result) {
                const auto& x = result.populations;
                return to_owned_array<nb::ndarray<nb::numpy, const double, nb::ndim<2>>>(std::span(x.data(), x.size()),
                                                                                         {x.shape()[0], x.shape()[1]});
            },
            nb::rv_policy::move, "Projected electrons by spin and Frame row.");
    nb::class_<ProjectedBands>(m, "ProjectedBands", "Symmetric Löwdin projection onto norm-conserving atomic orbitals.")
        .def(nb::init<>())
        .def("compute", compute_spectrum<ProjectedBands>, nb::arg("method"), nb::arg("frame"),
             "Converge PW and project its final bands. Energy includes the entropy term, both in Ha.");

    using ATV::cpu::pw::BandsResult;
    nb::class_<BandsResult>(m, "BandsResult",
                            "Path eigenvalues [Ry] indexed by k point and "
                            "band, with SCF chemical potential.")
        .def_ro("kfrac", &BandsResult::kfrac)
        .def_ro("eigenvalues_ry", &BandsResult::eigenvalues_ry)
        .def_ro("eigenvalues_beta_ry", &BandsResult::eigenvalues_beta_ry)
        .def_ro("nspin", &BandsResult::nspin)
        .def_ro("magnetization", &BandsResult::magnetization)
        .def_ro("e_vbm_ry", &BandsResult::e_vbm_ry)
        .def_ro("e_cbm_ry", &BandsResult::e_cbm_ry)
        .def_ro("gap_ry", &BandsResult::gap_ry)
        .def_ro("vbm_k", &BandsResult::vbm_k)
        .def_ro("cbm_k", &BandsResult::cbm_k)
        .def_ro("vbm_band", &BandsResult::vbm_band)
        .def_ro("cbm_band", &BandsResult::cbm_band)
        .def_ro("vbm_spin", &BandsResult::vbm_spin)
        .def_ro("cbm_spin", &BandsResult::cbm_spin)
        .def_ro("scf_converged", &BandsResult::scf_converged)
        .def_ro("energy_ry", &BandsResult::energy_ry)
        .def_ro("e_fermi_ry", &BandsResult::e_fermi_ry);

    using ATV::cpu::pw::DosResult;
    nb::class_<DosResult>(m, "DosResult", "Gaussian DOS [states/Ry/cell] and mesh chemical potential [Ry].")
        .def_ro("energy_ry", &DosResult::energy_ry)
        .def_ro("dos", &DosResult::dos)
        .def_ro("dos_alpha", &DosResult::dos_alpha)
        .def_ro("dos_beta", &DosResult::dos_beta)
        .def_ro("nspin", &DosResult::nspin)
        .def_ro("magnetization", &DosResult::magnetization)
        .def_ro("n_elec_to_vbm", &DosResult::n_elec_to_vbm)
        .def_ro("e_vbm_ry", &DosResult::e_vbm_ry)
        .def_ro("e_cbm_ry", &DosResult::e_cbm_ry)
        .def_ro("gap_ry", &DosResult::gap_ry)
        .def_ro("e_fermi_ry", &DosResult::e_fermi_ry)
        .def_ro("scf_converged", &DosResult::scf_converged)
        .def_ro("scf_energy_ry", &DosResult::scf_energy_ry);

    using ATV::cpu::pw::Bands;
    nb::class_<Bands>(m, "Bands", "Band structure on fractional reciprocal coordinates.")
        .def(nb::init<>())
        .def("set_n_bands", &Bands::set_n_bands, nb::arg("count"), "Bands per spin channel, at least 2 (default 8).")
        .def_prop_ro("n_bands", &Bands::n_bands, "Bands per spin channel.")
        .def("set_path", &Bands::set_path, nb::arg("kfrac"), "Follow explicit fractional k-points.")
        .def("set_diamond_path", &Bands::set_diamond_path, nb::arg("n_seg") = 4,
             "Follow the diamond path (the default) with shared segment endpoints.")
        .def_prop_ro("kfrac", &Bands::kfrac, "Fractional k-points of the path.")
        .def("compute", compute_spectrum<Bands>, nb::arg("method"), nb::arg("frame"),
             "Run SCF and compute the BandsResult on its frozen potential.");

    using ATV::cpu::pw::Dos;
    nb::class_<Dos>(m, "Dos", "Gaussian density of states with width and window in Ry.")
        .def(nb::init<>())
        .def("set_k_points", &Dos::set_k_points, nb::arg("mesh"),
             "MonkhorstPack mesh of the DOS (default 4x4x4 with Gamma), independent of the SCF mesh.")
        .def_prop_ro("k_points", &Dos::k_points, "MonkhorstPack mesh of the DOS.")
        .def("set_n_bands", &Dos::set_n_bands, nb::arg("count"), "Bands per k-point, at least 2 (default 8).")
        .def_prop_ro("n_bands", &Dos::n_bands, "Bands per k-point.")
        .def("set_broadening", &Dos::set_broadening, nb::arg("sigma_ry"),
             "Finite, positive Gaussian width [Ry] (default 0.05).")
        .def_prop_ro("sigma_ry", &Dos::sigma_ry, "Gaussian width [Ry].")
        .def("set_energy_axis", &Dos::set_energy_axis, nb::arg("n_bins"), nb::arg("window_ry") = nb::none(),
             "Number of bins (at least 2, default 200) and energy window "
             "(low, high) [Ry]. Without a window the axis reaches four widths "
             "beyond the lowest and the highest level.")
        .def_prop_ro("n_bins", &Dos::n_bins, "Number of energy bins.")
        .def_prop_ro("window_ry", &Dos::window_ry, "Energy window [Ry], None when automatic.")
        .def("compute", compute_spectrum<Dos>, nb::arg("method"), nb::arg("frame"),
             "Run SCF and compute the DosResult on its frozen potential.");

    using ATV::cpu::pw::DfptPhonon;
    using ATV::cpu::pw::DfptPhononResult;
    nb::class_<DfptPhononResult>(m, "DfptPhononResult",
                                 "Phonons at q. Each array access returns an independent NumPy copy.")
        .def_ro("n_atoms", &DfptPhononResult::n_atoms)
        .def_ro("scf_converged", &DfptPhononResult::scf_converged)
        .def_ro("response_converged", &DfptPhononResult::response_converged,
                "All response densities and inner CG solves converged.")
        .def_ro("max_asymmetry", &DfptPhononResult::max_asymmetry,
                "Maximum half-difference from the adjoint before "
                "symmetrization [eV/Å²].")
        .def_prop_ro(
            "frequencies",
            [](const DfptPhononResult& r) { return to_vector_array({r.frequencies.data(), r.frequencies.size()}); },
            nb::rv_policy::move,
            "Ascending 3N frequencies [cm⁻¹]. Negative values denote imaginary "
            "modes.")
        .def_prop_ro(
            "force_constants",
            [](const DfptPhononResult& r) {
                const auto& c = r.force_constants;
                return to_matrix_array({c.data(), c.size()}, c.shape()[0], c.shape()[1]);
            },
            nb::rv_policy::move, "Cartesian Hessian [eV/Å²], both axes indexed by 3*atom + axis.")
        .def_prop_ro(
            "force_constants_imag",
            [](const DfptPhononResult& r) {
                const auto& c = r.force_constants_imag;
                return to_matrix_array({c.data(), c.size()}, c.shape()[0], c.shape()[1]);
            },
            nb::rv_policy::move, "Imaginary Cartesian Hessian [eV/Å²], zero at Gamma.");

    nb::class_<DfptPhonon>(m, "DfptPhonon",
                           "Sternheimer phonons at fractional q for fixed occupations. "
                           "Direct finite q requires LDA. GGA is available at Gamma and folded q. "
                           "For folded q, set the mesh, grid and spin multiplicity for the supercell. "
                           "Gamma also accepts restricted Gaussian and MP orders 1–3.")
        .def(nb::init<>())
        .def("set_q", &DfptPhonon::set_q, nb::arg("q_frac"),
             "Set three finite fractional reciprocal coordinates of the input cell. "
             "All absolute components below 1e-14 select Gamma (default).")
        .def_prop_ro("q_frac", &DfptPhonon::q_frac, "Fractional phonon wavevector, returned by value.")
        .def("set_convergence", &DfptPhonon::set_convergence, nb::arg("tol"),
             "Volume-weighted L2 tolerance > 0 of each response density (default 1e-8).")
        .def_prop_ro("tol", &DfptPhonon::tol, "Response density tolerance.")
        .def("set_max_iter", &DfptPhonon::set_max_iter, nb::arg("max_iter"),
             "Response iteration limit per perturbation, at least 1 (default 80).")
        .def_prop_ro("max_iter", &DfptPhonon::max_iter, "Response iteration limit per perturbation.")
        .def("set_cg", &DfptPhonon::set_cg, nb::arg("max_iter"), nb::arg("tol") = nb::none(),
             "Inner CG solves: iteration limit (at least 1, default 200) and "
             "relative residual tolerance > 0 (default tol / 100 of the response).")
        .def_prop_ro("cg_tol", &DfptPhonon::cg_tol, "Relative CG residual tolerance.")
        .def_prop_ro("cg_max_iter", &DfptPhonon::cg_max_iter, "CG iteration limit.")
        .def("set_mixing", &DfptPhonon::set_mixing, nb::arg("fraction"),
             "Response density mixing fraction in (0, 1] (default 0.5). The "
             "history length is pulay_depth of the PW method.")
        .def_prop_ro("mix_beta", &DfptPhonon::mix_beta, "Response density mixing fraction.")
        .def(
            "compute",
            [](const DfptPhonon& phonon, const PW& method, const nb::object& frame_obj) {
                if (method.smearing() != Smearing::none && !ATV::cpu::pw::internal::is_gamma(phonon.q_frac()))
                    throw std::invalid_argument("Finite-q DFPT requires fixed occupations");
                if (method.smearing() == Smearing::fermi_dirac ||
                    (method.spin_polarized() && method.smearing() != Smearing::none))
                {
                    throw std::invalid_argument("Python Gamma DFPT requires fixed occupations or "
                                                "restricted Gaussian or Methfessel-Paxton orders 1–3");
                }
                auto fref = borrow_molpy_frame(frame_obj);
                const auto work = periodic_frame(*fref);
                nb::gil_scoped_release release;
                return phonon.compute(method, work);
            },
            nb::arg("method"), nb::arg("frame"),
            "Run ground-state SCF and all displacement responses without modifying "
            "the periodic Frame. Folded cells repeat atoms.pw_species for each image. "
            "Grimme D2 raises ValueError at every q because its force constants are unavailable. "
            "For restricted Gaussian or MP orders 1–3, "
            "converge method.set_extra_bands. If the frozen eigenpair checks fail, "
            "compute raises RuntimeError before response iteration and returns no flags. "
            "set_cg controls only the response solves. "
            "No acoustic sum rule is imposed. Check both convergence flags "
            "before using the result.");
#else
    (void)m;
#endif
}
