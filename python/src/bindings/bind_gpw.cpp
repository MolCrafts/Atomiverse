/// @file Periodic GPW on a borrowed molpy Frame.
#include "bind_modules.h"
#include "energy_result.h"
#include "force_array.h"
#include "k_points.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"
#include "smearing_names.h"
#include "xc_names.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cpu/gpw/berry_polarization.h"
#include "atomiverse/cpu/gpw/gapw_augmentation.h"
#include "atomiverse/cpu/gpw/gapw_rks.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/cpu/gpw/internal/xdm_moments.h"
#include "atomiverse/cpu/gpw/periodic_wannier.h"
#include "atomiverse/cpu/scf/basis_data/xdm_neutral.h"

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/gpw/gpw.cuh"
#endif

namespace
{
using namespace ATV::cpu::gpw;

// Keep Python results independent of the next solve without copying AO matrices.
struct Summary : ATV::electronic::EnergyResult
{
    using Grid = nb::ndarray<nb::numpy, const double, nb::ndim<3>>;
    std::vector<GapwCenter> gapw_centers;
    std::vector<GapwXcCenter> xc_centers;
    double e_disp;
    decltype(GpwResult::xdm_atoms) xdm_atoms;
    std::vector<double> volume_ratios;
    nb::object vv10_density = nb::none();
    nb::object vv10_potential = nb::none();
    decltype(GpwResult::vv10_shape) vv10_shape;
    std::vector<double> mulliken_spin;

    decltype(GpwResult::k_frac) k_frac;
    decltype(GpwResult::k_weights) k_weights;
    decltype(GpwResult::eps_k) eps_k;
    decltype(GpwResult::eps_k_beta) eps_k_beta;
    decltype(GpwResult::f_k) f_k;
    decltype(GpwResult::f_k_beta) f_k_beta;
    std::vector<std::size_t> fixed_rks_columns;

    explicit Summary(const GpwResult& r)
        : ATV::electronic::EnergyResult(static_cast<const ATV::electronic::EnergyResult&>(r)),
          gapw_centers(r.gapw_centers), xc_centers(r.xc_centers), e_disp(r.e_disp), xdm_atoms(r.xdm_atoms),
          volume_ratios(r.volume_ratios), vv10_shape(r.vv10_shape), mulliken_spin(r.mulliken_spin), k_frac(r.k_frac),
          k_weights(r.k_weights), eps_k(r.eps_k), eps_k_beta(r.eps_k_beta), f_k(r.f_k), f_k_beta(r.f_k_beta),
          fixed_rks_columns(r.fixed_rks_columns())
    {
        if (vv10_shape)
        {
            const auto [nx, ny, nz] = *vv10_shape;
            vv10_density = to_owned_array<Grid, double>(r.vv10_density, {nx, ny, nz}).cast();
            vv10_potential = to_owned_array<Grid, double>(r.vv10_potential, {nx, ny, nz}).cast();
        }
    }
};

// Only a frozen calculation consumes this extra block. Keep the ordinary schema strict.
ATV::cpu::Frame import_gapw(const molrs::FrameRef& ref)
{
    constexpr std::array<std::string_view, 1> blocks{"gapw"};
    auto work = ATV::cpu::from_molpy(ref, blocks);
    if (!molrs::frame_has_block(ref, "gapw") || molrs::frame_block_columns(ref, "gapw").size() != 5)
        throw std::invalid_argument("Supply a gapw block with tag, i, j, hard and soft");
    const auto n = molrs::frame_block_n_rows(ref, "gapw");
    if (n <= 0 || n > std::numeric_limits<int>::max())
        throw std::invalid_argument("Supply a nonempty gapw block with an int32 row count");
    auto& block = work.blocks.emplace("gapw", ATV::cpu::Block(static_cast<int>(n))).first->second;
    const auto insert = [&](auto key, const auto& data) {
        if (data.size() != static_cast<std::size_t>(n))
            throw std::invalid_argument("Supply scalar gapw columns");
        block.insert(key.key, {.dtype = key.dtype});
        std::copy(data.begin(), data.end(), work.span(key).data());
    };
    for (const auto& key : {GapwAugmentation::row, GapwAugmentation::column})
        insert(key, molrs::frame_column_i32(ref, "gapw", key.key));
    insert(GapwAugmentation::tag, molrs::frame_column_i32(ref, "gapw", "tag"));
    for (const auto& key : {GapwAugmentation::hard, GapwAugmentation::soft})
        insert(key, molrs::frame_column_f64(ref, "gapw", key.key));
    return work;
}

void publish_gapw(const nb::object& frame, const ATV::cpu::Frame& work)
{
    auto meta = frame.attr("meta");
    if (!nb::cast<bool>(meta.attr("__contains__")("energy")))
        meta["energy"] = work.meta.get(ATV::kEnergy);
}

using Treatment = GpwDft::DensityTreatment;

Treatment density_treatment_from_name(const std::string& name)
{
    if (name == "GPW")
        return Treatment::GPW;
    if (name == "GAPW")
        return Treatment::GAPW;
    throw std::invalid_argument("density_treatment must be GPW or GAPW");
}

/// A method and the species of its last build: a solve refuses other species,
/// whose spin counts the build has not checked.
template <class Method>
struct PeriodicGpw : Method
{
    std::vector<int> species;

    PeriodicGpw(std::vector<Kind> kinds, double cutoff_ry, const std::string& xc,
                std::vector<double> subgrid_cutoffs_ry)
        : Method(require_kinds(std::move(kinds)), cutoff_ry, xc_from_name(xc), std::move(subgrid_cutoffs_ry))
    {
    }

    PeriodicGpw(std::vector<Kind> kinds, double cutoff_ry, const std::string& xc,
                std::vector<double> subgrid_cutoffs_ry, const std::string& treatment)
        : Method(treatment == "GAPW" ? std::move(kinds) : require_kinds(std::move(kinds)), cutoff_ry, xc_from_name(xc),
                 std::move(subgrid_cutoffs_ry), density_treatment_from_name(treatment))
    {
    }

    [[nodiscard]] bool frozen() const
    {
        if constexpr (std::is_same_v<Method, GpwDft>)
            return this->density_treatment() == Treatment::GAPW;
        return false;
    }

    static std::vector<Kind> require_kinds(std::vector<Kind> kinds)
    {
        if (kinds.empty())
            throw std::invalid_argument("Supply at least one Kind");
        return kinds;
    }

    [[nodiscard]] ATV::cpu::Frame import_frame(const molrs::FrameRef& ref, bool building = false) const
    {
        if (!frozen() && molrs::frame_has_block(ref, "gapw"))
            throw std::invalid_argument("Use density_treatment='GAPW' with a frozen gapw block");
        auto work = frozen() ? import_gapw(ref) : ATV::cpu::from_molpy(ref, "electronic");
        if (!frozen() && (!(work.box.volume() > 0) || !std::isfinite(work.box.volume())))
            throw std::invalid_argument("GPW requires a box with positive finite volume");
        if (!building)
        {
            const int* z = work.span(ATV::kAtom_atomic_number);
            if (species.empty())
            {
                throw std::logic_error("Call build(frame) before calc_energy, calc_forces or "
                                       "calc_stress");
            }
            if (!std::equal(species.begin(), species.end(), z, z + work.nlocal()))
                throw std::invalid_argument("Atomic numbers changed, call build(frame) again");
        }
        return work;
    }
};

template <class Spectrum>
auto compute_spectrum(const Spectrum& spectrum, PeriodicGpw<GpwDft>& method, const nb::object& frame)
{
    auto ref = borrow_molpy_frame(frame);
    auto work = method.import_frame(*ref);
    nb::gil_scoped_release release;
    return spectrum.compute(method, work);
}

/// Bind the setters and getters of `GpwParameters`.
template <class Method>
void bind_parameters(nb::class_<PeriodicGpw<Method>>& method)
{
    using Handle = PeriodicGpw<Method>;
    using ATV::electronic::KPointList;
    using ATV::electronic::MonkhorstPack;
    method.def_prop_ro("kinds", &Handle::kinds, "Basis and potential of each element.")
        .def_prop_ro("cutoff_ry", &Handle::cutoff_ry, "Density grid cutoff [Ry].")
        .def_prop_ro("subgrid_cutoffs_ry", &Handle::subgrid_cutoffs_ry, "Explicit cutoffs below the finest grid [Ry].")
        .def("set_convergence", &Handle::set_convergence, nb::arg("tol"), nb::arg("residual") = nb::none(),
             "Thresholds of the SCF energy change and of the commutator of Hamiltonian and density [Ha]. Without "
             "residual the second is 1000*tol, at most 1e-5.")
        .def_prop_ro("tol", &Handle::tol, "SCF energy threshold [Ha].")
        .def_prop_ro("residual_tol", &Handle::residual_tol, "SCF commutator threshold [Ha].")
        .def("set_max_iter", &Handle::set_max_iter, nb::arg("max_iter"), "Cap the SCF iterations (default 100).")
        .def_prop_ro("max_iter", &Handle::max_iter, "Maximum SCF iterations.")
        .def("set_diis", &Handle::set_diis, nb::arg("history"),
             "Kohn-Sham matrices kept for the extrapolation (default 6); 0 selects linear density mixing.")
        .def_prop_ro("diis_history", &Handle::diis_history, "DIIS history length; 0 for linear mixing.")
        .def("set_mixing", &Handle::set_mixing, nb::arg("fraction"),
             "Part of the new density in linear mixing, in (0, 1] (default 0.5).")
        .def_prop_ro("mix_beta", &Handle::mix_beta, "Linear density mixing fraction.")
        .def("set_level_shift", &Handle::set_level_shift, nb::arg("shift_ha"),
             "Raise the virtual levels in the Gamma diagonalization [Ha].")
        .def_prop_ro("level_shift", &Handle::level_shift, "Virtual level shift [Ha].")
        .def("set_orbital_transformation", &Handle::set_orbital_transformation, nb::arg("on"),
             "Minimize over the occupied orbitals instead of diagonalizing. Not with smearing.")
        .def_prop_ro("use_ot", &Handle::use_ot, "Whether the orbital transformation replaces diagonalization.")
        .def("set_spin", &Handle::set_spin, nb::arg("n_alpha"), nb::arg("n_beta"),
             nb::arg("atom_guess") = std::vector<double>{},
             "Solve both spin densities with explicit electron counts. Without this call the method is closed-shell. "
             "atom_guess gives the sign and relative size of the starting moment of each atom. "
             "For GpwDft, counts must sum to valence minus charge on every mesh, including with smearing. "
             "For CudaGpwDft at Gamma, counts must sum to the neutral valence count.")
        .def_prop_ro("is_uks", &Handle::is_uks, "Whether the two spin densities are solved separately.")
        .def_prop_ro("n_alpha", &Handle::n_alpha, "Spin-up valence electrons of set_spin.")
        .def_prop_ro("n_beta", &Handle::n_beta, "Spin-down valence electrons of set_spin.")
        .def_prop_ro("atom_spin_guess", &Handle::atom_spin_guess, "Starting moment of each atom.")
        .def_prop_ro("n_occ", &Handle::n_occ,
                     "Number of closed-shell electron pairs. Zero before build and always zero for UKS. "
                     "On GpwDft, set_charge resets it to zero until the next build or solve.")
        .def(
            "set_smearing",
            [](Handle& self, const std::string& kind, double width_ry, int order) {
                self.set_smearing(smearing_kind(kind), width_ry, order);
            },
            nb::arg("kind"), nb::arg("width_ry") = 0.02, nb::arg("order") = 1,
            "Fractional occupations around the Fermi level: 'fermi_dirac', 'methfessel_paxton' or 'none'.")
        .def_prop_ro(
            "smearing", [](const Handle& self) { return smearing_kind_name(self.smearing()); }, "Smearing kind.")
        .def_prop_ro("degauss", &Handle::degauss, "Smearing width [Ry].")
        .def_prop_ro("mp_order", &Handle::mp_order, "Methfessel-Paxton order.")
        .def("set_k_points", nb::overload_cast<const MonkhorstPack&>(&Handle::set_k_points), nb::arg("k_points"),
             "Sample a MonkhorstPack mesh.")
        .def("set_k_points", nb::overload_cast<KPointList>(&Handle::set_k_points), nb::arg("k_points"),
             "Sample the points of a KPointList, without folding.")
        .def_prop_ro("k_points", &Handle::k_points, "The sampled MonkhorstPack or KPointList.")
        .def("set_dispersion", &Handle::set_dispersion, nb::arg("dispersion").none(),
             "One dispersion model of atomiverse.gpw or atomiverse.pw.D2, or None.")
        .def_prop_ro("dispersion", &Handle::dispersion, "The dispersion model, or None.")
        .def("set_plus_u", &Handle::set_plus_u, nb::arg("shells"), "DFT+U shells; an empty list turns it off.")
        .def_prop_ro("plus_u", &Handle::plus_u, "DFT+U shells.")
        .def("set_nonperiodic", &Handle::set_nonperiodic, nb::arg("isolated"), nb::arg("wrap_products") = false,
             "Isolated Gamma-only system with Martyna-Tuckerman electrostatics. Pad every face by at least 15% of the "
             "cell edge. wrap_products lets product tails wrap around the cell.")
        .def_prop_ro("nonperiodic", &Handle::nonperiodic, "Whether the system is isolated.")
        .def_prop_ro("mt_wrap_products", &Handle::mt_wrap_products, "Whether product tails of an isolated system wrap.")
        .def("set_grid", &Handle::set_grid, nb::arg("levels"), nb::arg("rel_cutoff_ry") = 40.0,
             nb::arg("progression_factor") = 3.0, nb::arg("commensurate") = false,
             "Number of density grids, the cutoff a product with unit exponent needs [Ry], the ratio of successive "
             "cutoffs, and whether the grids halve the points of each axis instead.")
        .def_prop_ro("ngrids", &Handle::ngrids, "Number of density grids.")
        .def_prop_ro("rel_cutoff", &Handle::rel_cutoff, "Cutoff a product with unit exponent needs [Ry].")
        .def_prop_ro("progression_factor", &Handle::progression_factor, "Ratio of successive grid cutoffs.")
        .def_prop_ro("commensurate", &Handle::commensurate, "Whether successive grids halve the points of each axis.")
        .def("set_local_pp_on_grid", &Handle::set_local_pp_on_grid, nb::arg("on_grid"),
             "Integrate the local short-range GTH term on the grid (default) or analytically. With k points the "
             "analytic choice also screens Gaussian products for density and potential.")
        .def_prop_ro("local_pp_on_grid", &Handle::local_pp_on_grid, "Whether local short-range GTH is on the grid.")
        .def("set_eps_default", &Handle::set_eps_default, nb::arg("eps"),
             "Magnitude at which a Gaussian tail is cut, in (0, 1) (default 1e-8).")
        .def_prop_ro("eps_default", &Handle::eps_default, "Gaussian tail cutoff.")
        .def("set_lindep_threshold", &Handle::set_lindep_threshold, nb::arg("threshold"),
             "Smallest overlap eigenvalue of a basis direction that is kept (default 1e-8).")
        .def_prop_ro("lindep_threshold", &Handle::lindep_threshold, "Overlap eigenvalue threshold.")
        .def("set_stress_strain", &Handle::set_stress_strain, nb::arg("step"),
             "Strain step of the stress, in (0, 0.1) (default 2e-3).")
        .def_prop_ro("stress_strain_h", &Handle::stress_strain_h, "Strain step of the stress.")
        .def("set_stress_axes", &Handle::set_stress_axes, nb::arg("axes"),
             "Mask (x, y, z) of the diagonal stress; a masked axis reports 0.")
        .def_prop_ro("stress_axes", &Handle::stress_axes, "Axes whose diagonal stress is computed.");
}

/// Release the GIL for a correlation method on the last converged SCF.
template <auto Compute, class Handle, class... Arguments>
auto correlate(Handle& self, Arguments... arguments)
{
    if (self.species.empty())
        throw std::logic_error("Call build(frame) before a correlation method");
    nb::gil_scoped_release release;
    return (self.*Compute)(arguments...);
}

template <class Method>
void bind_method(nb::module_& m, const char* name)
{
    using Handle = PeriodicGpw<Method>;
    nb::class_<Handle> method(m, name,
                              std::is_same_v<Method, GpwDft>
                                  ? "Periodic GPW Kohn-Sham method. cutoff_ry is the density grid cutoff in Ry; "
                                    "subgrid_cutoffs_ry lists coarser grids in descending order. The set_* methods "
                                    "change the other parameters, and calls take effect at the next solve."
                                  : "Periodic GPW Kohn-Sham method on a CUDA device, with fixed occupations. It takes "
                                    "the parameters of GpwDft; build refuses those without a device path.");
    if constexpr (std::is_same_v<Method, GpwDft>)
    {
        method
            .def(nb::init<std::vector<Kind>, double, const std::string&, std::vector<double>, const std::string&>(),
                 nb::arg("kinds"), nb::arg("cutoff_ry"), nb::arg("xc"),
                 nb::arg("subgrid_cutoffs_ry") = std::vector<double>{}, nb::kw_only(),
                 nb::arg("density_treatment") = "GPW",
                 "Select GPW for a smooth SCF or GAPW for the isolated frozen correction. "
                 "For GAPW, kinds may be empty. Call set_gapw_augmentation before build.")
            .def_prop_ro("density_treatment", [](const Handle& self) { return self.frozen() ? "GAPW" : "GPW"; })
            .def("set_gapw_augmentation", &Handle::set_gapw_augmentation, nb::arg("kinds"),
                 nb::arg("radial_points") = 160, nb::arg("term") = GapwTerm::hartree,
                 "Supply GapwKind profiles and select Hartree (default) or restricted PBE XC for the frozen "
                 "projection. Call build(frame) after changing the profiles or term.");
    }
    else
    {
        method.def(nb::init<std::vector<Kind>, double, const std::string&, std::vector<double>>(), nb::arg("kinds"),
                   nb::arg("cutoff_ry"), nb::arg("xc"), nb::arg("subgrid_cutoffs_ry") = std::vector<double>{});
    }
    bind_parameters<Method>(method);

    if constexpr (std::is_same_v<Method, GpwDft>)
    {
        method
            .def("set_charge", &Handle::set_charge, nb::arg("charge"),
                 "Set periodic cell charge in e. Positive values remove electrons. A uniform background "
                 "compensates the charge in periodic Poisson. Incompatible with isolated boundaries and D4.")
            .def_prop_ro("charge", &Handle::charge, "Net cell charge in e before compensation (default zero).");
        method.def("g0w0", &correlate<&GpwDft::g0w0, Handle, std::optional<int>, bool, G0W0Exchange>,
                   nb::arg("max_virt") = nb::none(), nb::arg("ri") = true, nb::arg("exchange") = G0W0Exchange::crystal,
                   "Spectral G0W0 after converged fixed-occupation calc_energy(frame). "
                   "Use a full equal-weight mesh with ri=True. max_virt caps only screening. "
                   "Periodic exchange omits the zero mode. Check converged before using the snapshot.");
        method.def("mp2", &correlate<&GpwDft::mp2, Handle, std::optional<int>, bool, double, double>,
                   nb::arg("max_virt") = nb::none(), nb::arg("ri") = true, nb::arg("os_scale") = 1.0,
                   nb::arg("ss_scale") = 1.0,
                   "Return a GpwMp2Result snapshot after converged diagonalization with fixed occupations. "
                   "max_virt caps virtuals per spin and k point. Explicit meshes require RI. "
                   "Finite os_scale and ss_scale weight the unscaled spin components in e_corr.");
        method.def("direct_rpa", &correlate<&GpwDft::direct_rpa, Handle, std::optional<int>, bool>,
                   nb::arg("max_virt") = nb::none(), nb::arg("ri") = true,
                   "After a converged canonical calc_energy(frame) with fixed occupations, "
                   "return a GpwRpaResult snapshot. A failed run, including frame "
                   "validation, requires a new converged run. "
                   "e_total adds correlation to the SCF energy without replacing "
                   "exchange. max_virt caps the virtual orbitals.");
    }
    method.def_prop_ro("xc", [](const Handle& self) { return xc_name(self.xc()); })
        .def_prop_ro(
            "last_result", [](const Handle& self) { return Summary(self.last_result()); },
            "Snapshot of the most recent SCF or isolated frozen correction.")
        .def(
            "build",
            [](Handle& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                self.species.clear();
                auto work = self.import_frame(*ref, true);
                const int* z = work.span(ATV::kAtom_atomic_number);
                nb::gil_scoped_release release;
                if constexpr (!std::is_same_v<Method, GpwDft>)
                {
                    if (!self.frozen() && self.is_uks() && !self.uses_kpath())
                    {
                        long long electrons = 0;
                        for (const auto& atom : internal::GpwDftAccess::atoms_from_frame(self, work))
                            electrons += static_cast<long long>(atom.z_val);
                        if (static_cast<long long>(self.n_alpha()) + self.n_beta() != electrons)
                        {
                            throw std::invalid_argument(
                                "set_spin: n_alpha + n_beta must be the neutral valence electron "
                                "count (" +
                                std::to_string(electrons) + ")");
                        }
                    }
                }
                self.build(work);
                self.species.assign(z, z + work.nlocal());
            },
            nb::arg("frame"),
            "Check the orthorhombic cell and the parameters, and derive the closed-shell occupation. Build again if "
            "atomic numbers change. For closed-shell GpwDft, valence minus charge must be positive and even. "
            "Frozen GAPW checks the species and projection block without deriving occupations.")
        .def(
            "calc_energy",
            [](Handle& self, const nb::object& frame) {
                if constexpr (std::is_same_v<Method, GpwDft>)
                    internal::GpwDftAccess::invalidate_reference(self);
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                {
                    nb::gil_scoped_release release;
                    self.calc_energy(work);
                }
                if (self.frozen())
                {
                    publish_gapw(frame, work);
                }
                else
                {
                    ATV::cpu::to_molpy(work, *ref);
                }
                return Summary(self.last_result());
            },
            nb::arg("frame"),
            "Return a GpwResult and publish energy in Frame units. Check "
            "converged for SCF. Frozen GAPW returns only the selected correction in energy_ha, with Hartree "
            "gapw_centers or PBE xc_centers, preserving an existing Frame energy.")
        .def(
            "calc_stress",
            [](Handle& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                if constexpr (std::is_same_v<Method, GpwDft>)
                {
                    if (self.is_uks() || self.uses_kpath())
                    {
                        throw std::invalid_argument("GPW stress requires fixed-occupation Gamma RKS "
                                                    "with the default k mesh and no explicit k points");
                    }
                }
                std::array<double, 6> sigma{};
                {
                    nb::gil_scoped_release release;
                    sigma = self.calc_stress(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return to_vector_array(sigma);
            },
            nb::arg("frame"),
            "Run fixed-occupation Gamma RKS and return compression-positive "
            "stress (xx, yy, zz, xy, xz, yz) in eV/Å³ as an independent array. "
            "Shear entries and disabled axes are zero placeholders. Publish "
            "energy and the "
            "extensive virial (stress times volume) in the Frame's energy "
            "units (eV for electronic, kcal/mol for real). Raises RuntimeError "
            "on nonconvergence.")
        .def(
            "calc_forces",
            [](Handle& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                std::vector<double> flat;
                {
                    nb::gil_scoped_release release;
                    self.calc_forces(work);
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
            "an independent (N, 3) array in eV/Å for electronic units. Raises "
            "RuntimeError on "
            "nonconvergence.");
}

/// Bind the values the setters of a method take.
void bind_values(nb::module_& m)
{
    using namespace ATV::gpw;
    bind_monkhorst_pack(m);
    bind_k_point_list(m);

    nb::enum_<PlusUProjector>(m, "GpwPlusUProjector", "Projector of the DFT+U occupation.")
        .value("GrossMulliken", PlusUProjector::GrossMulliken)
        .value("NetMulliken", PlusUProjector::NetMulliken, "Requires spin-polarized Gamma without OT or smearing.");
    nb::class_<PlusU>(m, "GpwPlusU", "Dudarev DFT+U on one shell of one element.")
        .def(
            "__init__",
            [](PlusU* self, int atomic_number, int l, double u_minus_j_ev, PlusUProjector projector) {
                new (self) PlusU(static_cast<molrs::Element>(atomic_number), l, u_minus_j_ev, projector);
            },
            nb::arg("atomic_number"), nb::arg("l"), nb::arg("u_minus_j_ev"),
            nb::arg("projector") = PlusUProjector::GrossMulliken)
        .def_prop_ro("atomic_number", [](const PlusU& shell) { return static_cast<int>(shell.element); })
        .def_ro("l", &PlusU::l, "Angular momentum of the shell.")
        .def_ro("u_minus_j_ev", &PlusU::u_minus_j_ev, "Effective U-J [eV].")
        .def_ro("projector", &PlusU::projector);

    nb::class_<D3>(m, "GpwD3", "Grimme D3 with the PBE parameters.")
        .def(
            "__init__",
            [](D3* self, bool becke_johnson, bool three_body, double cutoff_bohr) {
                new (self)
                    D3{becke_johnson ? ATV::pw::D3Damping::bj : ATV::pw::D3Damping::zero, three_body, cutoff_bohr};
            },
            nb::arg("becke_johnson") = false, nb::arg("three_body") = false, nb::arg("cutoff_bohr") = kD3CutoffBohr)
        .def_prop_ro(
            "becke_johnson", [](const D3& model) { return model.damping == ATV::pw::D3Damping::bj; },
            "Becke-Johnson instead of zero damping.")
        .def_ro("three_body", &D3::three_body, "Add the Axilrod-Teller-Muto term.")
        .def_ro("cutoff_bohr", &D3::cutoff_bohr, "Pair and triple cutoff [Bohr].");
    nb::class_<D4>(m, "GpwD4", "Grimme D4 with the PBE parameters.")
        .def(
            "__init__", [](D4* self, bool three_body) { new (self) D4{three_body}; }, nb::arg("three_body") = false)
        .def_ro("three_body", &D4::three_body, "Add the Axilrod-Teller-Muto term.");
    nb::class_<TS>(m, "GpwTS", "Tkatchenko-Scheffler pair dispersion with the PBE parameters.")
        .def(
            "__init__", [](TS* self, bool hirshfeld) { new (self) TS{hirshfeld}; }, nb::arg("hirshfeld") = false)
        .def_ro("hirshfeld", &TS::hirshfeld, "Scale by the Hirshfeld volumes of the density; energy only.");
    using Ref = ATV::dispersion::XDMReference;
    nb::class_<Ref>(m, "GpwXDMReference", "Neutral H or O data in atomic units. Supply Z alone for the PBE tables.")
        .def(
            "__init__",
            [](Ref* self, int z) {
                const auto data = ATV::cpu::scf::internal::xdm_neutral();
                const auto it = std::ranges::find(*data, z, &Ref::z);
                if (it == data->end())
                    throw std::invalid_argument("XDM neutral data require H or O");
                new (self) Ref(*it);
            },
            nb::arg("z"))
        .def(nb::init<int, double, double, std::vector<std::array<double, 4>>>(), nb::arg("z"), nb::arg("volume"),
             nb::arg("alpha"), nb::arg("spline"))
        .def_ro("z", &Ref::z)
        .def_ro("volume", &Ref::volume, "Free volume [Bohr³].")
        .def_ro("alpha", &Ref::alpha, "Polarizability [Bohr³].")
        .def_ro("spline", &Ref::spline, "Uniform cubics of r² times the neutral density, in q.");
    nb::class_<XDM>(m, "GpwXDM",
                    "Omit references for fixed moments. Supply neutral data for isolated restricted PBE energy only.")
        .def(nb::init<>())
        .def(nb::init<std::optional<std::vector<Ref>>>(), nb::arg("references"))
        .def_ro("references", &XDM::references);
    nb::class_<MBD>(m, "GpwMBD", "Many-body dispersion MBD@rsSCS with the PBE parameters.")
        .def(
            "__init__",
            [](MBD* self, std::optional<std::array<int, 3>> k_mesh, bool hirshfeld) {
                new (self) MBD{k_mesh, hirshfeld};
            },
            nb::arg("k_mesh") = nb::none(), nb::arg("hirshfeld") = false)
        .def_ro("k_mesh", &MBD::k_mesh, "Mesh of the periodic sum; None treats one cell as a cluster.")
        .def_ro("hirshfeld", &MBD::hirshfeld, "Scale by the Hirshfeld volumes of the density; energy only.");
    nb::enum_<NonlocalCorrelation>(m, "GpwNonlocalCorrelation", "Nonlocal correlation in the SCF; periodic cells only.")
        .value("vdw_df", NonlocalCorrelation::vdw_df)
        .value("vdw_df2", NonlocalCorrelation::vdw_df2)
        .value("rvv10", NonlocalCorrelation::rvv10)
        .value("vv10", NonlocalCorrelation::vv10, "Original VV10, b=5.9 and C=0.0093, added to the selected XC.");
}

molrs::Element checked_element(int z)
{
    if (z < 1 || z > 118)
        throw std::invalid_argument("atomic_number must be in 1..118");
    return static_cast<molrs::Element>(z);
}

using Rows = std::vector<std::vector<double>>;

std::vector<double> flatten_rows(const Rows& rows, std::size_t width)
{
    if (width != 0 && rows.size() > std::numeric_limits<int>::max() / width)
        throw std::invalid_argument("GPW matrix is too large");
    std::vector<double> values;
    values.reserve(rows.size() * width);
    for (const auto& row : rows)
    {
        if (row.size() != width)
            throw std::invalid_argument("GPW matrix row has the wrong number of columns");
        values.insert(values.end(), row.begin(), row.end());
    }
    return values;
}

Rows matrix_rows(const std::vector<double>& values, int width)
{
    Rows rows;
    for (auto it = values.begin(); it != values.end(); it += width)
        rows.emplace_back(it, it + width);
    return rows;
}

void bind_kind(nb::module_& m)
{
    nb::class_<GaussianBasisSet>(
        m, "GaussianBasisSet",
        "Shared exponents [Bohr^-2]. Raw coef rows follow exps, columns follow increasing l then shell.")
        .def(
            "__init__",
            [](GaussianBasisSet* self, int n, int lmin, std::vector<int> nshell, std::vector<double> exps,
               const Rows& coef) {
                if (lmin < 0 || lmin > GaussianBasisSet::kMaxL || nshell.empty() ||
                    nshell.size() > static_cast<std::size_t>(GaussianBasisSet::kMaxL + 1 - lmin))
                    throw std::invalid_argument("nshell must span angular momenta in 0..6");
                const int lmax = lmin + static_cast<int>(nshell.size()) - 1;
                int width = 0;
                for (int count : nshell)
                {
                    if (count < 0 || count > std::numeric_limits<int>::max() - width)
                        throw std::invalid_argument("invalid shell count");
                    width += count;
                }
                if (width == 0 || exps.empty() || coef.size() != exps.size())
                    throw std::invalid_argument("supply one coef row per exponent and at least one shell");
                new (self) GaussianBasisSet{
                    n, lmin, lmax, std::move(exps), std::move(nshell), width, flatten_rows(coef, width)};
            },
            nb::arg("n"), nb::arg("lmin"), nb::arg("nshell"), nb::arg("exps"), nb::arg("coef"))
        .def_ro("n", &GaussianBasisSet::n)
        .def_ro("lmin", &GaussianBasisSet::lmin)
        .def_ro("lmax", &GaussianBasisSet::lmax)
        .def_ro("nshell", &GaussianBasisSet::nshell)
        .def_ro("exps", &GaussianBasisSet::exps)
        .def_prop_ro("nexp", &GaussianBasisSet::nexp)
        .def_ro("ncoef", &GaussianBasisSet::ncoef)
        .def_prop_ro("coef", [](const GaussianBasisSet& s) { return matrix_rows(s.coef, s.ncoef); });
    nb::class_<GaussianBasis>(m, "GaussianBasis", "Explicit contraction sets for one element. The name is a label.")
        .def(
            "__init__",
            [](GaussianBasis* self, int z, std::string name, std::vector<GaussianBasisSet> sets) {
                new (self) GaussianBasis(checked_element(z), std::move(name), std::move(sets));
            },
            nb::arg("atomic_number"), nb::arg("name"), nb::arg("sets"))
        .def_prop_ro("atomic_number", [](const GaussianBasis& b) { return static_cast<int>(b.element); })
        .def_ro("name", &GaussianBasis::name)
        .def_ro("sets", &GaussianBasis::sets);
    nb::class_<GthNonlocalChannel>(
        m, "GthNonlocalChannel",
        "Projectors for angular momentum l with radius r [Bohr] and full symmetric coupling h [Ha].")
        .def(
            "__init__",
            [](GthNonlocalChannel* self, int l, double r, const Rows& h) {
                auto values = flatten_rows(h, h.size());
                new (self) GthNonlocalChannel{l, r, static_cast<int>(h.size()), std::move(values)};
            },
            nb::arg("l"), nb::arg("r"), nb::arg("h"))
        .def_ro("l", &GthNonlocalChannel::l)
        .def_ro("r", &GthNonlocalChannel::r)
        .def_ro("nproj", &GthNonlocalChannel::nproj)
        .def_prop_ro("h", [](const GthNonlocalChannel& c) { return matrix_rows(c.h, c.nproj); });
    nb::class_<GthPotential>(
        m, "GthPotential",
        "Explicit valence charge, rloc [Bohr], unscaled cloc [Ha] and channels in increasing l. The name is a label.")
        .def(
            "__init__",
            [](GthPotential* self, int z, std::string name, int zion, double rloc, std::vector<double> cloc,
               std::vector<GthNonlocalChannel> channels) {
                new (self)
                    GthPotential(checked_element(z), std::move(name), zion, rloc, std::move(cloc), std::move(channels));
            },
            nb::arg("atomic_number"), nb::arg("name"), nb::arg("zion"), nb::arg("rloc"), nb::arg("cloc"),
            nb::arg("channels"))
        .def_prop_ro("atomic_number", [](const GthPotential& p) { return static_cast<int>(p.element); })
        .def_ro("name", &GthPotential::name)
        .def_ro("zion", &GthPotential::zion)
        .def_ro("rloc", &GthPotential::rloc)
        .def_ro("cloc", &GthPotential::cloc)
        .def_ro("channels", &GthPotential::channels);
    nb::class_<Kind>(m, "Kind", "Validate one element with a Gaussian basis and GTH potential, each named or explicit.")
        .def(
            "__init__",
            [](Kind* self, int z, std::variant<std::string, GaussianBasis> basis,
               std::variant<std::string, GthPotential> potential) {
                const auto element = checked_element(z);
                new (self) Kind(element,
                                std::holds_alternative<std::string>(basis)
                                    ? GaussianBasis(element, std::get<std::string>(basis))
                                    : std::get<GaussianBasis>(std::move(basis)),
                                std::holds_alternative<std::string>(potential)
                                    ? GthPotential(element, std::get<std::string>(potential))
                                    : std::get<GthPotential>(std::move(potential)));
            },
            nb::arg("atomic_number"), nb::arg("basis"), nb::arg("potential"))
        .def_prop_ro("atomic_number", [](const Kind& k) { return static_cast<int>(k.element); })
        .def_ro("basis", &Kind::basis)
        .def_ro("potential", &Kind::pot);
}
} // namespace

void bind_gpw(nb::module_& m)
{
    bind_values(m);
    using Gapw = GapwAugmentation;
    nb::class_<GapwKind>(m, "GapwKind",
                         "One-center (l, exponent) shells with unnormalized radial factors. Exponents in bohr^-2.")
        .def(nb::init<int, std::vector<std::pair<int, double>>, double, double, double, int>(),
             nb::arg("atomic_number"), nb::arg("shells"), nb::arg("core_charge"), nb::arg("core_exponent"),
             nb::arg("compensation_exponent"), nb::arg("compensation_lmax"))
        .def_ro("atomic_number", &GapwKind::atomic_number)
        .def_ro("shells", &GapwKind::shells)
        .def_ro("core_charge", &GapwKind::core_charge)
        .def_ro("core_exponent", &GapwKind::core_exponent)
        .def_ro("compensation_exponent", &GapwKind::compensation_exponent)
        .def_ro("compensation_lmax", &GapwKind::compensation_lmax);
    nb::class_<GapwCenter>(m, "GapwCenter", "Electronic populations in electrons and local Hartree terms in Ha.")
        .def_ro("hard", &GapwCenter::hard)
        .def_ro("soft", &GapwCenter::soft)
        .def_ro("monopole", &GapwCenter::monopole)
        .def_ro("e_h", &GapwCenter::e_h)
        .def_ro("e_z", &GapwCenter::e_z)
        .def_ro("e_s", &GapwCenter::e_s)
        .def_ro("e_0", &GapwCenter::e_0);
    nb::enum_<GapwTerm>(m, "GapwTerm", "One-center contribution for a frozen projection.")
        .value("hartree", GapwTerm::hartree)
        .value("pbe_xc", GapwTerm::pbe_xc);
    nb::class_<GapwXcCenter>(m, "GapwXcCenter", "Unsigned PBE energies (Ha) and primitive potentials (atomic units).")
        .def_ro("e_h", &GapwXcCenter::e_h)
        .def_ro("e_s", &GapwXcCenter::e_s)
        .def_ro("v_h", &GapwXcCenter::v_h, "Hard symmetric lower triangle in row order.")
        .def_ro("v_s", &GapwXcCenter::v_s, "Soft symmetric lower triangle, subtracted in the variation.");
    nb::class_<Gapw>(m, "GapwAugmentation", "Frozen one-center GAPW Hartree or restricted PBE XC correction.")
        .def(nb::init<std::vector<GapwKind>, int, GapwTerm>(), nb::arg("kinds"), nb::arg("radial_points") = 160,
             nb::arg("term") = GapwTerm::hartree)
        .def_prop_ro("term", &Gapw::term)
        .def_prop_ro("xc_centers", &Gapw::xc_centers, nb::rv_policy::copy,
                     "PBE snapshots in atom order, empty for Hartree.")
        .def_prop_ro("kinds", &Gapw::kinds)
        .def_prop_ro("radial_points", &Gapw::radial_points)
        .def_prop_ro("centers", &Gapw::centers, nb::rv_policy::copy, "Hartree snapshots in atom order, empty for PBE.")
        .def(
            "calc_energy",
            [](Gapw& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = import_gapw(*ref);
                const auto energy = self.calc_energy(work);
                publish_gapw(frame, work);
                return energy;
            },
            nb::arg("frame"),
            "Return the correction in Ha from lower triangular gapw rows (tag, i, j, hard, soft). Publish energy in "
            "Frame units only if absent.");
    bind_kind(m);
    bind_energy_result(m);
    nb::class_<GapwResult, ATV::electronic::EnergyResult>(m, "GapwResult", "Independent restricted GAPW solution.")
        .def_ro("trace_ps", &GapwResult::trace_ps, "Tr(PS) in electrons.")
        .def_ro("electrons_grid", &GapwResult::electrons_grid, "Integrated reconstructed electron density.")
        .def_ro("occupied_ha", &GapwResult::occupied_ha, "Doubly occupied energies in Ha.");
    nb::class_<GapwRks>(m, "GapwRks", "Periodic neutral Gamma-point all-electron PBE with DZVP-ALL for H, C and O.")
        .def(nb::init<double, double, int>(), nb::arg("cutoff_ry") = 900., nb::arg("tol") = 1e-10,
             nb::arg("max_iter") = 100)
        .def_prop_ro("cutoff_ry", &GapwRks::cutoff_ry)
        .def_prop_ro("tol", &GapwRks::tol)
        .def_prop_ro("max_iter", &GapwRks::max_iter)
        .def(
            "build",
            [](GapwRks& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                self.build(ATV::cpu::from_molpy(*ref));
            },
            nb::arg("frame"), "Validate the cell and set the neutral closed-shell composition.")
        .def(
            "calc_energy",
            [](const GapwRks& self, const nb::object& frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = ATV::cpu::from_molpy(*ref);
                GapwResult result;
                {
                    nb::gil_scoped_release release;
                    result = self.calc_energy(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return result;
            },
            nb::arg("frame"),
            "Solve at the current coordinates and cell, returning a GapwResult and publishing energy in Frame units.");
    nb::class_<Summary, ATV::electronic::EnergyResult>(
        m, "GpwResult",
        "Independent SCF or frozen projection snapshot. For GAPW, energy_ha contains only the local correction. "
        "Multi-k eps_k and eps_k_beta are in Ha. f_k "
        "and f_k_beta are empty for fixed occupations.")
        .def_ro("gapw_centers", &Summary::gapw_centers,
                "Frozen populations and Hartree terms in atom order. Empty for PBE XC and GPW.")
        .def_ro("xc_centers", &Summary::xc_centers,
                "Frozen PBE energies and primitive potentials in atom order. Empty for Hartree and GPW.")
        .def_ro("e_disp", &Summary::e_disp, "Dispersion contribution included in energy_ha, in Hartree.")
        .def_ro("xdm_atoms", &Summary::xdm_atoms, "Density-derived moments and populations in Frame order.")
        .def_ro("volume_ratios", &Summary::volume_ratios, "Hirshfeld volume divided by neutral volume.")
        .def(
            "xdm_pair",
            [](const Summary& r, std::size_t i, std::size_t j) { return internal::xdm_pair(r.xdm_atoms, i, j); },
            nb::arg("i"), nb::arg("j"), "XDM coefficients and damping radius for two rows, including the diagonal.")
        .def_ro("vv10_shape", &Summary::vv10_shape, "Fine mesh dimensions (x, y, z), or None without VV10.")
        .def_ro("vv10_density", &Summary::vv10_density,
                "Read-only total valence density in electrons/Bohr³, z fastest, or None without VV10.")
        .def_ro("vv10_potential", &Summary::vv10_potential,
                "Read-only VV10 potential in Ha, z fastest, or None without VV10.")
        .def_ro("mulliken_spin", &Summary::mulliken_spin,
                "Alpha minus beta Mulliken populations in electrons, in atom "
                "order. Empty for RKS.")
        .def_ro("k_frac", &Summary::k_frac)
        .def_ro("k_weights", &Summary::k_weights)
        .def_ro("eps_k", &Summary::eps_k)
        .def_ro("eps_k_beta", &Summary::eps_k_beta)
        .def_ro("f_k", &Summary::f_k)
        .def_ro("f_k_beta", &Summary::f_k_beta)
        .def_ro("fixed_rks_columns", &Summary::fixed_rks_columns,
                "Doubly occupied columns per fixed RKS mesh point. Empty for "
                "Gamma-only, UKS or smeared calculations.");
    nb::enum_<G0W0Exchange>(m, "G0W0Exchange")
        .value("crystal", G0W0Exchange::crystal)
        .value("periodic", G0W0Exchange::periodic);

    nb::class_<G0W0Result>(
        m, "GpwG0W0Result",
        "G0W0 snapshot in reference [k][band] order (alpha for UKS). Zero-based indices, "
        "levels in Hartree and gaps in eV. gap_ev uses the direct row, indirect_gap_ev spans the mesh.")
        .def_ro("k_frac", &G0W0Result::k_frac)
        .def_ro("k_indices", &G0W0Result::k_indices)
        .def_ro("direct_k", &G0W0Result::direct_k)
        .def_ro("qp_energy_k_ha", &G0W0Result::qp_energy_k_ha)
        .def_ro("mf_energy_k_ha", &G0W0Result::mf_energy_k_ha)
        .def_ro("sigma_x_k_ha", &G0W0Result::sigma_x_k_ha)
        .def_ro("vxc_k_ha", &G0W0Result::vxc_k_ha)
        .def_ro("vbm_k", &G0W0Result::vbm_k)
        .def_ro("cbm_k", &G0W0Result::cbm_k)
        .def_ro("vbm_band", &G0W0Result::vbm_band)
        .def_ro("cbm_band", &G0W0Result::cbm_band)
        .def_ro("indirect_gap_ev", &G0W0Result::indirect_gap_ev)
        .def_ro("qp_energy_ha", &G0W0Result::qp_energy_ha)
        .def_ro("mf_energy_ha", &G0W0Result::mf_energy_ha)
        .def_ro("sigma_x_ha", &G0W0Result::sigma_x_ha)
        .def_ro("vxc_ha", &G0W0Result::vxc_ha)
        .def_ro("gap_ev", &G0W0Result::gap_ev)
        .def_ro("mf_gap_ev", &G0W0Result::mf_gap_ev)
        .def_ro("ip_ev", &G0W0Result::ip_ev)
        .def_ro("ea_ev", &G0W0Result::ea_ev)
        .def_ro("n_occ", &G0W0Result::n_occ)
        .def_ro("n_virt", &G0W0Result::n_virt)
        .def_ro("ri", &G0W0Result::ri)
        .def_ro("n_kpts", &G0W0Result::n_kpts)
        .def_ro("converged", &G0W0Result::converged);

    nb::class_<Mp2Result>(m, "GpwMp2Result", "MP2 doubles on KS orbitals. Energies in Hartree per cell.")
        .def_ro("e_corr_os", &Mp2Result::e_corr_os)
        .def_ro("e_corr_ss", &Mp2Result::e_corr_ss)
        .def_ro("e_corr", &Mp2Result::e_corr)
        .def_ro("e_scf", &Mp2Result::e_scf)
        .def_ro("e_total", &Mp2Result::e_total)
        .def_ro("n_occ", &Mp2Result::n_occ)
        .def_ro("n_virt", &Mp2Result::n_virt)
        .def_ro("n_kpts", &Mp2Result::n_kpts)
        .def_ro("ri", &Mp2Result::ri);
    nb::class_<RpaResult>(m, "GpwRpaResult", "Direct RPA snapshot. Energies and roots in Hartree.")
        .def_ro("e_corr", &RpaResult::e_corr)
        .def_ro("e_scf", &RpaResult::e_scf)
        .def_ro("e_total", &RpaResult::e_total)
        .def_ro("tr_A", &RpaResult::tr_A)
        .def_ro("n_occ", &RpaResult::n_occ)
        .def_ro("n_virt", &RpaResult::n_virt)
        .def_ro("ri", &RpaResult::ri)
        .def_ro("n_kpts", &RpaResult::n_kpts)
        .def_ro("omega_ha", &RpaResult::omega_ha);

    bind_method<GpwDft>(m, "GpwDft");
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
    bind_method<ATV::cuda::gpw::GpwDft>(m, "CudaGpwDft");
#endif
    nb::class_<BerryPolarizationResult>(
        m, "GpwBerryPolarizationResult",
        "Owned phases [rad], fractional polarizations and quantum [e], dipole [e Å] and final energy [Ha]. "
        "phase_el is the spin mean. Only p_ion_frac includes unselected axes.")
        .def_ro("phase_alpha", &BerryPolarizationResult::phase_alpha)
        .def_ro("phase_beta", &BerryPolarizationResult::phase_beta)
        .def_ro("phase_el", &BerryPolarizationResult::phase_el)
        .def_ro("quantum", &BerryPolarizationResult::quantum)
        .def_ro("p_el_frac", &BerryPolarizationResult::p_el_frac)
        .def_ro("p_ion_frac", &BerryPolarizationResult::p_ion_frac)
        .def_ro("p_frac", &BerryPolarizationResult::p_frac)
        .def_ro("dipole_e_ang", &BerryPolarizationResult::dipole_e_ang)
        .def_ro("computed", &BerryPolarizationResult::computed)
        .def_ro("scf_converged", &BerryPolarizationResult::scf_converged)
        .def_ro("energy_ha", &BerryPolarizationResult::energy_ha);
    nb::class_<BerryPolarization>(m, "GpwBerryPolarization", "Berry phases of a neutral, insulating orthorhombic cell.")
        .def(nb::init<>())
        .def("set_strings", &BerryPolarization::set_strings, nb::arg("k_perp"), nb::arg("k_string"),
             "Use k_perp squared strings of k_string points each (at least two points).")
        .def_prop_ro("k_perp", &BerryPolarization::k_perp)
        .def_prop_ro("k_string", &BerryPolarization::k_string)
        .def("set_directions", &BerryPolarization::set_directions, nb::arg("directions"),
             "Select at least one of x, y, z.")
        .def_prop_ro("directions", &BerryPolarization::directions)
        .def("string_kpoints", &BerryPolarization::string_kpoints, nb::arg("dir"),
             "Fractional mesh for axis 0, 1 or 2.")
        .def("compute", compute_spectrum<BerryPolarization>, nb::arg("method"), nb::arg("frame"),
             "Call method.build(frame) first. Leaves frame unchanged and method.k_points and last_result "
             "on the last selected direction. Requires converged fixed occupations with a common spin gap.");
    nb::class_<BandsResult>(m, "GpwBandsResult",
                            "Frozen levels in Hartree, ordered by path point "
                            "then band. The beta channel is empty for RKS.")
        .def_ro("kfrac", &BandsResult::kfrac)
        .def_ro("eigenvalues_ha", &BandsResult::eigenvalues_ha)
        .def_ro("eigenvalues_beta_ha", &BandsResult::eigenvalues_beta_ha)
        .def_ro("nspin", &BandsResult::nspin)
        .def_ro("e_vbm_ha", &BandsResult::e_vbm_ha)
        .def_ro("e_cbm_ha", &BandsResult::e_cbm_ha)
        .def_ro("gap_ha", &BandsResult::gap_ha)
        .def_ro("vbm_k", &BandsResult::vbm_k)
        .def_ro("cbm_k", &BandsResult::cbm_k)
        .def_ro("vbm_band", &BandsResult::vbm_band)
        .def_ro("cbm_band", &BandsResult::cbm_band)
        .def_ro("e_fermi_ha", &BandsResult::e_fermi_ha)
        .def_ro("scf_converged", &BandsResult::scf_converged)
        .def_ro("energy_ha", &BandsResult::energy_ha);
    nb::class_<DosResult>(m, "GpwDosResult",
                          "Gaussian density in states per Hartree per cell, "
                          "sampled on energy_ha.")
        .def_ro("energy_ha", &DosResult::energy_ha)
        .def_ro("dos", &DosResult::dos)
        .def_ro("dos_alpha", &DosResult::dos_alpha)
        .def_ro("dos_beta", &DosResult::dos_beta)
        .def_ro("nspin", &DosResult::nspin)
        .def_ro("n_elec_to_vbm", &DosResult::n_elec_to_vbm)
        .def_ro("e_vbm_ha", &DosResult::e_vbm_ha)
        .def_ro("e_cbm_ha", &DosResult::e_cbm_ha)
        .def_ro("gap_ha", &DosResult::gap_ha)
        .def_ro("e_fermi_ha", &DosResult::e_fermi_ha)
        .def_ro("scf_converged", &DosResult::scf_converged)
        .def_ro("scf_energy_ha", &DosResult::scf_energy_ha)
        .def_ro("n_kpts", &DosResult::n_kpts)
        .def_ro("n_bands", &DosResult::n_bands, "Largest retained band count on the mesh.")
        .def_ro("eigenvalues_ha", &DosResult::eigenvalues_ha, "Retained levels [Ha] by spin, k point and band.")
        .def_ro("k_weights", &DosResult::k_weights, "Normalized SCF mesh weights.")
        .def_ro("shell_channels", &DosResult::shell_channels, "Pairs of atomic number and angular momentum.")
        .def_ro("shell_weights", &DosResult::shell_weights, "Unweighted populations by spin, k, band and channel.")
        .def_ro("shell_dos", &DosResult::shell_dos,
                "States per Ha per cell by spin, channel and bin, including spin degeneracy.");
    nb::class_<Bands>(m, "GpwBands", "Frozen bands on a fractional k path.")
        .def(nb::init<>())
        .def("set_n_bands", &Bands::set_n_bands, nb::arg("count"), "Lowest bands reported at each point (default 12).")
        .def_prop_ro("n_bands", &Bands::n_bands)
        .def("set_path", &Bands::set_path, nb::arg("kfrac"),
             "Follow explicit fractional points. A nonfinite coordinate is refused with the zero-based point index.")
        .def_prop_ro("kfrac", &Bands::kfrac, "Fractional path points.")
        .def("set_diamond_path", &Bands::set_diamond_path, nb::arg("n_seg") = 4,
             "Use n_seg samples per segment including both endpoints.")
        .def("compute", compute_spectrum<Bands>, nb::arg("method"), nb::arg("frame"),
             "Run SCF on a built method and return an independent BandsResult in Hartree. "
             "DFT+U freezes the SCF occupations. GrossMulliken uses each path overlap, "
             "NetMulliken requires Gamma UKS without smearing or orbital transformation. "
             "D2, D3, D4, XDM and free-atom TS and MBD shift only energy_ha. "
             "Hirshfeld volumes and nonlocal correlation are unsupported.");
    nb::class_<Dos>(m, "GpwDos", "Gaussian DOS on a k mesh.")
        .def(nb::init<>())
        .def("set_k_points", &Dos::set_k_points, nb::arg("mesh").none(),
             "MonkhorstPack mesh given to the method (default 2x2x2); None keeps the k points of the method.")
        .def_prop_ro("k_points", &Dos::k_points)
        .def("set_n_bands", &Dos::set_n_bands, nb::arg("count").none(),
             "Lowest bands per k point; None (default) takes the full spectrum.")
        .def_prop_ro("n_bands", &Dos::n_bands)
        .def("set_shell_projection", &Dos::set_shell_projection, nb::arg("enabled"),
             "Resolve converged DOS by element and angular momentum with Löwdin weights (default off).")
        .def_prop_ro("shell_projection", &Dos::shell_projection)
        .def("set_broadening", &Dos::set_broadening, nb::arg("sigma_ha"), "Gaussian width [Ha] (default 0.025).")
        .def_prop_ro("sigma_ha", &Dos::sigma_ha)
        .def("set_energy_axis", &Dos::set_energy_axis, nb::arg("n_bins"), nb::arg("window_ha") = nb::none(),
             "Number of bins (default 200) and the window [Ha]; without a window it follows from the levels.")
        .def_prop_ro("n_bins", &Dos::n_bins)
        .def_prop_ro("window_ha", &Dos::window_ha)
        .def("compute", compute_spectrum<Dos>, nb::arg("method"), nb::arg("frame"),
             "Run SCF on a built method and return an independent DosResult.");
    nb::class_<PeriodicWannierResult>(
        m, "GpwPeriodicWannierResult",
        "Owned centers [Å] and spreads [Å²], once per restricted orbital or alpha then beta. "
        "total_spread_initial uses the unrotated bands. energy_ha is the SCF energy [Ha].")
        .def_ro("centers", &PeriodicWannierResult::centers)
        .def_ro("spreads", &PeriodicWannierResult::spreads)
        .def_ro("spin", &PeriodicWannierResult::spin)
        .def_ro("total_spread", &PeriodicWannierResult::total_spread)
        .def_ro("total_spread_initial", &PeriodicWannierResult::total_spread_initial)
        .def_ro("iterations", &PeriodicWannierResult::iterations)
        .def_ro("converged", &PeriodicWannierResult::converged)
        .def_ro("scf_converged", &PeriodicWannierResult::scf_converged)
        .def_ro("energy_ha", &PeriodicWannierResult::energy_ha)
        .def_ro("n_wann", &PeriodicWannierResult::n_wann)
        .def_ro("n_wann_up", &PeriodicWannierResult::n_wann_up)
        .def_ro("n_wann_dn", &PeriodicWannierResult::n_wann_dn);
    nb::class_<PeriodicWannier>(m, "GpwPeriodicWannier",
                                "Localize the occupied bands of a periodic RKS or UKS insulator.")
        .def(nb::init<>())
        .def("set_k_points", &PeriodicWannier::set_k_points, nb::arg("mesh"),
             "Use the full mesh for SCF and localization. Each axis needs at least two points and time_reversal=False.")
        .def_prop_ro("k_points", &PeriodicWannier::k_points)
        .def("set_convergence", &PeriodicWannier::set_convergence, nb::arg("tol"), "Largest gradient allowed [Å²].")
        .def_prop_ro("tol", &PeriodicWannier::tol)
        .def("set_max_iter", &PeriodicWannier::set_max_iter, nb::arg("max_iter"),
             "Limit line searches. Zero evaluates the initial gauge only and reports converged=True.")
        .def_prop_ro("max_iter", &PeriodicWannier::max_iter)
        .def("set_step", &PeriodicWannier::set_step, nb::arg("step"), "First step in units of 1/(4 Σ w_b).")
        .def_prop_ro("step", &PeriodicWannier::step)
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
            nb::arg("alpha_ang").none() = 1.0, nb::arg("centers") = std::vector<std::array<double, 3>>{},
            "Gaussian exponent [Å⁻²] and one center [Å] per occupied band per channel. "
            "Empty centers select the four-site diamond cell. None starts from the bands.")
        .def_prop_ro("projection",
                     [](const PeriodicWannier& self) -> nb::object {
                         if (const auto& p = self.projection())
                             return nb::make_tuple(p->alpha_ang, p->centers);
                         return nb::none();
                     })
        .def("compute", compute_spectrum<PeriodicWannier>, nb::arg("method"), nb::arg("frame"),
             "Run SCF on a built method and localize its isolated occupied bands. Check result.converged.");
    m.def("integrate_gpw_dos_to", &ATV::cpu::electronic::integrate_dos_to, nb::arg("energy_ha"), nb::arg("dos"),
          nb::arg("cutoff_ha"),
          "Integrate finite DOS samples on strictly increasing finite energies "
          "up to cutoff_ha by linear interpolation.");
}
