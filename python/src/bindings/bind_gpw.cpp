/// @file Periodic GPW on a borrowed molpy Frame.
#include "bind_modules.h"
#include "force_array.h"
#include "molpy_frame_bridge.h"
#include "result_array.h"
#include "xc_names.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"

#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
#include "atomiverse/cuda/gpw/gpw.cuh"
#endif

namespace
{
using namespace ATV::cpu::gpw;

// Keep Python results independent of the next solve without copying AO matrices.
struct Summary
{
    double e_total;
    double e_disp;
    bool converged;
    int iters;
    std::vector<double> mulliken_spin;

    decltype(GpwResult::k_frac) k_frac;
    decltype(GpwResult::k_weights) k_weights;
    decltype(GpwResult::eps_k) eps_k;
    decltype(GpwResult::eps_k_beta) eps_k_beta;
    decltype(GpwResult::f_k) f_k;
    decltype(GpwResult::f_k_beta) f_k_beta;
    std::vector<std::size_t> fixed_rks_columns;

    explicit Summary(const GpwResult& r)
        : e_total(r.e_total), e_disp(r.e_disp), converged(r.converged), iters(r.iters), mulliken_spin(r.mulliken_spin),
          k_frac(r.k_frac), k_weights(r.k_weights), eps_k(r.eps_k), eps_k_beta(r.eps_k_beta), f_k(r.f_k),
          f_k_beta(r.f_k_beta), fixed_rks_columns(r.fixed_rks_columns())
    {
    }
};

// A native build infers n_occ only once. Track the species used for that
// inference and invalidate it before every rebuild, including failed ones.
template <class Method>
struct PeriodicGpw
{
    Method solver;
    std::vector<int> species;

    PeriodicGpw(std::vector<Kind> kinds, double cutoff, const std::string& xc, double tol, int max_iter, int depth,
                double eps, double residual, std::optional<ATV::pw::D2> dispersion, std::array<bool, 3> axes,
                std::array<int, 3> mesh = {1, 1, 1}, std::vector<std::array<double, 3>> points = {},
                std::vector<double> weights = {}, int alpha = 0, int beta = 0, double width = 0, int extra = 0,
                double mix = 0.5, bool grid_local = true, bool gamma_centered = false, bool time_reversal = true,
                bool nonperiodic = false, int ngrids = 1, double rel_cutoff = 40., bool mt_wrap_products = false)
        : solver(std::move(kinds), cutoff, xc_from_name(xc), {}, std::move(dispersion))
    {
        require_gpw_xc(solver.xc);
        if (solver.kinds.empty())
            throw std::invalid_argument("Supply at least one Kind");
        std::set<molrs::Element> elements;
        for (const auto& k : solver.kinds)
        {
            if (!elements.insert(k.element).second)
                throw std::invalid_argument("Duplicate Kind for the same atomic number");
        }
        if (!std::isfinite(cutoff) || cutoff <= 0 || !std::isfinite(tol) || tol <= 0 || max_iter <= 0 || depth < 0 ||
            !(eps > 0 && eps < 1))
        {
            throw std::invalid_argument("Require positive finite cutoff_ry, tol and max_iter, "
                                        "diis_depth >= 0 and 0 < eps_default < 1");
        }
        if (!std::isfinite(residual) || residual <= 0)
            throw std::invalid_argument("Require positive finite residual_tol");
        solver.residual_tol = residual;
        solver.stress_axes = axes;
        if constexpr (std::is_same_v<Method, GpwDft>)
        {
            if (std::any_of(mesh.begin(), mesh.end(), [](int n) { return n < 1; }) || points.size() != weights.size() ||
                alpha < 0 || beta < 0 || !std::isfinite(width) || width < 0 || extra < 0 || !(mix > 0 && mix <= 1))
            {
                throw std::invalid_argument("Require positive mesh dimensions, one weight per point, "
                                            "nonnegative occupations, smearing and extra bands, and 0 "
                                            "< "
                                            "mix <= 1");
            }
            if (static_cast<long long>(alpha) + beta > std::numeric_limits<int>::max())
                throw std::invalid_argument("n_alpha + n_beta exceeds the supported electron count");
            std::copy(mesh.begin(), mesh.end(), solver.k_mesh);
            solver.k_gamma_centered = gamma_centered;
            solver.k_time_reversal = time_reversal;
            solver.k_points = std::move(points);
            solver.k_point_weights = std::move(weights);
            solver.n_alpha = alpha;
            solver.n_beta = beta;
            solver.extra_bands = extra;
            solver.mix = mix;
            solver.local_pp_on_grid = grid_local;
            if (ngrids < 1 || !std::isfinite(rel_cutoff) || rel_cutoff <= 0)
                throw std::invalid_argument("Require ngrids >= 1 and positive finite rel_cutoff");
            solver.nonperiodic = nonperiodic;
            solver.mt_wrap_products = mt_wrap_products;
            solver.ngrids = ngrids;
            solver.rel_cutoff = rel_cutoff;
            if (width > 0)
            {
                solver.smearing = ATV::electronic::Smearing::fermi_dirac;
                solver.degauss = width;
            }
        }
        solver.tol = tol;
        solver.max_iter = max_iter;
        solver.diis_depth = depth;
        solver.eps_default = eps;
    }

    [[nodiscard]] ATV::cpu::Frame import_frame(const molrs::FrameRef& ref, bool building = false) const
    {
        auto work = ATV::cpu::from_molpy(ref, "electronic");
        if (!(work.box.volume() > 0) || !std::isfinite(work.box.volume()))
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
auto compute_spectrum(const Spectrum& spectrum, PeriodicGpw<GpwDft>& method, nb::object frame)
{
    auto ref = borrow_molpy_frame(frame);
    auto work = method.import_frame(*ref);
    nb::gil_scoped_release release;
    return spectrum.compute(method.solver, work);
}
template <class Method>
void bind_method(nb::module_& m, const char* name)
{
    using Handle = PeriodicGpw<Method>;
    nb::class_<Handle> method(m, name,
                              std::is_same_v<Method, GpwDft>
                                  ? "GPW with ngrids density grids and rel_cutoff in Ry. For "
                                    "isolated Gamma-only MT set nonperiodic=True and pad every face "
                                    "by at least 15% of the cell edge. Set mt_wrap_products=True to "
                                    "wrap product tails.  cutoff_ry is in Ry, tol in Ha and "
                                    "eps_default is the Gaussian screening threshold. Set "
                                    "k_gamma_centered=True to include Gamma on even mesh axes and "
                                    "k_time_reversal=False to retain the full mesh instead of "
                                    "combining inversion pairs. Explicit k_points and "
                                    "k_point_weights override k_mesh without folding and require "
                                    "k_gamma_centered=False. Set n_alpha and n_beta to the spin "
                                    "electron counts for UKS. At fixed Gamma occupations their sum "
                                    "must equal the neutral valence count. Two zeros infer "
                                    "restricted occupations. Set degauss_ry > 0 for Fermi-Dirac "
                                    "smearing. residual_tol bounds the SCF commutator residual. Set "
                                    "local_pp_on_grid=False for analytic short-range GTH "
                                    "integration. With k-points this selects screened Gaussian "
                                    "products for density and potential integration. dispersion "
                                    "accepts atomiverse.pw.D2 with an inclusive cutoff in Bohr. "
                                    "stress_axes selects x, y and z."
                                  : "Neutral closed-shell periodic Γ GPW with fixed occupations and "
                                    "one "
                                    "density grid. cutoff_ry is in Ry, tol in Ha and eps_default is "
                                    "the "
                                    "Gaussian screening threshold. residual_tol bounds the SCF "
                                    "commutator residual in Ha; tighten it with tol for precise "
                                    "forces. dispersion accepts "
                                    "atomiverse.pw.D2 "
                                    "with an inclusive cutoff in Bohr. stress_axes selects x, y and "
                                    "z.");

    if constexpr (std::is_same_v<Method, GpwDft>)
    {
        method.def(
            "direct_rpa",
            [](Handle& self) -> RpaResult {
                if (self.species.empty())
                    throw std::logic_error("Call build(frame) before direct_rpa");
                nb::gil_scoped_release release;
                return self.solver.direct_rpa();
            },
            "After a converged canonical run(frame) with fixed occupations, "
            "return a GpwRpaResult snapshot. A failed run, including frame "
            "validation, requires a new converged run. "
            "e_total adds correlation to the SCF energy without replacing "
            "exchange.");
        method.def(nb::init<std::vector<Kind>, double, const std::string&, double, int, int, double, double,
                            std::optional<ATV::pw::D2>, std::array<bool, 3>, std::array<int, 3>,
                            std::vector<std::array<double, 3>>, std::vector<double>, int, int, double, int, double,
                            bool, bool, bool, bool, int, double, bool>(),
                   nb::arg("kinds"), nb::arg("cutoff_ry"), nb::arg("xc"), nb::kw_only(), nb::arg("tol") = 1e-8,
                   nb::arg("max_iter") = 100, nb::arg("diis_depth") = 6, nb::arg("eps_default") = 1e-8,
                   nb::arg("residual_tol") = 1e-5, nb::arg("dispersion") = nb::none(),
                   nb::arg("stress_axes") = std::array<bool, 3>{true, true, true},
                   nb::arg("k_mesh") = std::array<int, 3>{1, 1, 1},
                   nb::arg("k_points") = std::vector<std::array<double, 3>>{},
                   nb::arg("k_point_weights") = std::vector<double>{}, nb::arg("n_alpha") = 0, nb::arg("n_beta") = 0,
                   nb::arg("degauss_ry") = 0., nb::arg("extra_bands") = 0, nb::arg("mix") = 0.5,
                   nb::arg("local_pp_on_grid") = true, nb::arg("k_gamma_centered") = false,
                   nb::arg("k_time_reversal") = true, nb::arg("nonperiodic") = false, nb::arg("ngrids") = 1,
                   nb::arg("rel_cutoff") = 40., nb::arg("mt_wrap_products") = false);
    }
    else
    {
        method.def(nb::init<std::vector<Kind>, double, const std::string&, double, int, int, double, double,
                            std::optional<ATV::pw::D2>, std::array<bool, 3>>(),
                   nb::arg("kinds"), nb::arg("cutoff_ry"), nb::arg("xc"), nb::kw_only(), nb::arg("tol") = 1e-8,
                   nb::arg("max_iter") = 100, nb::arg("diis_depth") = 6, nb::arg("eps_default") = 1e-8,
                   nb::arg("residual_tol") = 1e-5, nb::arg("dispersion") = nb::none(),
                   nb::arg("stress_axes") = std::array<bool, 3>{true, true, true});
    }
    method.def_prop_ro("xc", [](const Handle& self) { return xc_name(self.solver.xc); })
        .def_prop_ro(
            "last_result", [](const Handle& self) { return Summary(self.solver.last_result()); },
            "Spectrum and energy snapshot of the most recent SCF.")
        .def(
            "build",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                self.species.clear();
                auto work = self.import_frame(*ref, true);
                const int* z = work.span(ATV::kAtom_atomic_number);
                self.solver.n_occ = 0;
                nb::gil_scoped_release release;
                if constexpr (std::is_same_v<Method, GpwDft>)
                {
                    const auto& m = self.solver;
                    if (m.is_uks() && m.smearing == ATV::electronic::Smearing::none && m.k_points.empty() &&
                        m.k_mesh[0] == 1 && m.k_mesh[1] == 1 && m.k_mesh[2] == 1)
                    {
                        long long electrons = 0;
                        for (const auto& atom : internal::GpwDftAccess::atoms_from_frame(m, work))
                            electrons += static_cast<long long>(atom.z_val);
                        if (static_cast<long long>(m.n_alpha) + m.n_beta != electrons)
                        {
                            throw std::invalid_argument("Set n_alpha + n_beta to the neutral valence "
                                                        "electron count (" +
                                                        std::to_string(electrons) + ")");
                        }
                    }
                }
                self.solver.build(work);
                self.species.assign(z, z + work.nlocal());
            },
            nb::arg("frame"),
            "Validate the orthorhombic cell and infer unset "
            "restricted "
            "occupations. Rebuild if atomic numbers change.")
        .def(
            "calc_energy",
            [](Handle& self, nb::object frame) {
                if constexpr (std::is_same_v<Method, GpwDft>)
                    internal::GpwDftAccess::invalidate_reference(self.solver);
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                {
                    nb::gil_scoped_release release;
                    self.solver.calc_energy(work);
                }
                ATV::cpu::to_molpy(work, *ref);
                return Summary(self.solver.last_result());
            },
            nb::arg("frame"),
            "Return a GpwResult and publish energy in Frame units. Check "
            "converged before using the energy.")
        .def(
            "calc_stress",
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                if constexpr (std::is_same_v<Method, GpwDft>)
                {
                    auto& solver = self.solver;
                    if (solver.is_uks() || !solver.k_points.empty() || solver.k_mesh[0] != 1 || solver.k_mesh[1] != 1 ||
                        solver.k_mesh[2] != 1 || solver.smearing != ATV::electronic::Smearing::none)
                    {
                        throw std::invalid_argument("GPW stress requires fixed-occupation Gamma RKS "
                                                    "with the default k mesh and no explicit k points");
                    }
                }
                std::array<double, 6> sigma{};
                {
                    nb::gil_scoped_release release;
                    sigma = self.solver.calc_stress(work);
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
            [](Handle& self, nb::object frame) {
                auto ref = borrow_molpy_frame(frame);
                auto work = self.import_frame(*ref);
                std::vector<double> flat;
                {
                    nb::gil_scoped_release release;
                    self.solver.calc_forces(work);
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
} // namespace

void bind_gpw(nb::module_& m)
{
    nb::class_<Kind>(m, "Kind", "One species with a named Gaussian basis and GTH potential.")
        .def(
            "__init__",
            [](Kind* self, int atomic_number, const std::string& basis, const std::string& potential) {
                if (atomic_number < 1 || atomic_number > 118)
                    throw std::invalid_argument("atomic_number must be in 1..118");
                auto element = static_cast<molrs::Element>(atomic_number);
                new (self) Kind(element, GaussianBasis(element, basis), GthPotential(element, potential));
            },
            nb::arg("atomic_number"), nb::arg("basis"), nb::arg("potential"))
        .def_prop_ro("atomic_number", [](const Kind& k) { return static_cast<int>(k.element); });
    nb::class_<Summary>(m, "GpwResult",
                        "Independent SCF snapshot. Multi-k eps_k and eps_k_beta are in Ha. f_k "
                        "and f_k_beta are empty for fixed occupations.")
        .def_ro("e_total", &Summary::e_total, "Energy in Hartree, including -TS for Fermi-Dirac smearing.")
        .def_ro("e_disp", &Summary::e_disp, "Dispersion contribution included in e_total, in Hartree.")
        .def_ro("converged", &Summary::converged, "Whether the SCF converged.")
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
                "Gamma-only, UKS or smeared calculations.")
        .def_ro("iters", &Summary::iters, "SCF iteration count.");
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
        .def_ro("n_bands", &DosResult::n_bands);
    nb::class_<Bands>(m, "GpwBands", "Frozen bands on a fractional k path.")
        .def(nb::init<>())
        .def_rw("n_bands", &Bands::n_bands)
        .def_rw("kfrac", &Bands::kfrac,
                "Fractional path points. compute rejects nonfinite coordinates "
                "before SCF and reports the zero-based point index.")
        .def("set_diamond_path", &Bands::set_diamond_path, nb::arg("n_seg") = 4,
             "Use n_seg samples per segment including both endpoints.")
        .def("compute", compute_spectrum<Bands>, nb::arg("method"), nb::arg("frame"),
             "Run SCF on a built method and return an independent BandsResult.");
    nb::class_<Dos>(m, "GpwDos",
                    "Mesh Gaussian DOS. Set use_method_k_list to preserve "
                    "explicit quadrature.")
        .def(nb::init<>())
        .def_rw("k_mesh", &Dos::k_mesh)
        .def_rw("n_bands", &Dos::n_bands)
        .def_rw("sigma_ha", &Dos::sigma_ha)
        .def_rw("n_bins", &Dos::n_bins)
        .def_rw("e_min_ha", &Dos::e_min_ha)
        .def_rw("e_max_ha", &Dos::e_max_ha)
        .def_rw("use_method_k_list", &Dos::use_method_k_list)
        .def("compute", compute_spectrum<Dos>, nb::arg("method"), nb::arg("frame"),
             "Run SCF on a built method and return an independent DosResult.");
    m.def("integrate_gpw_dos_to", &ATV::cpu::electronic::integrate_dos_to, nb::arg("energy_ha"), nb::arg("dos"),
          nb::arg("cutoff_ha"),
          "Integrate finite DOS samples on strictly increasing finite energies "
          "up to cutoff_ha by linear interpolation.");
}
