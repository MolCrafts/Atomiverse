#include "atomiverse/cpu/gpw/bands_dos.h"
#include "gpw_binding.h"
using namespace gpw_binding;
namespace {
template <class Spectrum>
auto compute_spectrum(const Spectrum& spectrum, Handle<GpwDft>& method,
                      nb::object frame) {
    auto ref = borrow_molpy_frame(frame);
    auto work = method.import_frame(*ref);
    nb::gil_scoped_release release;
    return spectrum.compute(method.solver, work);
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
    nb::class_<Summary>(
        m, "GpwResult",
        "Independent SCF snapshot. Multi-k eps_k and eps_k_beta are in Ha. f_k "
        "and f_k_beta are empty for fixed occupations.")
        .def_ro("e_total", &Summary::e_total, "Total energy in Hartree.")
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
    bind_method<GpwDft>(m, "GpwDft");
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
        .def(
            "compute", compute_spectrum<Bands>, nb::arg("method"),
            nb::arg("frame"),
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
        .def("compute", compute_spectrum<Dos>, nb::arg("method"),
             nb::arg("frame"),
             "Run SCF on a built method and return an independent DosResult.");
    m.def("integrate_gpw_dos_to", &integrate_dos_to, nb::arg("energy_ha"),
          nb::arg("dos"), nb::arg("cutoff_ha"),
          "Integrate finite DOS samples on strictly increasing finite energies "
          "up to cutoff_ha by linear interpolation.");
}
