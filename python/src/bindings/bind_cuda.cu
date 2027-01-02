/// @brief Native CUDA Python boundaries; scientific scheduling stays in Drivers.
#include "atomiverse/core/profile.h"
#include "atomiverse/cpu/frame/input_snapshot.h"
#include "atomiverse/cpu/frame/internal/molpy_exchange.h"
#include "atomiverse/cpu/frame/molpy_exchange.h"
#include "atomiverse/cpu/task/launcher_gate.h"
#include "atomiverse/cpu/task/task_spec.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#ifdef ATV_HAS_HF
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
#include "cuda_hf_handle.cuh"
#endif
#if defined(ATV_HAS_KSPACE) && defined(ATV_HAS_NEIGHBOR)
#include "atomiverse/cuda/longrange/lj_pme.cuh"
#include "lj_pme_params.h"
#endif
#if defined(ATV_HAS_MD) || defined(ATV_HAS_MINIMIZER)
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#endif
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#endif
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cuda/potentials/ewald_2d.cuh"
#endif
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_EVALUATE)
#include "atomiverse/cpu/potentials/pair_gaussian_coul.h"
#include "atomiverse/cuda/potentials/gb_obc1.cuh"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"
#include "obc_bindings.h"
#endif
#include "bind_modules.h"
#include "capture_stats.h"
#include "deform_setter.h"
#include "electrode_history.h"
#include "endpoint_energies.h"
#include "frame_guards.h"
#include "molpy_frame_bridge.h"
#include "respa_schedule.h"
#include "units_binding.h"
// The NDDO solvers are one client of the CUDA drivers, not their gate: a
// classical-MD build without ATV_BUILD_SEMIEMPIRICAL still binds _CudaMD.
#ifdef ATV_HAS_SEMIEMPIRICAL
#include "atomiverse/cuda/semiempirical/am1.cuh"
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "atomiverse/cuda/semiempirical/dftb2.cuh"
#include "atomiverse/cuda/semiempirical/gasteiger.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "atomiverse/cuda/semiempirical/internal/gasteiger.cuh"
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "atomiverse/cuda/semiempirical/mndo.cuh"
#include "atomiverse/cuda/semiempirical/pm3.cuh"
#include "atomiverse/cuda/semiempirical/rm1.cuh"
#include "nddo_bindings.h"
#endif
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef ATV_HAS_MD
#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cpu/task/internal/potential_builders.h"
#include "atomiverse/cuda/dynamics/barostat.cuh"
#include "atomiverse/cuda/dynamics/configurational_temperature.cuh"
#include "atomiverse/cuda/dynamics/deform.cuh"
#include "atomiverse/cuda/dynamics/fix_csvr.cuh"
#include "atomiverse/cuda/dynamics/fix_dfield.cuh"
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "atomiverse/cuda/dynamics/fix_spring_self.cuh"
#include "atomiverse/cuda/dynamics/fix_wall_lj.cuh"
#include "atomiverse/cuda/dynamics/gear_pc.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/dynamics/nvt_sllod.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/dynamics/virtual_sites.cuh"
#include "atomiverse/cuda/electrodes/charging_work.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/observe/classical_polarization.cuh"
#include "atomiverse/cuda/observe/electrode_charge.cuh"
#include "atomiverse/cuda/observe/internal/potential_profile.cuh"
#include "atomiverse/cuda/observe/voronoi_volume.h"
#include "atomiverse/cuda/potentials/angle_charmm.cuh"
#include "atomiverse/cuda/potentials/angle_cosine.cuh"
#include "atomiverse/cuda/potentials/angle_cosine_squared.cuh"
#include "atomiverse/cuda/potentials/angle_fourier.cuh"
#include "charging_work.h"
#include "cuda_perturbation.cuh"
#include "dfield.h"
#include "qeq.h"
#include "virtual_sites.h"
#include "voronoi_volume.h"
#ifdef ATV_HAS_CLASS2
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "atomiverse/cpu/potentials/class2/dihedral_class2.h"
#include "atomiverse/cpu/potentials/class2/improper_class2.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "atomiverse/cuda/potentials/class2/angle_class2.cuh"
#include "atomiverse/cuda/potentials/class2/bond_class2.cuh"
#include "atomiverse/cuda/potentials/class2/dihedral_class2.cuh"
#include "atomiverse/cuda/potentials/class2/improper_class2.cuh"
#include "atomiverse/cuda/potentials/class2/pair_lj_class2_coul_long.cuh"
#endif
#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cpu/potentials/pair_mie_cut.h"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_fene.cuh"
#include "atomiverse/cuda/potentials/bond_fene_expand.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "atomiverse/cuda/potentials/improper_harmonic.cuh"
#include "atomiverse/cuda/potentials/internal/harmonic_endpoint_work.cuh"
#include "atomiverse/cuda/potentials/pair_born.cuh"
#include "atomiverse/cuda/potentials/pair_buck.cuh"
#include "atomiverse/cuda/potentials/pair_coul_cut.cuh"
#include "atomiverse/cuda/potentials/pair_coul_soft.cuh"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "atomiverse/cuda/potentials/pair_mie_cut.cuh"
#include "atomiverse/cuda/potentials/pair_morse.cuh"
#include "atomiverse/cuda/potentials/pair_wca.cuh"
#include "atomiverse/cuda/potentials/pair_yukawa.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "atomiverse/cuda/record/pressure_series.cuh"
#include "damped_coulomb_setters.h"
#include "radial_setters.h"
#include "torsion_setters.h"
#ifdef ATV_HAS_IO
#include "atomiverse/cuda/record/mrec_recorder.cuh"
#endif
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cuda/longrange/pme.cuh"
#endif
#endif
#ifdef ATV_HAS_MINIMIZER
#include "atomiverse/cuda/minimize/cell_relax.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "python_cg.h"
#endif

#ifdef ATV_HAS_MD
namespace ATV::python
{
struct FeneExpandBinding
{
    template <class Handle>
    static void install(Handle& self, const cpu::BondFeneExpand& p)
    {
        self.require_configurable();
        cuda::BondFeneExpand bond{p.coeffs_};
        if constexpr (requires { self.driver.set_bond(std::move(bond)); })
        {
            self.driver.set_bond(std::move(bond));
        }
        else
        {
            self.driver.set_evaluator(std::move(bond));
        }
    }
};
// Python CUDA MD mounts only classical fixed-charge terms. Native drivers
// with assigning evaluators use the device column or their FP64 result.
struct ElectrodeBoundary
{
    static void prepare(cuda::ElectrodeChargeObserver& observer, cpu::Frame& frame)
    {
        if constexpr (std::is_same_v<cuda::force_t, float>)
            observer.fixed_input_ = std::as_const(frame).span(kAtom_charge).data();
    }
};
} // namespace ATV::python
#endif
using namespace ATV;
namespace
{
namespace cuda = ATV::cuda;
void require_local_cuda()
{
    if (cpu::task::LauncherGate{}.active())
        throw std::runtime_error("CUDA Python drivers do not support MPI launcher tasks");
}
// NOLINTNEXTLINE(bugprone-exception-escape): a driver bound to a Runtime refuses to move.
struct CudaEvaluateHandle
{
#ifdef ATV_HAS_MD
    double energy_a = 0;
    std::vector<cpu::task::BondHarmonicParams> springs;
    python::SoftTerms soft_terms;
#endif
    cuda::Evaluate driver;
#ifdef ATV_HAS_SEMIEMPIRICAL
    std::vector<cuda::semiempirical::NddoMethod*> nddo;
#endif
    bool charging_work = false;
    bool requires_charge = false;
    bool requires_type = false;
    bool ran = false;
    void require_configurable() const
    {
        if (ran)
        {
            throw std::runtime_error("Evaluate has already run; construct a "
                                     "new driver to change its plan");
        }
    }
    void run(const nb::object& obj)
    {
#ifdef ATV_HAS_MD
        python::SoftRun soft_run(soft_terms);
#endif
        require_local_cuda();
        auto frame = borrow_molpy_frame(obj);
        if (charging_work)
            require_charging_work_inputs(*frame, driver.units().name());
        if (requires_charge && !has_molpy_column(*frame, "atoms", "charge"))
        {
            throw std::runtime_error("Evaluate requires a charge "
                                     "column in frame['atoms']");
        }
        if (requires_type && !has_molpy_column(*frame, "atoms", "type_id"))
            throw std::runtime_error("Evaluator requires type_id in frame['atoms']");
        auto work = cpu::from_molpy_for_run(*frame, driver.units().name());
        {
            nb::gil_scoped_release release;
            driver.run(work);
        }
        cpu::to_molpy(work, *frame);
#ifdef ATV_HAS_MD
        soft_run.success = true;
#endif
        ran = true;
    }
};
struct CudaMinimizeHandle;

enum class RequiredColumns
{
    None,
    Charge,
    ChargeAndType
};

// Keep concrete types at the mount boundary: CUDA output capabilities must
// survive registration (the erased CUDA DriverNode does not expose them).
template <class Handle, class Method, RequiredColumns columns = RequiredColumns::None>
void bind_cuda_evaluator(nb::class_<Handle>& cls)
{
    cls.def(
        "set_evaluator",
        [](Handle& self, Method& method) {
            self.require_configurable();
            if constexpr (std::is_same_v<Handle, CudaMinimizeHandle>)
                self.require_electronic_compatible();
            if constexpr (requires { method.evaluator(); })
            {
                self.driver.set_evaluator_ref(method.evaluator());
            }
            else
            {
                self.driver.set_evaluator_ref(method);
#ifdef ATV_HAS_SEMIEMPIRICAL
                // The setter's keep_alive policy also covers the borrowed result owners.
                if constexpr (std::is_base_of_v<cuda::semiempirical::NddoMethod, Method>)
                    self.nddo.push_back(&method);
#endif
            }
            if constexpr (std::is_same_v<Handle, CudaMinimizeHandle>)
                self.has_electronic = true;
            if constexpr (columns != RequiredColumns::None)
                self.requires_charge = true;
            if constexpr (columns == RequiredColumns::ChargeAndType)
                self.requires_type = true;
        },
        nb::arg("method"), nb::keep_alive<1, 2>());
}
template <class Handle>
void bind_cuda_evaluators([[maybe_unused]] nb::class_<Handle>& cls)
{
    // Python can reject the Frame before the native run starts.
    cls.def("_invalidate_results", []([[maybe_unused]] Handle& self) {
        if constexpr (std::is_same_v<Handle, CudaEvaluateHandle>)
            self.driver.invalidate_results();
#ifdef ATV_HAS_SEMIEMPIRICAL
        for (auto* method : self.nddo)
            method->invalidate_results();
#endif
    });
#ifdef ATV_HAS_HF
    bind_cuda_evaluator<Handle, python::CudaHfHandle<cuda::scf::RHF>>(cls);
    bind_cuda_evaluator<Handle, python::CudaHfHandle<cuda::scf::UHF>>(cls);
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
    bind_cuda_evaluator<Handle, cuda::semiempirical::DFTB0>(cls);
    if constexpr (std::is_same_v<Handle, CudaEvaluateHandle>)
        bind_cuda_evaluator<Handle, cuda::semiempirical::DFTB2>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::GFN1>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::IPEA>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::AM1>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::RM1>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::MNDO>(cls);
    bind_cuda_evaluator<Handle, cuda::semiempirical::PM3>(cls);
#endif
}
#if defined(ATV_HAS_KSPACE) && defined(ATV_HAS_NEIGHBOR)
template <class Handle>
void bind_cuda_lj_pme(nb::class_<Handle>& cls)
{
    cls.def(
        "set_evaluator",
        [](Handle& self, const ATV::python::LJPMEParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(
                cuda::PairLJPME{p.rows, p.cutoff, p.alpha, p.mesh, p.order, p.mix, p.part, p.special});
        },
        nb::arg("evaluator"));
}
#endif
#if defined(ATV_HAS_MD) || defined(ATV_HAS_MINIMIZER)
template <class Handle>
void bind_cuda_lj_cut(nb::class_<Handle>& cls)
{
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::PairLJCutParams& p) {
            self.require_configurable();
            if constexpr (std::is_same_v<Handle, CudaMinimizeHandle>)
                self.require_pair_compatible();
            self.driver.set_evaluator(cpu::task::internal::make_pair_lj_cut<cuda::PairLJCut>(p));
            if constexpr (std::is_same_v<Handle, CudaMinimizeHandle>)
                self.has_pair = true;
        },
        nb::arg("evaluator"));
}
#endif
#ifdef ATV_HAS_MD
template <class Handle>
void bind_cuda_classical(nb::class_<Handle>& cls)
{
    cls.def("set_evaluator", &python::FeneExpandBinding::install<Handle>, nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, cuda::electrodes::ChargingWork& work) {
            self.require_configurable();
            self.driver.set_evaluator_ref(work);
            self.charging_work = self.requires_charge = true;
        },
        nb::arg("component"), nb::keep_alive<1, 2>());
    auto install = [](Handle& self, auto potential) {
        self.require_configurable();
        self.driver.set_evaluator(std::move(potential));
    };
    python::bind_torsions<cuda::DihedralCharmm, cuda::DihedralFourier, cuda::ImproperCvff, cuda::ImproperHarmonic>(
        cls, install);
    python::bind_radial_pairs<cuda::PairWCA, cuda::PairYukawa, cuda::PairBuck, cuda::PairMorse, cuda::PairDpd>(cls,
                                                                                                               install);
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::PairMieCut& pair) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::PairMieCut{pair.coefficients()});
        },
        nb::arg("pair"));
    python::bind_soft_pairs<cuda::PairLJSoft, cuda::PairCoulSoft>(cls, [](Handle& self, auto& pair, bool coulomb) {
        self.require_configurable();
        self.driver.set_evaluator_ref(pair);
        self.requires_charge |= coulomb;
    });
    bind_cuda_lj_cut(cls);
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::PairLJCutCoulLongParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cpu::task::internal::make_pair_lj_cut_coul_long<cuda::PairLJCutCoulLong>(p));
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::PairCoulCutParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cpu::task::internal::make_pair_coul_cut<cuda::PairCoulCut>(p));
            self.requires_charge = true;
        },
        nb::arg("evaluator"));
    auto damped = [&]<class CpuPair, class CudaPair> {
        cls.def(
            "set_evaluator",
            [](Handle& self, const ATV::python::DampedParams<CpuPair>& p) {
                self.require_configurable();
                CudaPair pair(p.alpha, p.cutoff);
                p.configure(pair);
                self.driver.set_evaluator(std::move(pair));
                self.requires_charge = true;
            },
            nb::arg("evaluator"));
    };
    damped.template operator()<cpu::PairCoulDSF, cuda::PairCoulDSF>();
    damped.template operator()<cpu::PairCoulWolf, cuda::PairCoulWolf>();
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::CoulLongParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cpu::task::internal::make_coul_long<cuda::CoulLong>(p));
            self.requires_charge = true;
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::PairBornParams& p) {
            self.require_configurable();
            // `born_table` owns the column-length check of the mirror; the
            // rows, the shift and the tail are those of the CPU style.
            std::vector<cuda::BornTypeCoeff> rows;
            for (const cpu::BornTypeCoeff& c : cpu::task::internal::born_table(p))
                rows.push_back({c.type_i, c.type_j, c.A, c.rho, c.sigma, c.C, c.D});
            auto with_tail = cuda::PairBorn{std::move(rows), p.cutoff};
            with_tail.set_energy_shift(p.energy_shift);
            with_tail.set_tail_correction(p.tail);
            self.driver.set_evaluator(std::move(with_tail));
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::KSpaceEwaldParams& p) {
            self.require_configurable();
            if (p.slab_factor)
                throw nb::value_error("Slab Ewald requires local CPU Evaluate or MD");
            // FFT-free reciprocal half; same alpha as the paired CoulLong.
            self.driver.set_evaluator(cuda::KSpaceEwald{p.alpha, p.accuracy});
        },
        nb::arg("evaluator"));
#ifdef ATV_HAS_KSPACE
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::KSpacePmeParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::KSpacePME{p.alpha, p.grid_spacing, p.order});
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::KSpacePppmParams& p) {
            self.require_configurable();
            if (p.charge_threshold)
                throw nb::value_error("KSpacePPPM: charge_threshold requires CPU execution");
            if (p.staggered)
                throw nb::value_error("Staggered PPPM requires local CPU execution");
            // ik differentiation, factors 2/3/5. Same alpha as CoulLong.
            if (p.mesh[0] > 0)
            {
                self.driver.set_evaluator(cuda::KSpacePPPM{p.alpha, p.mesh, p.order});
            }
            else
            {
                self.driver.set_evaluator(cuda::KSpacePPPM{p.alpha, p.grid_spacing, p.order});
            }
        },
        nb::arg("evaluator"));
#endif
#ifdef ATV_HAS_CLASS2
    // PCFF / class2: the CPU objects (what atomiverse.forcefield.compile
    // returns) carry the coefficient rows; the device twin is built from
    // the same rows.
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::BondClass2& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::BondClass2{p.rows()});
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::AngleClass2& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleClass2{p.rows()});
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::DihedralClass2& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::DihedralClass2{p.rows()});
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::ImproperClass2& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::ImproperClass2{p.rows()});
        },
        nb::arg("evaluator"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::PairLJClass2CoulLong& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::PairLJClass2CoulLong{p.rows(), p.alpha(), p.coulomb_cutoff(),
                                                                 p.lj_weights(), p.coul_weights(), p.tail()});
        },
        nb::arg("evaluator"));
#endif
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::FixEfieldParams& p) {
            self.require_configurable();
            // Force phase, like the CPU categorical path. F = q E qe2f in
            // the run's force unit, E in the style's field unit (V/A for
            // real and metal); energy -sum q qe2f E.r^u, no virial.
            self.driver.set_evaluator(cuda::md::FixEfield{p.Ex, p.Ey, p.Ez});
        },
        nb::arg("evaluator"));
}
#endif
#ifdef ATV_HAS_NEIGHBOR
template <class Handle>
void bind_cuda_neighbor(nb::class_<Handle>& cls)
{
    cls.def(
        "set_neighbor",
        [](Handle& self, const cpu::task::NeighborListParams& p) {
            self.require_configurable();
            cuda::NeighborList list{p.cutoff, p.skin};
            // Evaluate rebuilds once per pass. There is no later step to
            // reuse a conditional skin graph before teardown.
            if constexpr (std::is_same_v<Handle, CudaEvaluateHandle>)
                list.set_rebuild_on_request(true);
            self.driver.set_neighbor(std::move(list));
        },
        nb::arg("neighbor"));
}
#endif
#ifdef ATV_HAS_MD
/// @brief `DihedralMultiHarmonicParams::Cn` (one sequence per type, k-th
///        entry multiplying cos^k φ) as the CUDA kernel's five-coefficient rows
///        (C1..C5 ↔ cos^0..4). Shorter rows are zero-padded; a cos^5 or higher
///        term has no CUDA kernel and is refused.
/// @throws std::invalid_argument for a row longer than five.
std::vector<std::array<double, 5>> cuda_multi_harmonic_rows(const cpu::task::DihedralMultiHarmonicParams& p)
{
    std::vector<std::array<double, 5>> rows(p.Cn.size());
    for (std::size_t t = 0; t < p.Cn.size(); ++t)
    {
        if (p.Cn[t].size() > 5)
        {
            throw std::invalid_argument("CUDA DihedralMultiHarmonic: dihedral type " + std::to_string(t) + " has " +
                                        std::to_string(p.Cn[t].size()) +
                                        " coefficients; the CUDA kernel takes cos^0..cos^4 (five)");
        }
        rows[t].fill(0.0);
        for (std::size_t k = 0; k < p.Cn[t].size(); ++k)
            rows[t][k] = p.Cn[t][k];
    }
    return rows;
}
#endif
#ifdef ATV_HAS_MD
struct CudaMdHandle
{
    using Spring = cuda::md::FixSpringSelf;
    inline static std::set<Spring*> attached_springs;
    std::vector<Spring*> springs;
    CudaMdHandle() = default;
    ~CudaMdHandle()
    {
        for (auto* spring : springs)
            attached_springs.erase(spring);
    }
    CudaMdHandle(const CudaMdHandle&) = delete;
    CudaMdHandle& operator=(const CudaMdHandle&) = delete;
    // Native MD retains a pointer to its host boundary across chunks. Preserve
    // that Frame address and its Python owner until after the driver dies.
    // Langevin and the MTK NPT integrator are declared before the driver so
    // the driver releases its borrow first; both are kept to set the
    // temperature-ramp span from the first run's step budget.
    nb::object frame_owner;
    std::unique_ptr<cpu::Frame> work;
    cpu::FrameInputSnapshot written_back; ///< the molpy.Frame as run() left it
    bool written_back_valid = false;      ///< only when its units differ
    std::optional<cuda::md::FixLangevin> langevin;
    std::optional<cuda::md::NoseHooverNH> npt;
#ifdef ATV_HAS_IO
    // Borrowed by the driver (declared before it, so it outlives the
    // borrow) so run() can flush it: after run() returns the store holds
    // every frame so far, as on the CPU driver.
    std::vector<std::unique_ptr<cuda::MrecRecorder>> mrec;
#endif
    bool span_fixed = false; ///< `set_run_span` chose the ramp span
    python::SoftTerms soft_terms;
    std::optional<cuda::md::VirtualSites> sites;
    using Profile = cuda::md::internal::PotentialProfile;
    std::vector<std::unique_ptr<Profile>> profiles;
    cuda::md::MD driver;
#ifdef ATV_HAS_SEMIEMPIRICAL
    std::vector<cuda::semiempirical::NddoMethod*> nddo;
#endif
    python::ElectrodeAttachments<cuda::ElectrodeChargeObserver> charges;
    bool charging_work = false;
    bool requires_charge = false;
    bool ran = false;
    void require_configurable() const
    {
        if (ran)
        {
            throw std::runtime_error("MD has already run; construct a new "
                                     "driver to change its plan");
        }
    }
    void run(const nb::object& obj, BigInt steps)
    {
        python::SoftRun soft_run(soft_terms);
        require_local_cuda();
        if (steps < 0)
            throw std::invalid_argument("MD step budget must be nonnegative");
        auto frame = borrow_molpy_frame(obj);
        if (charging_work)
            require_charging_work_inputs(*frame, driver.units().name());
        if (!charges.observers.empty())
        {
            if (!has_molpy_column(*frame, "atoms", "type_id"))
            {
                throw std::runtime_error("ElectrodeChargeObserver requires atoms.type_id. Add a "
                                         "UInt column of atom types before run().");
            }
            if (!has_molpy_column(*frame, "atoms", "charge"))
            {
                throw std::runtime_error("ElectrodeChargeObserver requires atoms.charge. Add "
                                         "charges in the Frame's source units before run(), "
                                         "including explicit zeros.");
            }
        }
        else if (requires_charge && !has_molpy_column(*frame, "atoms", "charge"))
        {
            throw std::runtime_error("MD requires a charge column in frame['atoms']");
        }
        auto incoming = cpu::from_molpy_for_run(*frame, driver.units().name());
        if (!profiles.empty())
            Profile::validate_box(incoming);
        // The same molpy.Frame continues its trajectory; another one is an
        // independent simulation (cuda::md::MD::run on another host frame
        // tears the previous run down), as on the CPU driver. The previous
        // boundary frame stays alive until the new run has started.
        std::unique_ptr<cpu::Frame> fresh;
        if (!work || !frame_owner.is(obj))
        {
            fresh = std::make_unique<cpu::Frame>(std::move(incoming));
            // A caller that set the cool window keeps it; otherwise the run
            // that starts a trajectory owns the ramp, and a later chunk
            // continues that window instead of collapsing onto T_stop.
            if (!span_fixed)
            {
                if (langevin)
                    langevin->set_run_span(0, static_cast<std::int64_t>(steps));
                if (npt)
                    npt->set_run_span(0, static_cast<std::int64_t>(steps));
            }
        }
        else
        {
            // Update the existing boundary object; native MD detects host
            // input edits and invalidates device/force/electronic state. A
            // unit round trip (run → source → run) is not bitwise, so a Frame
            // in other units counts as edited only against what the previous
            // run wrote back.
            if (!written_back_valid ||
                written_back.changes(incoming, cpu::FrameInputSnapshot::state_input) != InputChange::None)
                *work = std::move(incoming);
        }
        cpu::Frame& target = fresh ? *fresh : *work;
        for (auto* observer : charges.observers)
            observer->prepare(steps, !fresh);
        if (!charges.observers.empty())
            python::ElectrodeBoundary::prepare(*charges.observers.front(), target);
        {
            nb::gil_scoped_release release;
#ifdef ATV_HAS_IO
            // After the run (retrieve synchronized and drained): committing
            // here is outside the step loop. A run that failed (e.g. its
            // recorder's writer failed) still commits what landed before
            // the error propagates; the original error wins.
            std::exception_ptr failed;
            try
            {
                driver.run(target, steps);
            }
            catch (...)
            {
                failed = std::current_exception();
            }
            for (auto& rec : mrec)
            {
                if (!failed)
                {
                    rec->flush();
                    continue;
                }
                try
                {
                    rec->flush();
                }
                catch (...) // NOLINT(bugprone-empty-catch): the first failure is the one to report
                {
                }
            }
            if (failed)
                std::rethrow_exception(failed);
#else
            driver.run(target, steps);
#endif
        }
        if (fresh)
        {
            work = std::move(fresh);
            frame_owner = obj;
        }
        if (steps > 0)
        {
            for (const auto& profile : profiles)
                profile->publish(*work);
        }
        if (steps && !charges.observers.empty())
        {
            const auto& totals = charges.observers.back()->total_charges();
            MetaF64x3 prefix{};
            std::copy_n(totals.begin(), std::min(totals.size(), std::size_t{3}), prefix.begin());
            if (work->meta.contains(kElectrodeCharge.key))
            {
                work->meta.get(kElectrodeCharge) = prefix;
            }
            else
            {
                work->meta.insert(kElectrodeCharge, prefix);
            }
        }
        cpu::to_molpy(*work, *frame);
        const auto returned = cpu::from_molpy(*frame);
        written_back_valid = units::frame_profile(returned) != driver.units().name();
        if (written_back_valid)
        {
            written_back.capture(cpu::from_molpy_for_run(*frame, driver.units().name()),
                                 cpu::FrameInputSnapshot::state_input);
        }
        soft_run.success = true;
        ran = true;
    }
};
#endif
#ifdef ATV_HAS_MD
/// The live CUDA components of thermostatted NEMD a driver borrows, with the
/// constructor arguments and read-only properties of the CPU `GearPC` and
/// `ConfigurationalTemperature`. Their state reaches the host when run()
/// returns (the step loop never synchronizes the device).
void bind_cuda_nemd(nb::module_& m)
{
    using Gear = cuda::md::GearPC;
    nb::class_<Gear, cuda::Component>(m, "_CudaGearPC",
                                      "CUDA twin of GearPC: fifth-order Gear predictor-corrector with the "
                                      "Gauss or configurational thermostat inside the step. The history "
                                      "and the thermostat sums stay on the device; zero constrained kinetic "
                                      "energy in a Gaussian thermostat "
                                      "freezes the state at the failing step and is raised when run() "
                                      "returns.")
        .def(nb::init<double>(), nb::arg("dt"), "Adiabatic, timestep dt [time].")
        .def(nb::init<double, cpu::md::GaussThermostat>(), nb::arg("dt"), nb::arg("thermostat"),
             "Timestep dt [time] with a Gauss thermostat.")
        .def(nb::init<double, cpu::md::ConfigurationalThermostat>(), nb::arg("dt"), nb::arg("thermostat"),
             "Timestep dt [time] with the configurational thermostat.")
        .def_prop_ro("dt", &Gear::timestep, "Timestep [time].")
        .def_prop_ro("constraint_drift", &Gear::constraint_drift,
                     "Relative constrained kinetic energy |K/K0 - 1| the "
                     "last Gauss projection of the run removed.")
        .def_prop_ro("gauss_multiplier", &Gear::gauss_multiplier, "Gauss multiplier alpha [1/time] at the last step.")
        .def_prop_ro("xi", &Gear::xi,
                     "Configurational thermostat variable xi "
                     "[length^2/(energy time)].")
        .def_prop_ro("configurational_temperature", &Gear::configurational_temperature,
                     "T_C1 [temperature] at the last predicted state "
                     "(configurational thermostat only).");

    using Charge = cuda::ElectrodeChargeObserver;
    nb::class_<Charge, cuda::Component>(m, "_CudaElectrodeChargeObserver",
                                        "Local end-of-step charge sums in "
                                        "driver units, published on retrieval.")
        .def(nb::init<std::vector<int>, BigInt>(), nb::arg("electrode_types"), nb::arg("capture_every") = 0)
        .def_prop_ro("sample_steps", &Charge::sample_steps, "Snapshot of zero-based sampled MD steps.")
        .def_prop_ro("sample_charges", &python::electrode_samples<Charge>,
                     "Charge snapshots in run units, indexed by sample then electrode.")
        .def_prop_ro("n_electrodes", &Charge::n_electrodes)
        .def_prop_ro("total_charges", &Charge::total_charges)
        .def("electrode_type", &Charge::electrode_type, nb::arg("e"))
        .def("total_charge", &Charge::total_charge, nb::arg("e"));
    using Polarization = cuda::md::ClassicalPolarization;
    nb::class_<Polarization, cuda::Component>(m, "_CudaClassicalPolarization",
                                              "Sample the unwrapped dipole and polarization at the end of each step.")
        .def(nb::init<>())
        .def_prop_ro("dipole", &Polarization::dipole)
        .def_prop_ro("polarization", &Polarization::P)
        .def_prop_ro("px", &Polarization::Px)
        .def_prop_ro("py", &Polarization::Py)
        .def_prop_ro("pz", &Polarization::Pz);

    using Observer = cuda::ConfigurationalTemperature;
    nb::class_<Observer, cuda::Component>(m, "_CudaConfigurationalTemperature",
                                          "CUDA twin of ConfigurationalTemperature: k_B T_C1 = N / D at "
                                          "post_force every `every` steps, sums accumulated on the device and "
                                          "read back when run() returns. Every force term must supply its "
                                          "curvature (PairBorn, CoulLong, KSpaceEwald) or be an applied "
                                          "FixEfield.")
        .def(nb::init<int>(), nb::arg("every") = 1, "Evaluate every `every` steps (>= 1).")
        .def_prop_ro(
            "temperature", [](const Observer& o) { return o.last().temperature; },
            "T_C1 [temperature] of the last evaluation.")
        .def_prop_ro(
            "force_sq", [](const Observer& o) { return o.last().force_sq; },
            "N = sum |F|^2 [force^2] of the last evaluation.")
        .def_prop_ro(
            "laplacian", [](const Observer& o) { return o.last().laplacian; },
            "D = sum lap U [energy/length^2] of the last evaluation.")
        .def_prop_ro(
            "samples", [](const Observer& o) { return o.samples(); },
            "Evaluations averaged since the last run() began.")
        .def_prop_ro(
            "mean_temperature", [](const Observer& o) { return o.mean().temperature; },
            "T_CONF = <N>/(k_B <D>) [temperature] over the last run().")
        .def_prop_ro(
            "mean_force_sq", [](const Observer& o) { return o.mean().force_sq; }, "<N> [force^2] over the last run().")
        .def_prop_ro(
            "mean_laplacian", [](const Observer& o) { return o.mean().laplacian; },
            "<D> [energy/length^2] over the last run().");
}
#endif
#ifdef ATV_HAS_MINIMIZER
// NOLINTNEXTLINE(bugprone-exception-escape): a driver bound to a Runtime refuses to move.
struct CudaMinimizeHandle
{
    cuda::minimizer::Minimize driver;
#ifdef ATV_HAS_SEMIEMPIRICAL
    std::vector<cuda::semiempirical::NddoMethod*> nddo;
#endif
    enum class Plan
    {
        Unset,
        Steepest,
        Harmonic,
        Searching ///< LBFGS, or CG with its line search.
    };
    Plan plan = Plan::Unset;
    bool has_pair = false;
    bool has_electronic = false;

    void require_pair_compatible() const
    {
        if (plan == Plan::Harmonic || plan == Plan::Steepest || has_electronic)
            throw nb::value_error("CUDA Minimize requires LBFGS or CG with its line search for PairLJCut");
    }
    void require_electronic_compatible() const
    {
        require_compatible(plan == Plan::Harmonic || plan == Plan::Searching || has_pair);
    }
    void require_no_pair() const
    {
        if (has_pair)
            throw nb::value_error("CUDA Minimize requires LBFGS or CG with its line search for PairLJCut");
    }

    // Nested electronic forces cannot predicate work after device convergence.
    static void require_compatible(bool conflict)
    {
        if (conflict)
        {
            throw nb::value_error("CUDA FIRE and fixed-step CG require harmonic "
                                  "bonds only, as do AnisotropicCellRelax and "
                                  "JointIsotropicRelax. LBFGS and CG "
                                  "require classical forces. Use "
                                  "SteepestDescent for electronic evaluators.");
        }
    }
    bool ran = false;
    void require_configurable() const
    {
        if (ran)
        {
            throw std::runtime_error("Minimize has already run; construct a "
                                     "new driver to change its plan");
        }
    }
    cpu::task::TaskResult run(const nb::object& obj, BigInt steps)
    {
        require_local_cuda();
        auto frame = borrow_molpy_frame(obj);
        // Harmonic-only plans use bonds, which never read 1-2,
        // 1-3 or 1-4 exclusion shells.
        using cpu::internal::SpecialList;
        auto work = cpu::internal::materialize(*frame, cpu::internal::EmptyHost::reject, {}, driver.units().name(), {},
                                               plan == Plan::Steepest ? cpu::internal::FixedAtoms::import_mask
                                                                      : cpu::internal::FixedAtoms::reject,
                                               has_pair || has_electronic ? SpecialList::build : SpecialList::omit);
        BigInt iterations = 0;
        {
            nb::gil_scoped_release release;
            iterations = driver.run(work, steps);
        }
        cpu::to_molpy(work, *frame);
        ran = true;
        return {iterations, driver.converged(), driver.stop_reason()};
    }
};
#endif
} // namespace

void bind_cuda(nb::module_& m)
{
    namespace cuda = ATV::cuda;
    m.attr("_cuda_precision") = cuda::kPrecisionMode == cuda::PrecisionMode::Double  ? "double"
                                : cuda::kPrecisionMode == cuda::PrecisionMode::Mixed ? "mixed"
                                                                                     : "single";
    nb::class_<cuda::Component>(m, "_CudaComponent");
#ifdef ATV_HAS_SEMIEMPIRICAL
    m.def("_cuda_gasteiger", &cuda::semiempirical::internal::equalize);
    bind_nddo_method<cuda::semiempirical::AM1>(m, "_CudaAM1", "cuda");
    nb::class_<cuda::semiempirical::DFTB0, cuda::Component> dftb0(m, "_CudaDFTB0");
    dftb0.def(nb::init<>()).def_prop_ro("device", [](const cuda::semiempirical::DFTB0&) { return "cuda"; });
    dftb0.def_prop_ro("neighbor_cutoff", &cuda::semiempirical::DFTB0::neighbor_cutoff, "Minimum list cutoff in Å.");
    bind_entries(dftb0);
    bind_last_results(dftb0);
    bind_nddo_method<cuda::semiempirical::RM1>(m, "_CudaRM1", "cuda");
    bind_nddo_method<cuda::semiempirical::MNDO>(m, "_CudaMNDO", "cuda");
    bind_nddo_method<cuda::semiempirical::PM3>(m, "_CudaPM3", "cuda");
#endif
    nb::class_<CudaEvaluateHandle> eval(m, "_CudaEvaluate");
#ifdef ATV_HAS_MD
    ATV::python::bind_voronoi_volume<cuda::VoronoiVolume>(m, "_CudaVoronoiVolume");
    ATV::python::bind_charging_work<cuda::electrodes::ChargingWork>(m, "_CudaChargingWork", "cuda");
    ATV::python::bind_endpoint_energies<cuda::internal::HarmonicEndpointWork>(m, eval, "_HarmonicEndpointWork");
#endif
    ATV::python::bind_units(
        eval, [](CudaEvaluateHandle& h) -> cuda::Evaluate& { return h.driver; },
        [](const CudaEvaluateHandle& h, const char*) { h.require_configurable(); });
    eval.def(nb::init<>())
        .def("build", [](CudaEvaluateHandle& self) { self.driver.build(); })
        .def("run", &CudaEvaluateHandle::run, nb::arg("frame"));
    bind_cuda_evaluators(eval);
#ifdef ATV_HAS_NEIGHBOR
    bind_cuda_neighbor(eval);
#ifdef ATV_HAS_KSPACE
    bind_cuda_lj_pme(eval);
#endif
#endif
#ifdef ATV_HAS_POTENTIALS
    nb::class_<cuda::Ewald2D>(m, "_CudaEwald2D", "Complete open-z Coulomb term for a neutral slab.")
        .def(nb::init<double, double, double>(), nb::arg("alpha"), nb::arg("cutoff"), nb::arg("accuracy") = 1e-16)
        .def_prop_ro("device", [](const cuda::Ewald2D&) { return "cuda"; });
    bind_cuda_evaluator<CudaEvaluateHandle, cuda::Ewald2D, RequiredColumns::Charge>(eval);
#endif
#if defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_EVALUATE)
    eval.def("set_evaluator", [](CudaEvaluateHandle& self, const cpu::PairGaussianCoul& term) {
        self.require_configurable();
        self.driver.set_evaluator(cuda::PairGaussianCoul{term.pair_cutoff(), term.eta_by_type(), term.include_self()});
        self.requires_charge = self.requires_type = true;
    });
    auto first = nb::class_<cuda::GbObc1>(m, "_CudaGbObc1",
                                          "Zero-salt OBC-I with ACE for CUDA Evaluate. "
                                          "Excludes the cutoff boundary.");
    auto second = nb::class_<cuda::GbObc2>(m, "_CudaGbObc2",
                                           "OBC-II with ACE for CUDA Evaluate. Include "
                                           "the cutoff boundary with a positive skin.");
    first.attr("Mode") = m.attr("GbObc2").attr("Mode");
    second.attr("Mode") = first.attr("Mode");
    first.attr("device") = "cuda";
    second.attr("device") = "cuda";
    python::bind_obc(first, python::obc1_gamma);
    python::bind_obc(second, python::obc2_gamma);
    bind_cuda_evaluator<CudaEvaluateHandle, cuda::GbObc1, RequiredColumns::ChargeAndType>(eval);
    bind_cuda_evaluator<CudaEvaluateHandle, cuda::GbObc2, RequiredColumns::ChargeAndType>(eval);
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
    bind_cuda_evaluator<CudaEvaluateHandle, cuda::semiempirical::GFN0>(eval);
    eval.def("set_gasteiger", [](CudaEvaluateHandle& self) {
        self.require_configurable();
        self.driver.set_evaluator(cuda::semiempirical::GasteigerCharges{});
    });
    // A separate GAS pass only consumes a typed graph. Avoid materializing
    // the dynamics backend (streams, fault events and atom/force buffers).
    eval.def("run_gasteiger", [](CudaEvaluateHandle& self, const std::vector<std::string>& labels,
                                 const std::vector<std::size_t>& first, const std::vector<std::size_t>& second) {
        require_local_cuda();
        auto charges = cuda::semiempirical::internal::equalize(labels, first, second);
        self.ran = true;
        return charges;
    });
#endif
#ifdef ATV_HAS_MD
    bind_cuda_classical(eval);
    eval.def("_separate_endpoints",
             [](CudaEvaluateHandle& self) {
                 self.require_configurable();
                 // Equal-order operations execute in registration order between A and B.
                 auto slot = self.driver.on(ATV::evaluate::Phase::evaluate);
                 slot.add(python::CudaEndpointEnergy{self.energy_a}, 0);
                 slot.add(cuda::ZeroForces{}, 0);
                 slot.add(cuda::ZeroEnergy{}, 0);
                 slot.add(cuda::ZeroStress{}, 0);
             })
        .def_ro("_energy_a", &CudaEvaluateHandle::energy_a);
    // Evaluate has no bond/angle slot. The force phase is set_evaluator.
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::task::BondFeneParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::BondFene{p.K, p.R0});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::AngleCharmm& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleCharmm{p.K(), p.theta0(), p.Kub(), p.r0()});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::AngleCosineSquared& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleCosineSquared{p.K(), p.theta0()});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::task::AngleHarmonicParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleHarmonic{p.K, p.theta0});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::AngleFourier& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleFourier{p.rows()});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::task::AngleCosineParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::AngleCosine{p.K});
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::task::BondHarmonicParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::BondHarmonic{p.K, p.r0});
            self.springs.push_back(p);
        },
        nb::arg("evaluator"));
    eval.def(
        "set_evaluator",
        [](CudaEvaluateHandle& self, const cpu::task::DihedralMultiHarmonicParams& p) {
            self.require_configurable();
            self.driver.set_evaluator(cuda::DihedralMultiHarmonic{cuda_multi_harmonic_rows(p)});
        },
        nb::arg("evaluator"));
    bind_cuda_nemd(m);
    ATV::python::bind_dfield<cuda::md::FixDfield>(m, "_CudaFixDfield", "cuda");
    ATV::python::bind_qeq<cuda::md::QEq>(m, "_CudaQEq");
    nb::class_<CudaMdHandle> md(m, "_CudaMD");
    using Spring = CudaMdHandle::Spring;
    nb::class_<Spring>(m, "_CudaFixSpringSelf", "Harmonic restraints to initial unwrapped positions.")
        .def(nb::init<double, std::string, std::optional<int>>(), nb::arg("K"), nb::arg("direction") = "xyz",
             nb::arg("type_id") = nb::none())
        .def_prop_ro("device", [](const Spring&) { return "cuda"; })
        .def_prop_ro("last_energy", &Spring::last_energy);
    md.def(
        "set_evaluator",
        [](CudaMdHandle& self, Spring& spring) {
            self.require_configurable();
            if (CudaMdHandle::attached_springs.contains(&spring))
                throw nb::value_error("FixSpringSelf already attached to MD");
            self.driver.set_evaluator_ref(spring);
            self.springs.push_back(&spring);
            CudaMdHandle::attached_springs.insert(&spring);
        },
        nb::arg("component"), nb::keep_alive<1, 2>());
    md.attr("_integration_epsilon") = std::numeric_limits<cuda::mixed_t>::epsilon();
    md.attr("_force_epsilon") = std::numeric_limits<cuda::force_t>::epsilon();
    using Sites = cuda::md::VirtualSites;
    ATV::python::bind_virtual_sites<Sites>(m, "_CudaVirtualSites");
    md.def(
        "set_observer",
        [](CudaMdHandle& self, const Sites& table) {
            self.require_configurable();
            if (self.sites)
                throw nb::value_error("Register only one table of virtual sites");
            auto& snapshot = self.sites.emplace(table);
            self.driver.set_observer(Sites::Place{snapshot});
            self.driver.set_observer(Sites::Redistribute{snapshot});
        },
        nb::arg("comp"));
    auto bind_wall = [&]<class Wall>(const char* name) {
        nb::class_<Wall>(m, name, "Fixed planar LJ wall in run units.")
            .def(nb::init<int, int, double, double, double, double>(), nb::arg("axis"), nb::arg("side"),
                 nb::arg("wall_pos"), nb::arg("epsilon"), nb::arg("sigma"), nb::arg("cutoff"))
            .def_prop_ro("device", [](const Wall&) { return "cuda"; })
            .def_prop_ro("last_reaction", &Wall::last_reaction, "Signed force on the wall along its axis.");
        md.def(
            "set_observer",
            [](CudaMdHandle& self, Wall& face) {
                self.require_configurable();
                self.driver.set_observer_ref(face);
            },
            nb::arg("comp"), nb::keep_alive<1, 2>());
    };
    bind_wall.operator()<cuda::md::FixWallLJ93>("_CudaFixWallLJ93");
    bind_wall.operator()<cuda::md::FixWallLJ126>("_CudaFixWallLJ126");

    struct PostForce
    {
        CudaMdHandle* handle;
    };
    md.def(
        "on",
        [](CudaMdHandle& self, ATV::md::Phase phase) {
            self.require_configurable();
            if (phase != ATV::md::Phase::post_force)
                throw nb::value_error("CUDA MD.on supports only post_force for FixEfield");
            return PostForce{&self};
        },
        nb::arg("phase"), nb::keep_alive<0, 1>());
    using Field = cuda::md::FixEfield;
    nb::class_<PostForce>(m, "_CudaPostForce")
        .def(
            "add_efield",
            [](PostForce& self, const cpu::task::FixEfieldParams& p, int order) {
                self.handle->require_configurable();
                self.handle->driver.on(ATV::md::Phase::post_force).add(Field{p.Ex, p.Ey, p.Ez}, order);
                self.handle->requires_charge = true;
            },
            nb::arg("comp"), nb::arg("order") = Field{0, 0, 0}.default_bindings().front().order);
    md.def(
        "set_evaluator",
        [](CudaMdHandle& self, cuda::md::FixDfield& field) {
            self.require_configurable();
            self.driver.set_evaluator_ref(field);
            self.requires_charge = true;
        },
        nb::arg("component"), nb::keep_alive<1, 2>());
    ATV::python::bind_units(
        md, [](CudaMdHandle& h) -> cuda::md::MD& { return h.driver; },
        [](const CudaMdHandle& h, const char*) { h.require_configurable(); });
    md.def(nb::init<>())
        .def("build", [](CudaMdHandle& self) { self.driver.build(); })
        .def(
            "enable_profiling",
            [](CudaMdHandle& self, const std::string& level) {
                self.driver.enable_profiling(ATV::parse_profile_level(level));
            },
            nb::arg("level"),
            "Select what run() records into the driver's profile: 'off' (the "
            "CUDA default), 'components' (CUDA-event interval per component "
            "launch; CUDA graphs stay off while profiling), 'scopes' or "
            "'trace'. Clears the samples recorded so far. Raises ValueError "
            "on another name.")
        .def(
            "profile_json", [](const CudaMdHandle& self) { return self.driver.profile().json(); },
            "The driver's profile as atomiverse.profile/1 JSON.")
        .def(
            "set_respa",
            [](CudaMdHandle& self, std::vector<int> loop, const std::map<std::string, int>& levels) {
                self.require_configurable();
                self.driver.set_respa(ATV::python::respa_schedule(std::move(loop), levels));
            },
            nb::arg("loop"), nb::arg("levels") = std::map<std::string, int>{},
            "Multiple-timestep rRESPA on one GPU; same arguments and rules as "
            "the CPU MD.set_respa. Langevin acts at the outermost post_force "
            "with the outer timestep. Use set_run_span for a ramp across "
            "runs. The first run() rejects unsupported fixes such as "
            "standalone NoseHoover.")
        .def(
            "set_capture_buffer_bytes",
            [](CudaMdHandle& self, std::uint64_t bytes) {
                self.require_configurable();
                self.driver.set_capture_buffer_bytes(bytes);
            },
            nb::arg("bytes"),
            "Byte budget of the driver's shared asynchronous capture buffer "
            "(every recorder's frames in flight); >= 1, and when the run "
            "starts >= one captured frame.")
        .def(
            "capture_stats", [](const CudaMdHandle& self) { return capture_stats_dict(self.driver.capture_stats()); },
            "Capture-buffer accounting since the driver's first run.")
        .def(
            "set_integrator",
            [](CudaMdHandle& self, const cpu::task::VelocityVerletParams& p) {
                self.require_configurable();
                self.driver.set_integrator(cuda::md::VelocityVerlet{p.dt});
            },
            nb::arg("integrator"))
        .def(
            "set_integrator",
            [](CudaMdHandle& self, const ATV::md::NvtSllodSpec& p) {
                self.require_configurable();
                if (p.psllod)
                    throw std::invalid_argument("NvtSllod: use CPU MD for psllod=True");
                self.driver.set_integrator(
                    cuda::md::NvtSllod{p.temperature_K, p.tau, p.dt, p.rate, p.direction, p.tchain});
            },
            nb::arg("integrator"))
        .def(
            "set_integrator",
            [](CudaMdHandle& self, const cpu::task::NoseHooverNhParams& p) {
                self.require_configurable();
                // Same ten constructor arguments as the CPU handle
                // (`cpu::md::NoseHooverNH`); orthorhombic cells only,
                // refused with a how-to at build. The CPU-only
                // `set_couple_xy` / `set_surface_tension` are not bound on
                // either backend. A second NPT replaces the first in place
                // (nothing is built before the first run, and setters are
                // refused after it); the slot then already holds this
                // address.
                const bool had_npt = self.npt.has_value();
                self.npt.emplace(p.T_target, p.tau_T, p.P_target, p.tau_P, p.dt, p.drag, p.mtchain, p.mpchain,
                                 p.couple_axis, cpu::task::ramp_end(p.T_stop));
                try
                {
                    self.driver.set_integrator_ref(*self.npt);
                }
                catch (...)
                {
                    if (!had_npt)
                        self.npt.reset();
                    throw;
                }
            },
            nb::arg("integrator"),
            "NoseHooverNH (NPT, or NPH with tau_T = 0): integrator, optional "
            "thermostat and barostat in one Trotter step; replaces "
            "VelocityVerlet.")
        .def(
            "set_integrator",
            [](CudaMdHandle& self, cuda::md::GearPC& integrator) {
                self.require_configurable();
                self.driver.set_integrator_ref(integrator);
            },
            nb::arg("integrator"), nb::keep_alive<1, 2>(),
            "Borrow a live CUDA GearPC: its diagnostics stay readable on the "
            "Python object after each run().")
        .def(
            "set_observer",
            [](CudaMdHandle& self, cpu::PotentialProfile& result) {
                self.require_configurable();
                auto& profile = self.profiles.emplace_back(std::make_unique<CudaMdHandle::Profile>(result));
                self.driver.set_observer_ref(*profile);
                self.requires_charge = true;
            },
            nb::arg("observer"), nb::keep_alive<1, 2>(), "Borrow a planar potential profile for local MD.")
        .def(
            "set_observer",
            [](CudaMdHandle& self, cuda::ElectrodeChargeObserver& observer) {
                self.require_configurable();
                self.charges.attach(observer);
                self.driver.set_observer_ref(observer);
            },
            nb::arg("observer"), nb::keep_alive<1, 2>())
        .def(
            "set_observer",
            [](CudaMdHandle& self, cuda::md::ClassicalPolarization& observer) {
                self.require_configurable();
                self.driver.set_observer_ref(observer);
                self.requires_charge = true;
            },
            nb::arg("observer"), nb::keep_alive<1, 2>())
        .def(
            "set_observer",
            [](CudaMdHandle& self, cuda::ConfigurationalTemperature& observer) {
                self.require_configurable();
                self.driver.set_observer_ref(observer);
            },
            nb::arg("observer"), nb::keep_alive<1, 2>(), "Borrow a live CUDA ConfigurationalTemperature observer.")
        .def(
            "set_deform",
            [](CudaMdHandle& self, const std::string& mode, double rate, double dt, int axis) {
                self.require_configurable();
                ATV::python::register_deform<cuda::md::Deform>(self.driver, mode, rate, dt, axis);
            },
            nb::arg("mode"), nb::arg("rate"), nb::arg("dt"), nb::arg("axis") = 0)
        .def(
            "set_pressure_series",
            [](CudaMdHandle& self, const std::string& path, int every, double epsilon_ev, int direction) {
                self.require_configurable();
                self.driver.on(ATV::md::Phase::end_of_step)
                    .add(cuda::md::PressureSeries{path, every, epsilon_ev, direction}, +20);
            },
            nb::arg("path"), nb::arg("every"), nb::arg("epsilon_ev"), nb::arg("direction"),
            "Write −P* for the initial state (step 0) and after every N "
            "completed steps; the step column is the completed-step count. "
            "One continuous run.");
    bind_cuda_classical(md);
    bind_cuda_neighbor(md);
#ifdef ATV_HAS_KSPACE
    bind_cuda_lj_pme(md);
#endif
#ifdef ATV_HAS_POTENTIALS
    bind_cuda_evaluator<CudaMdHandle, cuda::Ewald2D, RequiredColumns::Charge>(md);
#endif
    md.def(
          "set_evaluator",
          [](CudaMdHandle& self, const cpu::task::BondFeneParams& p) {
              self.require_configurable();
              self.driver.set_bond(cuda::BondFene{p.K, p.R0});
          },
          nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::AngleCharmm& p) {
                self.require_configurable();
                self.driver.set_angle(cuda::AngleCharmm{p.K(), p.theta0(), p.Kub(), p.r0()});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::AngleCosineSquared& p) {
                self.require_configurable();
                self.driver.set_angle(cuda::AngleCosineSquared{p.K(), p.theta0()});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::task::AngleHarmonicParams& p) {
                self.require_configurable();
                self.driver.set_angle(cuda::AngleHarmonic{p.K, p.theta0});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::AngleFourier& p) {
                self.require_configurable();
                self.driver.set_angle(cuda::AngleFourier{p.rows()});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::task::AngleCosineParams& p) {
                self.require_configurable();
                // The angle slot is singular: one angle style per run.
                self.driver.set_angle(cuda::AngleCosine{p.K});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::task::BondHarmonicParams& p) {
                self.require_configurable();
                // Same table convention as cpu::BondHarmonic: K[t], r0[t]
                // indexed by the raw bond type_id (entry 0 unused for 1-based
                // types).
                self.driver.set_bond(cuda::BondHarmonic{p.K, p.r0});
            },
            nb::arg("evaluator"))
        .def(
            "set_evaluator",
            [](CudaMdHandle& self, const cpu::task::DihedralMultiHarmonicParams& p) {
                self.require_configurable();
                // The dihedral slot is singular: one Dihedral style per run.
                self.driver.set_dihedral(cuda::DihedralMultiHarmonic{cuda_multi_harmonic_rows(p)});
            },
            nb::arg("evaluator"))
        .def(
            "set_run_span",
            [](CudaMdHandle& self, std::int64_t nfirst, std::int64_t nlast) {
                self.require_configurable();
                if (!self.langevin && !self.npt)
                {
                    throw std::runtime_error("set_run_span requires a Langevin thermostat or a "
                                             "NoseHooverNH integrator");
                }
                if (nlast <= nfirst)
                    throw std::invalid_argument("run span nlast must be greater than nfirst");
                if (self.langevin)
                    self.langevin->set_run_span(nfirst, nlast);
                if (self.npt)
                    self.npt->set_run_span(nfirst, nlast);
                self.span_fixed = true;
            },
            nb::arg("nfirst"), nb::arg("nlast"))
        .def(
            "set_thermostat",
            [](CudaMdHandle& self, const cpu::task::FixLangevinParams& p) {
                self.require_configurable();
                if (self.langevin)
                    throw std::runtime_error("CUDA MD accepts one Langevin thermostat");
                self.langevin.emplace(p.T_start, cpu::task::ramp_end(p.T_stop), p.damp, p.dt, p.seed);
                self.driver.set_thermostat_ref(*self.langevin);
            },
            nb::arg("thermostat"))
        .def(
            "set_thermostat",
            [](CudaMdHandle& self, const cpu::task::NoseHooverParams& p) {
                self.require_configurable();
                // Single-chain Nose-Hoover, the same law and timestep
                // negotiation as cpu::md::NoseHoover (the integrator's dt
                // replaces p.dt at build).
                self.driver.set_thermostat(cuda::md::NoseHoover{p.T_start, p.tau_T, p.dt});
            },
            nb::arg("thermostat"))
        .def(
            "set_thermostat",
            [](CudaMdHandle& self, const cpu::task::FixCsvrParams& p) {
                self.require_configurable();
                // Bussi CSVR, the law, group, bias and random stream of
                // cpu::md::FixCSVR. Plural: one per group, each with its
                // own seed (the integrator's dt replaces p.dt at build).
                self.driver.set_thermostat(
                    cuda::md::FixCSVR{p.T_start, p.tau, p.dt, p.seed, p.types, cpu::task::csvr_bias(p.bias)});
            },
            nb::arg("thermostat"))
        .def(
            "set_observer",
            [](CudaMdHandle& self, const cpu::task::InitVelocityParams& p) {
                self.require_configurable();
                // Maxwell-Boltzmann seeding at build, net momentum removed
                // (cuda::md::InitVelocity, the CPU InitVelocity's sibling).
                self.driver.set_observer(cuda::md::InitVelocity{p.temperature, p.seed});
            },
            nb::arg("observer"))
        .def(
            "set_observer",
            [](CudaMdHandle& self, const cpu::task::FixShakeParams& p) {
                self.require_configurable();
                self.driver.set_observer(p.component<cuda::md::FixShake>());
            },
            nb::arg("observer"))
        .def(
            "set_observer",
            [](CudaMdHandle& self, const cpu::task::FixRattleParams& p) {
                self.require_configurable();
                self.driver.set_observer(p.component<cuda::md::FixRattle>());
            },
            nb::arg("observer"))
        .def(
            "set_barostat",
            [](CudaMdHandle& self, const cpu::task::BerendsenBarostatParams& p) {
                self.require_configurable();
                self.driver.set_barostat(cuda::md::Barostat{p.P_target, p.tau_P, p.dt, p.bulk_modulus});
            },
            nb::arg("barostat"))
        .def(
            "set_thermo",
            [](CudaMdHandle& self, int every, std::vector<std::string> keywords) {
                // Same surface and late-setter refusal as the CPU handle's
                // set_thermo; cuda::Thermo prints from the shared capture
                // buffer's worker, never a stepping-thread sync.
                if (self.ran)
                {
                    throw std::runtime_error("set_thermo: MD has already run; construct a new MD "
                                             "to change the configuration.");
                }
                self.driver.set_thermo(every, std::move(keywords));
            },
            nb::arg("every"), nb::arg("keywords") = std::vector<std::string>{},
            "Print cadence: steps 0, N, 2N, ... and the last step of each "
            "run, the step column counting completed steps.")
#ifdef ATV_HAS_IO
        .def(
            "set_record",
            [](CudaMdHandle& self, const cpu::task::MrecRecorderParams& p) {
                self.require_configurable();
                // Constructed first: a bad path, cadence or byte budget
                // raises ValueError before anything is registered.
                auto rec = std::make_unique<cuda::MrecRecorder>(p.path, p.every, p.flush_every, p.durable);
                self.driver.set_record_ref(*rec);
                self.mrec.push_back(std::move(rec));
            },
            nb::arg("comp"),
            "Register the `*.mrec` trajectory recorder (cuda::MrecRecorder). "
            "Frames reach the host asynchronously and losslessly through the "
            "driver's shared capture buffer: when its capture_buffer_bytes "
            "budget is full the run waits for the consumers. run() writes and "
            "commits every frame before returning; a budget smaller than one "
            "captured frame raises ValueError when the run starts, and a "
            "writer failure stops the run with RuntimeError naming the store "
            "and the cause.")
#endif
        .def("run", &CudaMdHandle::run, nb::arg("frame"), nb::arg("n_steps"));
    bind_cuda_evaluators(md);
#endif
#ifdef ATV_HAS_MINIMIZER
    nb::class_<cuda::minimizer::SteepestDescent, cuda::Component>(m, "_CudaSteepestDescent")
        .def(nb::init<double, std::optional<double>>(), nb::arg("alpha"), nb::arg("max_step") = nb::none());
    nb::class_<CudaMinimizeHandle> opt(m, "_CudaMinimize");
    ATV::python::bind_units(
        opt, [](CudaMinimizeHandle& h) -> cuda::minimizer::Minimize& { return h.driver; },
        [](const CudaMinimizeHandle& h, const char*) { h.require_configurable(); });
    opt.def(nb::init<>())
        .def("build", [](CudaMinimizeHandle& self) { self.driver.build(); })
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, cuda::minimizer::SteepestDescent& optimizer) {
                self.require_configurable();
                self.require_no_pair();
                self.driver.set_optimizer_ref(optimizer);
                self.plan = CudaMinimizeHandle::Plan::Steepest;
            },
            nb::arg("optimizer"), nb::keep_alive<1, 2>())
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, const cpu::task::JointIsotropicRelaxParams& p) {
                self.require_configurable();
                CudaMinimizeHandle::require_compatible(self.has_electronic);
                self.require_no_pair();
                cuda::minimizer::JointIsotropicRelax cell{p.P_target, p.atom_step};
                cell.set_cell_step(p.alpha0, p.max_scale, p.bulk_mod);
                self.driver.set_optimizer(std::move(cell));
                self.plan = CudaMinimizeHandle::Plan::Harmonic;
            },
            nb::arg("optimizer"))
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, const cpu::task::AnisotropicCellRelaxParams& p) {
                self.require_configurable();
                CudaMinimizeHandle::require_compatible(self.has_electronic);
                self.require_no_pair();
                const auto* scalar = std::get_if<cpu::task::UniformStress>(&p.target);
                if (!scalar)
                    throw std::invalid_argument("CUDA AnisotropicCellRelax requires scalar P_target");
                cuda::minimizer::AnisotropicCellRelax cell{scalar->pressure};
                cell.set_cell_step(p.alpha0, p.max_scale, p.bulk_mod);
                cell.set_relaxed_axes(scalar->axes[0], scalar->axes[1], scalar->axes[2]);
                self.driver.set_optimizer(std::move(cell));
                self.plan = CudaMinimizeHandle::Plan::Harmonic;
            },
            nb::arg("optimizer"))
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, const ATV::python::PythonLBFGS& p) {
                self.require_configurable();
                CudaMinimizeHandle::require_compatible(self.has_electronic);
                if (!p.uses_default_search())
                    throw nb::value_error("CUDA LBFGS requires the default strong Wolfe search");
                self.driver.set_optimizer(cuda::minimizer::LBFGS{p.params.memory, p.params.alpha0, p.params.max_ls});
                self.plan = CudaMinimizeHandle::Plan::Searching;
            },
            nb::arg("optimizer"))
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, const cpu::task::FIREParams& p) {
                self.require_configurable();
                CudaMinimizeHandle::require_compatible(self.has_electronic);
                self.require_no_pair();
                cuda::minimizer::FIRE fire;
                fire.set_timestep(p.dt0, p.dt_max);
                fire.set_acceleration(p.n_min, p.f_inc, p.f_dec);
                fire.set_velocity_mixing(p.alpha0, p.f_alpha);
                fire.set_max_step(p.max_step);
                self.driver.set_optimizer(std::move(fire));
                self.plan = CudaMinimizeHandle::Plan::Harmonic;
            },
            nb::arg("optimizer"))
        .def(
            "set_optimizer",
            [](CudaMinimizeHandle& self, const ATV::python::PythonCG& p) {
                self.require_configurable();
                CudaMinimizeHandle::require_compatible(self.has_electronic);
                if (p.uses_default_search())
                {
                    self.driver.set_optimizer(cuda::minimizer::CG{p.params.alpha0});
                    self.plan = CudaMinimizeHandle::Plan::Searching;
                    return;
                }
                if (p.formula != ATV::minimizer::CGFormula::FletcherReeves ||
                    p.search.mode != cpu::minimizer::LineSearchMode::Fixed)
                {
                    throw nb::value_error(
                        "CUDA CG requires default Polak-Ribiere+ with strong Wolfe or fixed Fletcher-Reeves");
                }
                self.require_no_pair();
                cuda::minimizer::CG cg{p.params.alpha0, ATV::minimizer::CGFormula::FletcherReeves};
                cg.set_line_search(cuda::minimizer::LineSearchMode::Fixed);
                self.driver.set_optimizer(std::move(cg));
                self.plan = CudaMinimizeHandle::Plan::Harmonic;
            },
            nb::arg("optimizer"))
        .def(
            "set_evaluator",
            [](CudaMinimizeHandle& self, const cpu::task::BondHarmonicParams& p) {
                self.require_configurable();
                self.driver.set_evaluator(cuda::BondHarmonic{p.K, p.r0});
            },
            nb::arg("evaluator"))
        .def(
            "add_criterion",
            [](CudaMinimizeHandle& self, const cpu::task::ForceConvergedParams& p) {
                self.require_configurable();
                self.driver.add_criterion(cuda::ForceConverged{p.ftol, p.rms_ftol, p.max_dtol, p.rms_dtol, p.etol});
            },
            nb::arg("criterion"))
        .def(
            "add_criterion",
            [](CudaMinimizeHandle& self, const cpu::task::PressureConvergedParams& p) {
                self.require_configurable();
                self.driver.add_criterion(cuda::PressureConverged{p.P_target, p.ptol});
            },
            nb::arg("criterion"))
        .def(
            "add_criterion",
            [](CudaMinimizeHandle& self, const cpu::task::StressConvergedParams& p) {
                self.require_configurable();
                if (std::holds_alternative<cpu::StressTarget::Components>(p.target))
                    throw std::invalid_argument("CUDA StressConverged requires scalar sigma_target");
                const auto* target = std::get_if<cpu::task::UniformStress>(&p.target);
                const auto scalar = target ? *target : cpu::task::UniformStress{};
                self.driver.add_criterion(
                    cuda::StressConverged{scalar.pressure, p.stol, scalar.axes[0], scalar.axes[1], scalar.axes[2]});
            },
            nb::arg("criterion"))
        .def("run", &CudaMinimizeHandle::run, nb::arg("frame"), nb::arg("max_iter"));
    bind_cuda_lj_cut(opt);
    bind_cuda_neighbor(opt);
    bind_cuda_evaluators(opt);
#endif
}
