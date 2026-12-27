#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/coul_long.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/vibration/hessian.cuh"
#include "hessian_handle.h"
#ifdef ATV_HAS_NEIGHBOR
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#endif
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cuda/longrange/ewald.cuh"
#endif

void bind_cuda_vib(nb::module_& m) {
    namespace gpu = ATV::cuda;
    using namespace ATV;
    using Handle = python::HessianHandle<gpu::vib::Hessian>;
    nb::class_<Handle> cls(m, "_CudaHessian");
    cls.def(nb::init<double, double, int, int>())
        .def("run", &Handle::run, nb::arg("frame"),
             "Return molecular modes and thermochemistry without changing the "
             "frame.")
        .def("last_result", &Handle::last_result)
        .def("set_units", [](Handle& self, const std::string& style) {
            self.require_configurable_("set_units");
            self.driver.set_units(style);
        });
    python::bind_cartesian_modes(cls);
    python::bind_hessian_forces<gpu::BondHarmonic, gpu::AngleHarmonic,
                                gpu::CoulLong>(cls);
#ifdef ATV_HAS_KSPACE
    python::bind_hessian_ewald<gpu::KSpaceEwald>(cls);
#endif
#ifdef ATV_HAS_NEIGHBOR
    cls.def(
        "set_neighbor",
        [](Handle& self, const cpu::task::NeighborListParams& p) {
            self.require_configurable_("set_neighbor");
            self.driver.set_neighbor(gpu::NeighborList{p.cutoff, p.skin});
        },
        nb::arg("comp"));
    cls.def(
        "set_evaluator",
        [](Handle& self, const cpu::task::PairLJCutParams& p) {
            self.require_configurable_("set_evaluator");
            self.driver.set_evaluator(
                cpu::task::internal::make_pair_lj_cut<gpu::PairLJCut>(p));
        },
        nb::arg("comp"));
#endif
}
