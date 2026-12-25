#include "atomiverse/cuda/scf/internal/rt_moments.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/rt_dipoles.h"
#include "atomiverse/cuda/scf/internal/dense_eri.h"
namespace ATV::cuda::scf::internal {
RTMoments::RTMoments(const cpu::Frame& frame, cpu::scf::BasisSet basis,
                     int charge) {
    using namespace cpu::scf;
    const AtomList atoms(frame, charge);
    if (atoms.n_electrons <= 0 || atoms.n_electrons % 2)
        throw std::invalid_argument("RTTDHF requires a closed shell");
    const ShellList shells(atoms, basis);
    require_dense_eri_index_range(shells.n_basis);
    xt::xtensor<double, 2> transform;
    const bool spherical =
        angular_convention(basis) == basis_data::AngularConvention::Spherical;
    if (spherical)
        (void)cpu::scf::internal::IntegralWorkspace::overlap(shells,
                                                             &transform);
    const cpu::scf::internal::RTDipoles dipoles(atoms.atoms, shells.shells,
                                                transform);
    nuclear = dipoles.nuclear;
    for (const auto& r : dipoles.position)
        position.insert(position.end(), r.begin(), r.end());
}
} // namespace ATV::cuda::scf::internal
