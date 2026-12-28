#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "atomiverse/cpu/planewave/rounded_units.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif

using namespace ATV;

namespace {
class StressReader : public cpu::Component {
  public:
    std::string name() const override { return "mp1_stress"; }
    bool requires_system_stress() const override { return true; }
    void launch(const cpu::LaunchContext&) override {}
};

void check_shells(const cpu::Frame& frame, const cpu::pw::PW& method,
                  double strain) {
    using namespace cpu::pw::internal;
    PWSetup setup;
    PWWorkspace workspace;
    setup_pw_problem(frame, method.potentials, method.ecut_ry, method.k_mesh,
                     setup, workspace);
    const auto labels = [](const GVectorList& modes) {
        std::set<std::array<int, 3>> result;
        for (int mode = 0; mode < modes.count(); ++mode)
            result.insert({modes.h[mode], modes.k[mode], modes.l[mode]});
        return result;
    };
    for (int row = 0; row < 3; ++row)
        for (int col = row; col < 3; ++col)
            for (double step : {-strain, strain}) {
                const auto cell = frame.box.cell();
                auto strained = cell;
                for (int axis = 0; axis < 3; ++axis) {
                    strained(row, axis) += step * cell(col, axis);
                    if (row != col)
                        strained(col, axis) += step * cell(row, axis);
                    for (int dim = 0; dim < 3; ++dim)
                        strained(dim, axis) *=
                            cpu::pw::rounded_units::angstrom_to_bohr;
                }
                cpu::Box box;
                box.set_cell(strained);
                const auto density =
                    enumerate_g_vectors(box, 2 * method.ecut_ry, Vec3::zeros());
                if (density.nx != setup.gv0.nx || density.ny != setup.gv0.ny
                    || density.nz != setup.gv0.nz)
                    throw std::runtime_error("density FFT changed");
                if (labels(density) != labels(setup.gv0))
                    throw std::runtime_error("density shell changed");
                const auto reciprocal = box.recip_cell();
                for (std::size_t point = 0; point < setup.mesh.gv_k.size();
                     ++point) {
                    Vec3 shift = Vec3::zeros();
                    for (int axis = 0; axis < 3; ++axis)
                        for (int dim = 0; dim < 3; ++dim)
                            shift[axis] += reciprocal(axis, dim)
                                           * setup.mesh.kg.kpoints[point][dim];
                    const auto modes =
                        enumerate_g_vectors(box, .5 * method.ecut_ry, shift);
                    if (labels(modes) != labels(setup.mesh.gv_k[point]))
                        throw std::runtime_error("wavefunction shell changed");
                }
            }
}

void measure(const std::string& id, const std::string& mode, int rank) {
    using Model = cpu::xc::XCType;
    const std::map<std::string, Model> models = {{"lsda", Model::LSDA},
                                                 {"pbe", Model::PBE},
                                                 {"pbesol", Model::PBEsol},
                                                 {"revpbe", Model::RevPBE},
                                                 {"rpbe", Model::RPBE}};
    const bool spin = id.starts_with("h3-uks-");
    const int mesh = id.ends_with("-full") ? 2 : 1;
    const auto start = id.find('-', id.find('-') + 1) + 1;
    const auto model = models.at(id.substr(start, id.rfind('-') - start));
    cpu::Frame frame(spin ? 3 : 2);
    Mat3 cell{};
    cell(0, 0) = spin ? 4.2 : 6;
    cell(1, 1) = spin ? 4 : 6;
    cell(2, 2) = spin ? 3.8 : 6;
    if (spin) {
        cell(0, 1) = .3;
        cell(0, 2) = .2;
        cell(1, 2) = .1;
    }
    const int shift = mode == "rotate" ? 1 : 0;
    Mat3 rotated{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            rotated(row, col) = cell((row + shift) % 3, col);
    frame.box.set_cell(rotated);
    constexpr double hydrogen[][3] = {
        {1.2, 1.1, 1}, {2.1, 1.6, 1.3}, {1.6, 2.25, 1.8}};
    constexpr double silicon[][3] = {{2, 2, 2}, {3.8, 3.2, 3}};
    for (int atom = 0; atom < frame.nlocal(); ++atom) {
        const auto* position = spin ? hydrogen[atom] : silicon[atom];
        frame.span(kAtom_atomic_number)[atom] = spin ? 1 : 14;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_mass)[atom] = spin ? 1.008 : 28.0855;
        frame.span(kAtom_x)[atom] = position[shift];
        frame.span(kAtom_y)[atom] = position[shift + 1];
        frame.span(kAtom_z)[atom] = position[(shift + 2) % 3];
    }
    auto potential = std::make_shared<cpu::pw::GthPseudopotential>(
        spin ? molrs::Element::H : molrs::Element::Si,
        spin ? "GTH-PBE-q1" : "GTH-PBE-q4");
    cpu::pw::PW method{{potential}, spin ? 6. : 12., mesh, model};
    method.spin_polarized = spin;
    method.multiplicity = spin ? 2 : 1;
    method.smearing = electronic::Smearing::methfessel_paxton;
    method.degauss = spin ? (id == "h3-uks-pbesol-gamma" ? .03 : .04) : .02;
    method.extra_bands = spin ? 3 : 2;
    method.max_iter = spin ? 250 : 200;
    method.tol = 1e-9;
    method.mix_beta = spin ? .35 : .2;
    const double strain = spin ? 1e-7 : 1e-5;
    if (mode == "shells" || mode == "fd")
        check_shells(frame, method, strain);
    if (mode == "shells")
        return;
    std::array<double, 6> stress{};
    if (mode == "fd") {
        stress = cpu::pw::pw_stress_fd(frame, method, strain);
    } else {
        if (mode == "stress" || mode == "mpi") {
            if (mode == "mpi" && !method.forces(frame).converged)
                throw std::runtime_error("force SCF failed");
            stress = method.stress(frame);
        } else {
            cpu::Evaluate evaluation;
            evaluation.set_units("metal");
            evaluation.on(evaluate::Phase::evaluate).add_ref(method);
            evaluation.on(evaluate::Phase::finalize).add(StressReader{});
            evaluation.build();
            evaluation.run(frame);
            for (int lane = 0; lane < 6; ++lane)
                stress[lane] =
                    frame.meta.get(kStress)[lane] / frame.box.volume();
        }
        const auto& result = method.last_result();
        if (!result.converged || result.n_kpts != mesh * mesh * mesh
            || !(std::abs(result.n_elec_occ - (spin ? 3 : 8)) < 1e-8))
            throw std::runtime_error("SCF, mesh or charge failed");
    }
    if (rank)
        return;
    const auto& result = method.last_result();
    std::cout << std::setprecision(17) << "MP1 " << result.energy_ha << ' '
              << result.e_entropy << ' ' << result.magnetization;
    for (auto value : stress)
        std::cout << ' ' << value;
    if (mode != "fd" && mode != "stress")
        for (int atom = 0; atom < frame.nlocal(); ++atom)
            for (auto value :
                 {frame.span(kAtom_fx)[atom], frame.span(kAtom_fy)[atom],
                  frame.span(kAtom_fz)[atom]})
                std::cout << ' '
                          << value / units::kHartreePerBohrInEvPerAngstrom;
    std::cout << std::endl;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3)
        return 2;
    int rank = 0;
#ifdef ATV_HAS_MPI
    if (std::string(argv[2]) == "mpi") {
        MPI_Init(&argc, &argv);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    }
#endif
    measure(argv[1], argv[2], rank);
#ifdef ATV_HAS_MPI
    if (std::string(argv[2]) == "mpi")
        MPI_Finalize();
#endif
}
