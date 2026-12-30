#pragma once

#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/multicollinear_pbe.h"
#include "atomiverse/cpu/scf/xc_grid_engine.h"
#include <array>
#include <limits>

namespace ATV::cpu::scf::internal
{
class EnergySum;

/// One evaluation, all quantities at the same AO density.
struct GksResult
{
    ComplexMatrix density, vxc, veff;
    double energy = 0, exc = 0;
};

/// Geometry-local workspace. Real AO fields are ordered as charge, x, y, z.
class GksCycle
{
  public:
    GksCycle(const Frame& frame, BasisSet basis, int charge, const ComplexMatrix* seed,
             const MulticollinearPbe* pbe = nullptr);
    void prepare_scf();
    void fock();
    void mix();
    void diagonalize();
    void density();
    const ComplexMatrix& next_density() const { return next_; }
    const GksResult& result() const { return result_; }
    GksResult take_result() { return std::move(result_); }
    double delta() const { return delta_; }
    double gradient() const { return gradient_; }

  private:
    using Fields = std::array<RealMatrix, 4>;
    struct Workspace
    {
        Fields potential;
        std::array<std::array<double, XCGridBasis::kBlockSize>, 4> values{};
        std::array<std::array<double, std::size_t{3} * XCGridBasis::kBlockSize>, 4> gradients{};
        std::vector<double> compact, product;
        double energy = 0;
    };
    void evaluate_pbe(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const;
    void evaluate_lsda(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const;
    template <bool Gga>
    void integrate_block(const XCGridBasis::Block& block, Workspace& w, EnergySum& sum) const;
    void integrate();
    const MulticollinearPbe* pbe_;
    IntegralWorkspace ints_;
    ExactJK::CoulombStep coulomb_;
    MolecularGrid grid_;
    XCGridBasis ao_;
    std::vector<Workspace> workers_;
    Fields pauli_, cart_, potential_;
    RealMatrix transform_work_;
    GksResult result_;

    ComplexMatrix x_, h_, f_, tmp_, projector_, next_;
    std::vector<double> eval_, rwork_;
    std::vector<std::complex<double>> work_;
    std::vector<int> iwork_;
    static constexpr int depth = 8;
    std::array<ComplexMatrix, depth> history_, errors_;
    RealMatrix gram_;
    std::optional<linalg::internal::CdiisWorkspace> mixer_;
    int count_ = 0, slot_ = 0;
    double previous_ = std::numeric_limits<double>::infinity();
    double delta_ = std::numeric_limits<double>::infinity();
    double gradient_ = std::numeric_limits<double>::infinity();
};
} // namespace ATV::cpu::scf::internal
