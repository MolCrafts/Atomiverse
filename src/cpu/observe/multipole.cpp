/// @file cpu/observe/multipole.cpp
/// @brief MultipoleObserver implementation. @see multipole.h

#include "atomiverse/cpu/observe/multipole.h"

#include <algorithm>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/scf/internal/scf_moments.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu
{

namespace
{
using Spin = scf::SlaterDeterminant::Spin;
constexpr int kWidth = scf::kMaxNCartOrbital;

/// Density of two Cartesian shells from the occupied orbitals.
class ShellPairDensity
{
  public:
    /// @param transform Cartesian to spherical rows, null for a Cartesian basis.
    ShellPairDensity(const scf::SlaterDeterminant& det, const xt::xtensor<double, 2>* transform, std::size_t n)
        : det_(det), transform_(transform), n_(n)
    {
    }

    /// Add one spin channel. sa and sb are the first spherical functions.
    void add(const scf::native::ShellBlock& a, int sa, const scf::native::ShellBlock& b, int sb, Spin spin,
             double* density) const
    {
        const auto channel = det_.generalized() ? Spin::alpha : spin;
        const auto& coeff = det_.coefficients(channel);
        const auto& occ = det_.occupations(channel);
        const std::size_t offset = det_.generalized() && spin == Spin::beta ? n_ : 0;
        for (std::size_t k = 0; k < occ.size(); ++k)
        {
            if (occ(k) == 0.)
                continue;
            double left[kWidth];
            double right[kWidth];
            project(a, sa, coeff, offset, k, left);
            project(b, sb, coeff, offset, k, right);
            const double weight = (det_.restricted() ? 2. : 1.) * occ(k);
            for (int i = 0; i < a.n_cart; ++i)
            {
                for (int j = 0; j < b.n_cart; ++j)
                    density[i * b.n_cart + j] += weight * left[i] * right[j];
            }
        }
    }

  private:
    // Each transform row has support only on its own spherical shell.
    void project(const scf::native::ShellBlock& block, int start, const scf::RealMatrix& coeff, std::size_t offset,
                 std::size_t orbital, double* out) const
    {
        for (int i = 0; i < block.n_cart; ++i)
        {
            const int row = block.ao_start + i;
            if (!transform_)
            {
                out[i] = coeff(offset + row, orbital);
                continue;
            }
            out[i] = 0.;
            for (int j = start; j < start + 2 * block.l + 1; ++j)
                out[i] += (*transform_)(row, j) * coeff(offset + j, orbital);
        }
    }

    const scf::SlaterDeterminant& det_;
    const xt::xtensor<double, 2>* transform_;
    std::size_t n_;
};

/// Add the first and second moments of one shell pair.
void contract(double scale, int count, const double* density, const double* moments, double* first, double* second)
{
    for (int ij = 0; ij < count; ++ij)
    {
        const double weight = scale * density[ij];
        for (int k = 0; k < 3; ++k)
            first[k] += weight * moments[(1 + k) * count + ij];
        for (int k = 0; k < 6; ++k)
            second[k] += weight * moments[(4 + k) * count + ij];
    }
}
} // namespace

MultipoleObserver::MultipoleObserver(scf::MeanFieldOutputs handle) : handle_(std::move(handle))
{
    prepare_(units::PhysicalUnits::from_style("electronic"));
}
void MultipoleObserver::build(const BuildContext& ctx) { prepare_(ctx.runtime.units.physical()); }
void MultipoleObserver::prepare_(const units::PhysicalUnits& run)
{
    // Keep the nodes private until a converged result exists.
    if (!pending_.contains(kDipole.key))
        pending_.insert(kDipole, {});
    if (!pending_.contains(kQuadrupole.key))
        pending_.insert(kQuadrupole, {});
    if (!pending_.contains(kMultipoleOrigin.key))
        pending_.insert(kMultipoleOrigin, {});
    const units::Unit bohr{units::length_dimension, 1.e-10 * units::kBohrInAngstrom, 0};
    const units::Unit electron{units::charge_dimension, units::elementary_charge_si, 0};
    position_to_bohr_ = units::Conversion(run.length(), bohr);
    dipole_to_run_ = units::Conversion(electron * bohr, run.charge() * run.length());
    quadrupole_to_run_ = units::Conversion(electron * bohr * bohr, run.charge() * run.length() * run.length());
    origin_to_run_ = units::Conversion(bohr, run.length());
}

void MultipoleObserver::launch(const LaunchContext& ctx)
{
    if (!handle_.ready || !*handle_.ready)
        return;
    const auto& det = *handle_.result;
    const auto& shells = *handle_.shells;
    auto& frame = ctx.frame;
    // Origin: center of nuclear charge [Bohr].
    const int natm = frame.nlocal();
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto type = frame.span(kAtom_atomic_number);
    // The retained electronic basis stands on the whole molecule.
    const cpu::internal::OpenPositions open(frame);
    const auto nucleus = [&](int i) {
        return std::array<double, 3>{position_to_bohr_(x[i]), position_to_bohr_(y[i]), position_to_bohr_(z[i])};
    };
    double zsum = 0.0;
    double origin[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < natm; ++i)
    {
        const auto zi = static_cast<double>(type[i]);
        zsum += zi;
        const auto r = nucleus(i);
        for (int a = 0; a < 3; ++a)
            origin[a] += zi * r[a];
    }
    for (double& c : origin)
        c /= zsum;
    for (int c = 0; c < 3; ++c)
        origin_ang_[c] = origin[c] * units::kBohrInAngstrom;

    const auto n = det.coefficients(Spin::alpha).shape()[0] / (det.generalized() ? 2 : 1);
    const auto* transform = handle_.c2s.get();
    const bool spherical = transform != nullptr && transform->size() != 0;
    if (spherical ? transform->shape()[0] != shells.size() || transform->shape()[1] != n : shells.size() != n)
        throw std::invalid_argument("MultipoleObserver: density and Cartesian AO dimensions differ");

    // The basis is only available after the evaluator runs. Fixed shell
    // tiles bound scratch independently of the number of AOs and orbitals.
    double m1[3] = {};
    double m2[6] = {};
    const int nc = static_cast<int>(shells.size());
    const auto centered = [&](int start) {
        auto block = scf::internal::shell_block(shells[start], start);
        if (block.l < 0 || block.l > scf::kMaxLOrbital || start + block.n_cart > nc)
            throw std::invalid_argument("MultipoleObserver: incomplete orbital shell");
        for (int d = 0; d < 3; ++d)
            block.center[d] -= origin[d];
        return block;
    };
    const ShellPairDensity density(det, spherical ? transform : nullptr, n);
    for (int a = 0, sa = 0; a < nc;)
    {
        const auto A = centered(a);
        if (spherical && sa + 2 * A.l + 1 > static_cast<int>(n))
            throw std::invalid_argument("MultipoleObserver: incomplete spherical shell");
        for (int b = 0, sb = 0; b <= a;)
        {
            const auto B = centered(b);
            const int count = A.n_cart * B.n_cart;
            std::fill_n(density_.begin(), count, 0.);
            density.add(A, sa, B, sb, Spin::alpha, density_.data());
            if (!det.restricted())
                density.add(A, sa, B, sb, Spin::beta, density_.data());
            scf::internal::moment_block(A, B, moments_.data());
            contract(a == b ? 1. : 2., count, density_.data(), moments_.data(), m1, m2);
            b += B.n_cart;
            sb += 2 * B.l + 1;
        }
        a += A.n_cart;
        sa += 2 * A.l + 1;
    }

    // Nuclear moments about the same origin.
    double n1[3] = {};
    double n2[6] = {};
    for (int i = 0; i < natm; ++i)
    {
        const auto zi = static_cast<double>(type[i]);
        auto r = nucleus(i);
        for (int a = 0; a < 3; ++a)
            r[a] -= origin[a];
        for (int a = 0; a < 3; ++a)
            n1[a] += zi * r[a];
        const int pk[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (int k = 0; k < 6; ++k)
            n2[k] += zi * r[pk[k][0]] * r[pk[k][1]];
    }

    // μ = μ_nuc − μ_el (electron charge −1).
    for (int a = 0; a < 3; ++a)
        dipole_au_[a] = n1[a] - m1[a];

    // Traceless Θ_ab = ½ Σ q (3 r_a r_b − r² δ_ab), q = +Z nuclei, −1 e⁻.
    const double tr_n = n2[0] + n2[3] + n2[5];
    const double tr_e = m2[0] + m2[3] + m2[5];
    const int diag_of[6] = {1, 0, 0, 1, 0, 1}; // xx,yy,zz carry δ_ab
    for (int k = 0; k < 6; ++k)
    {
        const double q_ab = (n2[k] - m2[k]);
        const double tr = diag_of[k] ? (tr_n - tr_e) : 0.0;
        quad_au_[k] = 0.5 * (3.0 * q_ab - tr);
    }

    MetaF64x3 dipole{};
    MetaF64x3 frame_origin{};
    MetaF64x6 quadrupole{};
    for (int a = 0; a < 3; ++a)
    {
        dipole[a] = dipole_to_run_(dipole_au_[a]);
        frame_origin[a] = origin_to_run_(origin[a]);
    }
    for (int a = 0; a < 6; ++a)
        quadrupole[a] = quadrupole_to_run_(quad_au_[a]);
    frame.meta.merge_missing(pending_);
    frame.meta.set(kDipole, dipole);
    frame.meta.set(kQuadrupole, quadrupole);
    frame.meta.set(kMultipoleOrigin, frame_origin);
}

std::array<double, 3> MultipoleObserver::dipole_debye() const
{
    std::array<double, 3> d{};
    for (int a = 0; a < 3; ++a)
        d[a] = dipole_au_[a] * units::kAuDipoleInDebye;
    return d;
}

std::array<double, 6> MultipoleObserver::quadrupole_buckingham() const
{
    std::array<double, 6> q{};
    const double f = units::kAuDipoleInDebye * units::kBohrInAngstrom;
    for (int k = 0; k < 6; ++k)
        q[k] = quad_au_[k] * f;
    return q;
}

} // namespace ATV::cpu
