#pragma once
#include "atomiverse/cpu/scf/dftd4.h"
#include <memory>
#include <span>

namespace ATV::cpu::scf::internal
{
// dE = grad . strain . R. Off-diagonal entries are tensor shears.
inline void add_dyad(std::array<double, 6>& t, const std::array<double, 3>& grad, const std::array<double, 3>& r,
                     double scale = 1.)
{
    for (int i = 0; i < 3; ++i)
        t[i] += scale * grad[i] * r[i];
    t[3] += 0.5 * scale * (grad[0] * r[1] + grad[1] * r[0]);
    t[4] += 0.5 * scale * (grad[0] * r[2] + grad[2] * r[0]);
    t[5] += 0.5 * scale * (grad[1] * r[2] + grad[2] * r[1]);
}

struct DispersionImage
{
    int atom;
    std::array<double, 3> r;
    double squared;
};

/// Geometry-dependent D4 kernel in atomic units. Rows are the lower
/// triangle of the full image list and include all nonzero self images.
class LatticeDispersion
{
  public:
    explicit LatticeDispersion(const std::vector<int>& numbers);
    ~LatticeDispersion();
    void count(int i, const DispersionImage& image);
    void prepare();
    void accumulate(int i, std::span<const DispersionImage> row);
    double contract(const std::vector<double>& charges, std::vector<double>& potential, bool final);
    void gradient(std::vector<std::array<double, 3>>& g, std::array<double, 6>& strain);

  private:
    struct Data;
    std::unique_ptr<Data> data_;
};

enum class D4Reference
{
    EEQ,
    GFN2
};

/// @brief Pairwise and three-body D4 dispersion at fixed atomic charges.
///
/// The charge model takes the published defaults (ga = 3, gc = 2, wf = 6). The
/// GFN2 reference systems cover H/C/N/O/F.
/// @param model    Reference systems of the C6 interpolation.
/// @param Z        Atomic numbers (length N).
/// @param pos_bohr Positions [Bohr].
/// @param q        Atomic partial charges [e] (length N).
/// @param s6,s8,a1,a2 BJ scales; a2 [Bohr].
/// @param s9       ATM three-body scale (0 = off).
/// @param dEdq     Output dE/dq_A [Hartree/e].
/// @return Energy [Hartree] and forces at fixed q [Hartree/Bohr].
D4Result fixed_charge_dispersion(D4Reference model, const std::vector<int>& Z,
                                 const std::vector<std::array<double, 3>>& pos_bohr, const std::vector<double>& q,
                                 double s6, double s8, double a1, double a2, double s9, std::vector<double>& dEdq);
} // namespace ATV::cpu::scf::internal
