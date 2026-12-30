#include <algorithm>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_damped_gamma.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"

namespace ATV::cpu::semiempirical::internal
{
Dftb3Lattice::Dftb3Lattice(int atoms, double cutoff)
    : points(atoms, cutoff, 1e-13), gradients(static_cast<std::size_t>(atoms) * atoms), rows(atoms),
      blocks(2 * static_cast<std::size_t>(atoms))
{
    for (auto& m : blocks)
        m.resize({8, 8});
    for (auto& v : field)
        v.resize(atoms);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one walk over the bonds fills every table
double Dftb3Lattice::refresh(const Box& box, const std::vector<int>& species, const std::vector<int>& offset,
                             const std::vector<double>& u, const std::vector<double>& du, std::vector<double>& x,
                             std::vector<double>& y, std::vector<double>& z, linalg::RealMatrix& h,
                             linalg::RealMatrix& s, Dftb3Scc& kernel, std::optional<double> exponent)
{
    const int n = points.size();
    if (!(box.volume() > 0) || !std::isfinite(box.volume()) || box.periodic() != std::array<bool, 3>{true, true, true})
        throw std::invalid_argument("DFTB3: lattice requires a fully periodic 3D cell");
    GammaScreening screening[9][9]{};
    double max_bond = 0;
    for (int a = 0; a < n; ++a)
    {
        if (!std::isfinite(x[a]) || !std::isfinite(y[a]) || !std::isfinite(z[a]) || !std::isfinite(du[a]) || du[a] == 0)
            throw std::invalid_argument("DFTB3: invalid position or Hubbard derivative");
        box.wrap_into(x[a], y[a], z[a], nullptr);
        for (int b = 0; b <= a; ++b)
        {
            auto& entry = screening[species[a]][species[b]];
            if (entry.cutoff == 0.0)
            {
                max_bond = std::max(
                    {max_bond, sk_cutoff_3ob(species[a], species[b]), pair_3ob(species[a], species[b]).rep_cutoff});
                entry = screening[species[b]][species[a]] =
                    GammaScreening(species[a], species[b], u[a], u[b], exponent);
            }
        }
    }
    // Each fractional interval contains at most floor(width)+1 integers.
    // Reserve before the parallel walk so atom motion and permutation need
    // no new storage within the cell.
    std::size_t images = 1;
    for (int d = 0; d < 3; ++d)
        images *= 1 + static_cast<std::size_t>(2 * max_bond / box.face_height(d));
    // The first refresh (build) fixes the reciprocal basis and row capacities.
    // Later refreshes must fit even if the species assignment changes.
    points.refresh_points(x.data(), y.data(), z.data(), box);
    for (int a = 0; a < n - 1; ++a)
    {
        const auto required = images * (n - a - 1);
        if (!rows[a].capacity())
        {
            rows[a].reserve(required);
        }
        else if (required > rows[a].capacity())
        {
            throw std::logic_error("DFTB3: rebuild for larger bond image ranges");
        }
    }
    const auto& cell = box.cell();
    double rep = 0;
    int invalid = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) reduction(+ : rep) reduction(| : invalid)
#endif
    for (int a = 0; a < n; ++a)
    {
        rows[a].clear();
        auto& ht = blocks[2 * static_cast<std::size_t>(a)];
        auto& st = blocks[2 * static_cast<std::size_t>(a) + 1];
        const int za = species[a];
        const auto& ea = element_3ob(za);
        for (int b = a; b < n; ++b)
        {
            const int zb = species[b];
            const auto& eb = element_3ob(zb);
            const auto& pair = pair_3ob(za, zb);
            const double sk = sk_cutoff_3ob(za, zb);
            const auto& [screen, damping] = screening[za][zb];
            const double radius = std::max({sk, screen, pair.rep_cutoff});
            const auto ab = a * species.size() + b;
            const auto ba = b * species.size() + a;
            auto& forward = kernel.pairs_[ab];
            auto& reverse = kernel.pairs_[ba];
            forward = {points.pair(a, b) + (a == b ? u[a] : 0.), 0, a == b ? .5 * du[a] : 0., 0};
            reverse = forward;
            auto& ga = gradients[ab];
            auto& gb = gradients[ba];
            ga = {};
            gb = {};
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            // Project the sphere onto reciprocal cell axes, including skew cells.
            const auto frac = box.inv_cell() * Vec3{dx, dy, dz};
            int lo[3];
            int hi[3];
            for (int d = 0; d < 3; ++d)
            {
                const double span = radius / box.face_height(d);
                lo[d] = static_cast<int>(std::ceil(-frac[d] - span));
                hi[d] = static_cast<int>(std::floor(-frac[d] + span));
            }
            for (int i = lo[0]; i <= hi[0]; ++i)
            {
                for (int j = lo[1]; j <= hi[1]; ++j)
                {
                    for (int k = lo[2]; k <= hi[2]; ++k)
                    {
                        if (a == b && !i && !j && !k)
                            continue;
                        const auto t =
                            cell * Vec3{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                        const double vx = dx + t[0];
                        const double vy = dy + t[1];
                        const double vz = dz + t[2];
                        const double r2 = vx * vx + vy * vy + vz * vz;
                        if (r2 > radius * radius)
                            continue;
                        const double r = std::sqrt(r2);
                        if (r <= dftb_gamma::kTolSameDist)
                        {
                            invalid = 1;
                            continue;
                        }
                        if (r <= screen)
                        {
                            const DampedGamma g(r, u[a], u[b], damping);
                            forward.gamma += g.value - 1 / r;
                            forward.directed += g.u * du[a];
                            if (a != b)
                            {
                                const DampedGamma other(r, u[b], u[a], damping);
                                reverse.directed += other.u * du[b];
                                const double dir[] = {vx / r, vy / r, vz / r};
                                for (int d = 0; d < 3; ++d)
                                {
                                    ga.radial[d] += (g.radial + 1 / r2) * dir[d];
                                    ga.cubic[d] += g.ur * du[a] * dir[d];
                                    gb.cubic[d] += other.ur * du[b] * dir[d];
                                }
                            }
                        }
                        if (a != b && r <= std::max(sk, pair.rep_cutoff))
                            rows[a].push_back({b, vx, vy, vz, r});
                        if (r < pair.rep_cutoff)
                            rep += (a == b ? .5 : 1.) * rep_3ob(pair, r);
                        if (r > sk)
                            continue;
                        fill_sk_block_3ob(ea, eb, za, zb, vx, vy, vz, r, ht, st, 0, 4);
                        for (int l = 0; l < ea.n_ao; ++l)
                        {
                            for (int m = 0; m < eb.n_ao; ++m)
                            {
                                const int p = offset[a] + l;
                                const int q = offset[b] + m;
                                h(p, q) += ht(l, 4 + m);
                                s(p, q) += st(l, 4 + m);
                                if (a != b)
                                {
                                    h(q, p) = h(p, q);
                                    s(q, p) = s(p, q);
                                }
                            }
                        }
                    }
                }
            }
            reverse.gamma = forward.gamma;
        }
    }
    if (invalid)
        throw std::invalid_argument("DFTB3: coincident periodic atoms");
    return rep;
}

void Dftb3Lattice::add_forces(const std::vector<double>& q, AccReal* fx, AccReal* fy, AccReal* fz)
{
    for (auto& v : field)
        std::ranges::fill(v, 0.);
    points.add_gradient(q.data(), field[0].data(), field[1].data(), field[2].data(), nullptr);
    AccReal* out[] = {fx, fy, fz};
    for (std::size_t a = 0; a < q.size(); ++a)
    {
        for (std::size_t b = a + 1; b < q.size(); ++b)
        {
            const auto& g = gradients[a * q.size() + b];
            const auto& reverse = gradients[b * q.size() + a];
            for (int d = 0; d < 3; ++d)
            {
                const double f = q[a] * q[b] * (g.radial[d] + (q[a] * g.cubic[d] + q[b] * reverse.cubic[d]) / 3.);
                field[d][a] += f;
                field[d][b] -= f;
            }
        }
        for (int d = 0; d < 3; ++d)
            out[d][a] += field[d][a] * units::kHartreePerBohrInEvPerAngstrom;
    }
}
} // namespace ATV::cpu::semiempirical::internal
