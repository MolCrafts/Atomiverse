#include "gfn2_lattice.h"
#include "atomiverse/core/internal/special_functions.h"
#include <cmath>
#include <limits>
#include <stdexcept>
namespace ATV::cpu::semiempirical::internal
{
// Reciprocal hemisphere, so that each weight includes both signs.
// w3 follows from the Gaussian integral representation of r^-3.
// At fixed fractional coordinates d(w3)/dε = w GG^T - w3 I.
Wave Gfn2Lattice::wave(Triple g, double alpha, double volume)
{
    const double k2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    const double x = k2 / (4 * alpha * alpha);
    const double pref = 4 * units::pi / volume;
    const double w = 2 * pref * std::exp(-x) / k2;
    return {g, w, pref * detail::exponential_integral_e1(x), w * (2 / k2 + 0.5 / (alpha * alpha))};
}

Gfn2Lattice::Gfn2Lattice(const Box& box, int atoms, double angstrom) : angstrom_(angstrom), n_(atoms) { prepare(box); }

void Gfn2Lattice::prepare(const Box& box)
{
    if (!(box.volume() > 0) || !std::isfinite(box.volume()) || box.periodic() != std::array<bool, 3>{true, true, true})
        throw std::invalid_argument("GFN2 lattice needs a finite three-dimensional periodic cell");
    reciprocal(box, true);
}

std::span<const Image> Gfn2Lattice::dispersion_row(int i)
{
    short_row_.clear();
    row(i, 25., [&](const Image& image) {
        if (short_row_.size() == short_row_.capacity())
            throw std::logic_error("GFN2: image row exceeds the lattice bound");
        short_row_.push_back(image);
    });
    return short_row_;
}

void Gfn2Lattice::update(const LaunchContext& ctx)
{
    list_ = ctx.runtime.md.full_pair_list;
    owners_ = ctx.runtime.md.image_owner;
    xyz_ = {ctx.frame.span(kAtom_x).data(), ctx.frame.span(kAtom_y).data(), ctx.frame.span(kAtom_z).data()};
    if (!list_ || ctx.frame.nlocal() != n_ || list_->inum != n_ ||
        !(list_->cutoff * angstrom_ >= range / units::kAngstromInBohr))
    {
        throw std::runtime_error("GFN2 lattice requires a registered full NeighborList covering 50 Bohr");
    }
    if (ctx.frame.nghost() && (!owners_ || ctx.runtime.md.image_owner_rows != ctx.frame.n_total()))
    {
        throw std::runtime_error("GFN2 lattice needs the single-process image owner map");
    }
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b)
        {
            if (ctx.frame.box.cell()(a, b) != cell_(a, b))
            {
                reciprocal(ctx.frame.box, false);
                return;
            }
        }
    }
}

void Gfn2Lattice::reciprocal(const Box& run_box, bool reserve)
{
    constexpr double bohr = units::kAngstromInBohr;
    const Box box(run_box.cell() * angstrom_, run_box.periodic());
    const double volume = box.volume() * bohr * bohr * bohr;
    // Balance real and reciprocal Gaussian extents, with the short-range
    // correction sphere setting the lower bound on alpha.
    const double alpha = std::max(0.125, std::sqrt(units::pi) / std::cbrt(volume));
    const double cutoff = 10.5 * alpha;
    const auto lengths = box.lengths();
    using Limits = std::array<int, 3>;
    Limits charge{};
    Limits moments{};
    Limits n{};
    std::size_t images = n_;
    const std::size_t padding = reserve ? 1U : 0U;
    const auto shells = [](double x) {
        if (!(x >= 0 && x < std::numeric_limits<int>::max() / 2. - 2))
            throw std::length_error("GFN2: invalid lattice extent");
        return static_cast<int>(std::ceil(x));
    };
    for (int d = 0; d < 3; ++d)
    {
        const double height = box.face_height(d) * bohr;
        charge[d] = shells(40. / height);
        moments[d] = shells(100. / height);
        n[d] = shells(cutoff * lengths[d] * bohr / (2 * units::pi));
        // The projection of the 25 Bohr sphere spans at most this many
        // integer translations per atom. Allow one extra layer at setup.
        const auto width = static_cast<std::size_t>(shells(50. / height)) + 1 + padding;
        if (images > short_row_.max_size() / width)
            throw std::length_error("GFN2: too many lattice images");
        images *= width;
    }

    // Preflight every buffer before changing any live grid. Reserve one
    // extra shell on each face for continuous cell motion within a run.
    const auto grid = [padding](const Limits& limit) {
        std::size_t size = 1;
        for (int extent : limit)
        {
            const auto width = 2 * (static_cast<std::size_t>(extent) + padding) + 1;
            if (size > std::numeric_limits<std::size_t>::max() / width)
                throw std::length_error("GFN2: lattice grid overflow");
            size *= width;
        }
        return size;
    };
    const auto ensure = [reserve](auto& buffer, std::size_t size) {
        if (reserve)
        {
            buffer.reserve(size);
        }
        else if (size > buffer.capacity())
        {
            throw std::length_error("GFN2: cell exceeds prepared lattice capacity, restart the run with this cell");
        }
    };
    ensure(origins_, 27);
    ensure(charge_, grid(charge));
    ensure(moments_, grid(moments));
    ensure(waves_, grid(n) / 2);
    ensure(short_row_, images);
    cell_ = run_box.cell();
    volume_ = volume;
    alpha_ = alpha;
    const auto translations = [&](const Limits& limit, std::vector<Triple>& output) {
        output.clear();
        for (int i = -limit[0]; i <= limit[0]; ++i)
        {
            for (int j = -limit[1]; j <= limit[1]; ++j)
            {
                for (int k = -limit[2]; k <= limit[2]; ++k)
                {
                    const auto r =
                        box.to_cartesian({static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
                    output.push_back({r[0] * bohr, r[1] * bohr, r[2] * bohr});
                }
            }
        }
    };
    translations({1, 1, 1}, origins_);
    translations(charge, charge_);
    translations(moments, moments_);
    waves_.clear();
    const auto recip = box.recip_cell() * (1 / bohr);
    for (int i = 0; i <= n[0]; ++i)
    {
        for (int j = i == 0 ? 0 : -n[1]; j <= n[1]; ++j)
        {
            for (int k = i == 0 && j == 0 ? 1 : -n[2]; k <= n[2]; ++k)
            {
                const auto g = recip * Vec3{static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)};
                if (g.norm_squared() <= cutoff * cutoff)
                {
                    waves_.push_back(wave({g[0], g[1], g[2]}, alpha_, volume_));
                }
            }
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal
