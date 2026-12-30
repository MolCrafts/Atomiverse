#include "atomiverse/cpu/potentials/gb_n2.h"
#include "internal/gb_obc.h"

namespace ATV::cpu
{
GbN2::GbN2(std::vector<double> radii, std::vector<double> scales, std::vector<double> alpha, std::vector<double> beta,
           std::vector<double> gamma, Mode mode, std::optional<double> cutoff, double solute, double solvent, bool ace)
    : model_{mode, cutoff, solute, solvent, ace}
{
    if (mode != Mode::NoCutoff && mode != Mode::CutoffNonPeriodic && mode != Mode::CutoffPeriodic)
        throw std::invalid_argument("GbN2: unknown cutoff mode");
    if ((mode == Mode::NoCutoff) == cutoff.has_value() || (cutoff && (!std::isfinite(*cutoff) || *cutoff <= 0)))
        throw std::invalid_argument("GbN2: supply a positive finite cutoff only for cutoff modes");
    if (!std::isfinite(solute) || solute <= 0 || !std::isfinite(solvent) || solvent <= 0)
        throw std::invalid_argument("GbN2: supply finite positive dielectrics");
    model_.dielectric_difference = 1 / solvent - 1 / solute;
    for (const auto* column : {&radii, &scales, &alpha, &beta, &gamma})
    {
        if (column->empty() || column->size() != radii.size() ||
            !std::ranges::all_of(*column, [](double v) { return std::isfinite(v); }))
            throw std::invalid_argument("GbN2: supply a finite radius, screen, alpha, beta and gamma for each type");
    }
    types_.reserve(radii.size());
    for (size_t i = 0; i < radii.size(); ++i)
        types_.push_back({radii[i], scales[i], alpha[i], beta[i], gamma[i]});
}

std::vector<double> GbN2::parameters(double Type::* field) const
{
    std::vector<double> values(types_.size());
    std::ranges::transform(types_, values.begin(), field);
    return values;
}

void GbN2::build(const BuildContext& ctx)
{
    const auto& u = ctx.runtime.units;
    const double angstrom = u.length_from_angstrom(1);
    inv_angstrom_ = 1 / angstrom;
    const double nm = u.length_from_angstrom(10);
    const double kj = 1000 / (units::avogadro * u.physical().energy().scale);

    std::vector<double> grid;
    for (auto& a : types_)
    {
        if (a.radius < u.length_from_angstrom(1) || a.radius > u.length_from_angstrom(2))
            throw std::invalid_argument("GbN2: intrinsic radius must be in [0.1, 0.2] nm");
        a.offset = a.radius - 0.0195141 * nm;
        a.scaled = a.screen * a.offset;
        const double surface = a.radius / nm + 0.14;
        a.area_energy = model_.ace ? 28.3919551 * kj * surface * surface : 0;
        grid.push_back(a.radius);
    }
    std::ranges::sort(grid);
    grid.erase(std::ranges::unique(grid).begin(), grid.end());
    radius_ids_.clear();
    for (const auto& a : types_)
        radius_ids_.push_back(std::ranges::lower_bound(grid, a.radius) - grid.begin());
    stride_ = grid.size();
    necks_.clear();
    necks_.reserve(stride_ * stride_);
    for (double ri : grid)
    {
        for (double rj : grid)
            necks_.emplace_back(ri, rj, angstrom, 0.826836);
    }
    internal::ObcWalk::build(*this, "GbN2", ctx);
}

void GbN2::launch(const LaunchContext& ctx) { internal::ObcWalk::launch<internal::GbModel::Neck2>(*this, ctx); }
} // namespace ATV::cpu
