#pragma once
#include "atomiverse/core/electrode_neutrality.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda::md
{
/// @brief Dense Gaussian Born–Oppenheimer electrode minimum on one GPU.
/// build() bakes the parameters into the device state, so every setter throws
/// std::logic_error between build and destroy. Register at pre_force before charge consumers.
/// Register each owned kAtom_type once across both control modes. All sites
/// of that type form one group. Duplicate or absent types fail at build.
/// Prescribed totals override neutrality. Site tags fix membership at build.
/// Use set_rebuild_matrix_every_step(true) for moving electrodes or a changing cell.
class ConstPotBO : public Component
{
  public:
    /// @brief Set the default Gaussian width.
    /// @param eta Inverse length [1/Å].
    explicit ConstPotBO(double eta);
    ~ConstPotBO() override;
    ConstPotBO(const ConstPotBO&) = delete;
    ConstPotBO& operator=(const ConstPotBO&) = delete;
    ConstPotBO& operator=(ConstPotBO&&) = delete;
    ConstPotBO(ConstPotBO&&) noexcept;
    /// @brief Add a constant-potential group.
    /// @param type Frame type ID.
    /// @param psi Applied potential [run potential].
    void add_electrode(int type, double psi);
    /// @brief Set a group-specific width.
    /// @param type Frame type ID.
    /// @param psi Applied potential [run potential].
    /// @param width Inverse length [1/Å].
    void add_electrode(int type, double psi, double width);
    /// @brief Prescribe a group total instead of a potential.
    /// @param type Frame type ID.
    /// @param q Finite group charge [e].
    void add_electrode_charge(int type, double q);
    [[nodiscard]] std::string name() const override { return "const_pot_bo"; }
    [[nodiscard]] bool updates_owned_charges() const override { return true; }
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }
    void build(const BuildContext& /*ctx*/) override;
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    void launch(const LaunchContext& /*ctx*/) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    /// @brief Last group charge.
    /// @param g Registration index.
    /// @return Total [e].
    [[nodiscard]] double total_charge(size_t g) const { return totals_.at(g); }
    /// @brief Last applied or solved group potential.
    /// @param g Registration index.
    /// @return Potential [run potential].
    [[nodiscard]] double electrode_potential(size_t g) const { return groups_.at(g).psi; }
    /// @return Last minus first group potential [run potential].
    [[nodiscard]] double delta_psi() const { return groups_.size() < 2 ? 0 : groups_.back().psi - groups_.front().psi; }
    /// @return Absolute last group charge per potential difference.
    [[nodiscard]] double capacitance() const;
    /// @return Absolute net electrode charge [e].
    [[nodiscard]] double neutrality_residual() const;
    /// @return Neutrality target [e].
    [[nodiscard]] double neutrality_target() const { return target_; }
    /// @return Maximum raw stationarity residual [run energy/e].
    [[nodiscard]] double solve_residual() const { return residual_; }
    /// @return Number of electrode sites.
    [[nodiscard]] int n_electrode() const { return static_cast<int>(q_.size()); }
    /// @return Site charges in tag order [e].
    [[nodiscard]] const std::vector<double>& charges() const { return q_; }

    /// @return Default inverse width [1/Å].
    [[nodiscard]] double eta() const noexcept { return eta_; }
    /// @brief Choose the charge constraint of the fixed-potential groups.
    /// @param neutrality Constraint on the sum of the site charges.
    void set_neutrality(ATV::md::ElectrodeNeutrality neutrality);
    /// @return Charge constraint, `Electrodes` by default.
    [[nodiscard]] ATV::md::ElectrodeNeutrality neutrality() const noexcept { return neutrality_; }
    /// @brief Add the point-ion forces to the electrode sites.
    /// @param write Whether to add them, default false.
    void set_write_electrode_forces(bool write);
    /// @return Whether the point-ion forces act on the electrode sites.
    [[nodiscard]] bool write_electrode_forces() const noexcept { return write_electrode_forces_; }
    /// @brief Set the half-range of the explicit xy image sum.
    /// @param range Cells on each side, 0 for the minimum image (default).
    void set_xy_image_range(int range);
    /// @return Half-range of the explicit xy image sum.
    [[nodiscard]] int xy_image_range() const noexcept { return xy_image_range_; }
    /// @brief Recompute the factors on every launch, for sites that move.
    /// @param rebuild Default false: the electrodes are frozen.
    void set_rebuild_matrix_every_step(bool rebuild);
    /// @return Whether every launch computes the factors.
    [[nodiscard]] bool rebuild_matrix_every_step() const noexcept { return rebuild_matrix_every_step_; }
    /// @brief Set the uniform field in the potential of the sites.
    /// @param Ex Field along x [run field].
    /// @param Ey Field along y [run field].
    /// @param Ez Field along z [run field].
    void set_field(double Ex, double Ey, double Ez);
    [[nodiscard]] double Ex() const noexcept { return Ex_; } ///< Field along x [run field].
    [[nodiscard]] double Ey() const noexcept { return Ey_; } ///< Field along y [run field].
    [[nodiscard]] double Ez() const noexcept { return Ez_; } ///< Field along z [run field].
    /// @brief Harden the electrodes with one site density.
    /// @param l_tf Screening length [Å], 0 for the perfect metal.
    /// @param site_density Density [1/Å³], > 0 unless `l_tf` is 0.
    void set_thomas_fermi(double l_tf, double site_density);
    /// @brief Harden the electrodes with one volume for each site.
    /// @param l_tf Screening length [Å], >= 0.
    /// @param site_volume Volumes by initial Frame row [Å³].
    void set_thomas_fermi(double l_tf, std::vector<double> site_volume);
    /// @return Screening length [Å].
    [[nodiscard]] double l_tf() const noexcept { return l_tf_; }
    /// @return Common site density [1/Å³], 0 with site volumes.
    [[nodiscard]] double site_density() const noexcept { return site_density_; }
    /// @return Volumes by initial Frame row [Å³], empty with a common density.
    [[nodiscard]] const std::vector<double>& site_volume() const noexcept { return site_volume_; }

  private:
    void require_unbuilt_() const;
    double eta_;
    ATV::md::ElectrodeNeutrality neutrality_ = ATV::md::ElectrodeNeutrality::Electrodes;
    bool write_electrode_forces_ = false;
    int xy_image_range_ = 0;
    bool rebuild_matrix_every_step_ = false;
    double Ex_ = 0, Ey_ = 0, Ez_ = 0;
    double l_tf_ = 0, site_density_ = 0;
    std::vector<double> site_volume_;
    struct Group
    {
        int type = 0;
        double psi = 0;
        double eta = 0;
        bool const_charge = false;
        double q_target = 0;
    };
    std::vector<Group> groups_;
    std::vector<double> totals_, q_;
    double residual_ = 0, target_ = 0;
    struct State;
    std::unique_ptr<State> state_;
};
} // namespace ATV::cuda::md
