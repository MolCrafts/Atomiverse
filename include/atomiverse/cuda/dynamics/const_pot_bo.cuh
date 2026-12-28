#pragma once
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/component/component.cuh"
#include <memory>
#include <vector>

namespace ATV::cuda::md {
/// @brief Dense Gaussian Born–Oppenheimer electrode minimum on one GPU.
/// Configure before build. Register at pre_force before charge consumers.
/// Register each owned kAtom_type once across both control modes. All sites
/// of that type form one group. Duplicate or absent types fail at build.
/// Prescribed totals override neutrality. Site tags fix membership at build.
/// Set rebuild_matrix_every_step for moving electrodes or a changing cell.
class ConstPotBO : public Component {
  public:
    /// @brief Set the default Gaussian width.
    /// @param eta Inverse length [1/Å].
    explicit ConstPotBO(double eta);
    ~ConstPotBO() override;
    ConstPotBO(ConstPotBO&&) noexcept;
    /// @brief Add a constant-potential group.
    /// @param type Frame type ID.
    /// @param psi Applied potential [run potential].
    /// @return This solver.
    ConstPotBO& add_electrode(int type, double psi) &;
    ConstPotBO add_electrode(int type, double psi) &&;
    /// @brief Set a group-specific width.
    /// @param type Frame type ID.
    /// @param psi Applied potential [run potential].
    /// @param width Inverse length [1/Å].
    /// @return This solver.
    ConstPotBO& add_electrode(int type, double psi, double width) &;
    ConstPotBO add_electrode(int type, double psi, double width) &&;
    /// @brief Prescribe a group total instead of a potential.
    /// @param type Frame type ID.
    /// @param q Finite group charge [e].
    /// @return This solver.
    ConstPotBO& add_electrode_charge(int type, double q) &;
    ConstPotBO add_electrode_charge(int type, double q) &&;
    std::string name() const override { return "const_pot_bo"; }
    bool updates_owned_charges() const override { return true; }
    ProfileCategory profile_category() const override {
        return ProfileCategory::modify;
    }
    bool graph_capturable() const override { return true; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }
    void build(const BuildContext&) override;
    void invalidate_inputs(InputChange changes,
                           const BuildContext& ctx) override;
    void launch(const LaunchContext&) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    /// @brief Last group charge.
    /// @param g Registration index.
    /// @return Total [e].
    double total_charge(size_t g) const { return totals_.at(g); }
    /// @brief Last applied or solved group potential.
    /// @param g Registration index.
    /// @return Potential [run potential].
    double electrode_potential(size_t g) const { return groups_.at(g).psi; }
    /// @return Last minus first group potential [run potential].
    double delta_psi() const {
        return groups_.size() < 2 ? 0
                                  : groups_.back().psi - groups_.front().psi;
    }
    /// @return Absolute last group charge per potential difference.
    double capacitance() const;
    /// @return Absolute net electrode charge [e].
    double neutrality_residual() const;
    /// @return Neutrality target [e].
    double neutrality_target() const { return target_; }
    /// @return Maximum raw stationarity residual [run energy/e].
    double solve_residual() const { return residual_; }
    /// @return Number of electrode sites.
    int n_electrode() const { return static_cast<int>(q_.size()); }
    /// @return Site charges in tag order [e].
    const std::vector<double>& charges() const { return q_; }
    double eta; ///< Default inverse width [1/Å].
    bool electroneutrality =
        true; ///< Project the net electrode charge unless conq.
    bool global_electroneutrality =
        false; ///< Include electrolyte charge in projection.
    bool write_electrode_forces =
        false; ///< Add point-ion forces to electrode sites only.
    int xy_image_range =
        0; ///< Explicit image radius in cells, zero selects minimum image.
    bool rebuild_matrix_every_step =
        false;                     ///< Recompute factors for moving sites.
    double Ex = 0, Ey = 0, Ez = 0; ///< External field [run field].
    double l_tf = 0,
           site_density = 0; ///< Screening length [Å] and density [1/Å³].
    std::vector<double>
        site_volume; ///< Optional volumes by initial Frame row [Å³].
  private:
    struct Group {
        int type;
        double psi;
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
