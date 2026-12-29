#pragma once
#include <memory>
#include <string>
namespace ATV::cpu::pw
{
namespace internal
{
struct NcPotentialData;
}
/// @brief Immutable scalar projector augmented wave dataset.
class PawPseudopotential final
{
  public:
    /// @brief Read and validate a PBE dataset.
    /// @param path UPF v2 file containing partial waves and resolved augmentation functions.
    explicit PawPseudopotential(const std::string& path);
    /// @brief Nuclear charge.
    [[nodiscard]] int atomic_number() const;
    /// @brief Number of valence electrons.
    [[nodiscard]] int valence() const;

  private:
    friend class PW;
    std::shared_ptr<const internal::NcPotentialData> data_;
};
} // namespace ATV::cpu::pw
