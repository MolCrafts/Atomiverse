#pragma once

#include <vector>

namespace ATV::cpu
{
class Frame;
class ReplicaSet;

namespace internal
{
// Whole-atom Cartesian projection. A dense band needs no index array.
// Each user rebuilds its map at setup, after establishing row correspondence.
class BandRows
{
  public:
    void build(const Frame& start, const Frame& end, bool wrap = false);
    void build(const ReplicaSet& band);
    [[nodiscard]] int size() const { return count_; }
    [[nodiscard]] int operator[](int j) const { return mobile_.empty() ? j : mobile_[j]; }

    // Physical reactions must not reach a projected force snapshot.
    void clear_reactions(Frame& image) const;

    // The output starts as a copy of the first image, including fixed bits.
    void interpolate(Frame& out, const Frame& start, const Frame& end, double t) const;

  private:
    void validate(const Frame& start, const Frame& other, bool wrap) const;
    int count_ = 0;
    std::vector<int> mobile_;
};
} // namespace internal
} // namespace ATV::cpu
