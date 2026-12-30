#pragma once

#include <array>
#include <random>
#include <span>
#include <vector>

#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

namespace ATV::cpu::mc::internal
{
Vec3 mic(const Box& box, Vec3 delta);
Vec3 rotate(const Vec3& v, const Vec3& axis, double cos_angle, double sin_angle);
Vec3 gaussian_vector(std::mt19937_64& rng, double sigma);
void write_displacement(Frame& frame, std::span<const int> rows, std::span<const Vec3> displacements,
                        std::span<const Vec3> original, std::span<const std::array<ImageInt, 3>> original_images);
void record_displacement(Frame& frame, Transaction& txn, std::span<const int> rows, std::span<const Vec3> original,
                         std::vector<Vec3>& points, std::vector<std::array<ImageInt, 3>>& images);
} // namespace ATV::cpu::mc::internal
