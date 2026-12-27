// Independent random tape for two stages, K=2. No Atomiverse dependency.
#include <iomanip>
#include <iostream>
#include <random>

int main() {
    std::mt19937_64 rng(191);
    std::uniform_int_distribution<std::size_t>(0, 0)(rng);
    std::uniform_real_distribution<double> uniform;
    std::cout << std::setprecision(17);
    for (int stage = 1; stage <= 2; ++stage) {
        for (int k = stage - 1; k < 4; ++k) {
            std::normal_distribution<double> normal;
            std::cout << normal(rng) << ' ' << normal(rng) << ' ' << normal(rng)
                      << '\n';
            if (k == 2)
                std::cout << uniform(rng) << '\n';
        }
    }
    std::cout << uniform(rng) << '\n';
}
