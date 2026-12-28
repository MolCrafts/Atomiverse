#pragma once

#include <algorithm>
#include <set>
#include <stdexcept>
#include <vector>

namespace ATV::python
{

// The MD handle keeps each borrowed observer alive. Registration and
// destruction run under the GIL, outside the simulation loop.
template <class Charge>
struct ElectrodeAttachments
{
    inline static std::set<const Charge*> capturing;
    std::vector<Charge*> observers;

    ElectrodeAttachments() = default;
    ElectrodeAttachments(const ElectrodeAttachments&) = delete;
    ElectrodeAttachments& operator=(const ElectrodeAttachments&) = delete;
    ElectrodeAttachments(ElectrodeAttachments&&) = delete;
    ElectrodeAttachments& operator=(ElectrodeAttachments&&) = delete;

    void attach(Charge& observer)
    {
        if (std::ranges::find(observers, &observer) != observers.end())
            throw std::invalid_argument("ElectrodeChargeObserver already registered");
        if (observer.every_ && capturing.contains(&observer))
        {
            throw std::invalid_argument("ElectrodeChargeObserver already "
                                        "attached to another MD driver");
        }
        observers.push_back(&observer);
        if (observer.every_)
            capturing.insert(&observer);
    }

    ~ElectrodeAttachments()
    {
        for (auto* observer : observers)
            capturing.erase(observer);
    }
};

template <class Charge>
std::vector<std::vector<double>> electrode_samples(const Charge& obs)
{
    const auto& data = obs.sample_charges();
    const auto width = obs.n_electrodes();
    std::vector<std::vector<double>> rows;
    rows.reserve(obs.sample_steps().size());
    for (auto it = data.begin(); it != data.end(); it += width)
        rows.emplace_back(it, it + width);
    return rows;
}

} // namespace ATV::python
