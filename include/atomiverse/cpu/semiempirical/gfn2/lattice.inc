    [[nodiscard]] bool provides_system_stress() const override { return boundary_ == DftbBoundary::lattice; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override
    {
        return provides_system_stress() ? this : nullptr;
    }
    // Plan compilation precedes the Frame. Require a full list and check
    // its physical coverage when the length unit is known.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
