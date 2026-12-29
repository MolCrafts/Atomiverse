"""Applied-potential work for local electrode simulations."""

from atomiverse._binding import backend_type


def ChargingWork(electrode_types, potential_V, *, device: str = "cpu"):
    """Add −Σ Ψq [eV] to a local Evaluate or MD run in metal units.

    Match the driver's device. Pair unique atoms.type_id values with potentials
    in volts. Each evaluation reads current charges in e, ignores unlisted
    types and leaves charges, forces and virial unchanged. Read last_work
    after run() or use frame.meta["energy_charging_work"].
    """
    return backend_type(device, "ChargingWork", "_CudaChargingWork")(electrode_types, potential_V)
