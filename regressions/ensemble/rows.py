"""Ensemble samplers in pytest collection order."""

from . import dynamics, monte_carlo, replica_exchange, ring_polymer

ROWS = dynamics.ROWS + ring_polymer.ROWS + replica_exchange.ROWS + monte_carlo.ROWS
