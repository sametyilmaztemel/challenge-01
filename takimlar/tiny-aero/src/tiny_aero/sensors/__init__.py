"""Sensor providers: live ICM-20948 over spidev, CSV replay and a synthetic generator.

All providers yield :class:`tiny_aero.contracts.SensorSample` in SI units and expose
``is_live`` so that downstream code (and reports) can never confuse replayed or synthetic
data with a real hardware measurement.
"""

from .base import SensorError, SensorProvider, SensorStats
from .csv_replay import CsvReplayProvider
from .icm20948_spi import (
    Icm20948Config,
    Icm20948Provider,
    SpidevTransport,
    SpiTransport,
)
from .synthetic import SYNTHETIC_MODES, SyntheticConfig, SyntheticProvider

__all__ = [
    "SensorError",
    "SensorProvider",
    "SensorStats",
    "CsvReplayProvider",
    "Icm20948Config",
    "Icm20948Provider",
    "SpiTransport",
    "SpidevTransport",
    "SYNTHETIC_MODES",
    "SyntheticConfig",
    "SyntheticProvider",
]
