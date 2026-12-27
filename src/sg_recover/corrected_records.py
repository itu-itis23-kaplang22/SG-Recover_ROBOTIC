"""Plans for the seven-method Can comparison with corrected disturbances (decision 0009)."""
from dataclasses import asdict

from .corrected_disturbances import CorrectedDisturbances
from .extended_records import make_protocol as extended_protocol

REPAIRED = ('object_displacement', 'gripper_open')
FIRST_SEED = dict(repair=50000, main=56000)


def make_protocol(*, mode='repair', seeds_per_condition=5, max_hours=4., workers=2, source_hashes=None):
    """``repair``: the two corrected conditions on notebook 17's starts. ``main``: all five on new starts."""
    if mode not in FIRST_SEED: raise ValueError('Choose repair or main before inspecting outcomes')
    protocol = extended_protocol(mode='main', seeds_per_condition=seeds_per_condition, max_hours=max_hours,
                                 workers=workers, source_hashes=source_hashes)
    settings = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(CorrectedDisturbances()).items()}
    first = FIRST_SEED[mode]
    protocol.update(kind='can_corrected_disturbances_v1', mode=mode, scope=f'can_corrected_disturbances_{mode}', disturbances=settings,
                    conditions=[c for c in protocol['conditions'] if mode == 'main' or c in REPAIRED],
                    seeds=list(range(first, first+seeds_per_condition)))
    return protocol
