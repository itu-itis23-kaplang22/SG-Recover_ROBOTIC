"""Plans for the seven-method Can comparison with corrected disturbances (decision 0009)."""
from dataclasses import asdict

from .corrected_disturbances import CorrectedDisturbances
from .extended_records import make_protocol as extended_protocol

REPAIRED = ('object_displacement', 'gripper_open')
FIRST_SEED = dict(repair=50000, main=56000, ablations=60000)


def make_protocol(*, mode='repair', seeds_per_condition=5, max_hours=4., workers=4, source_hashes=None):
    """``repair``: the two corrected conditions on notebook 17's starts. ``main``: all five on new starts.
    ``ablations``: notebook 19's twelve variants and starts, all five conditions."""
    if mode not in FIRST_SEED: raise ValueError('Choose repair, main or ablations before inspecting outcomes')
    if type(workers) is not int or not 1 <= workers <= 12: raise ValueError('Use 1 to 12 workers')
    protocol = extended_protocol(mode='ablations' if mode == 'ablations' else 'main', seeds_per_condition=seeds_per_condition, max_hours=max_hours,
                                 workers=1, source_hashes=source_hashes)
    settings = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(CorrectedDisturbances()).items()}
    first = FIRST_SEED[mode]
    protocol.update(workers=workers, kind='can_corrected_disturbances_v1', mode=mode, scope=f'can_corrected_disturbances_{mode}', disturbances=settings,
                    conditions=[c for c in protocol['conditions'] if mode != 'repair' or c in REPAIRED],
                    seeds=list(range(first, first+seeds_per_condition)))
    return protocol
