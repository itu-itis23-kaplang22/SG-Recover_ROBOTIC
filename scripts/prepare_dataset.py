"""Prepare selected official data on a machine with sufficient storage."""

import argparse
import hashlib
from pathlib import Path
from sg_recover.data import prepare_dataset
import sg_recover.data as implementation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tasks', nargs='+', choices=('can', 'square'), default=['can', 'square'])
    args = parser.parse_args()
    digest = hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
    result = prepare_dataset(args.output, tasks=args.tasks, implementation_sha256=digest)
    print('Preparation status:', result['status'])
    raise SystemExit(0 if result['status'] == 'prepared' else 2)
