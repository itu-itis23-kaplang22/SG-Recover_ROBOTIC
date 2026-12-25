"""One isolated appearance worker around the verified frozen-policy diagnosis."""
import argparse
import json
from pathlib import Path
import sys

from sg_recover.appearance_records import audited_appearance, explicit_render_device
from sg_recover.demo_look import recording_has_this_look


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--appearance',choices=('current','recorded'),required=True)
    known,remaining=parser.parse_known_args()
    def argument(name): return Path(remaining[remaining.index('--'+name)+1])
    output,dataset=argument('output'),argument('dataset')
    # The existing baseline creates output/artifacts itself; this sibling stores audit files.
    audit=output.parent/'appearance-audit'
    import h5py
    with h5py.File(dataset/'can/ph/image_abs.hdf5','r') as file:
        for demo in ('demo_176','demo_152','demo_35'):
            xml=file['data'][demo].attrs['model_file']
            if not recording_has_this_look(xml): raise ValueError('Source recording does not match the proposed visual intervention')
    import compare_can_policy
    sys.argv=['compare_can_policy.py',*remaining]
    import robosuite as suite
    with explicit_render_device(suite,0), audited_appearance(known.appearance=='recorded',audit): compare_can_policy.main()


if __name__=='__main__': main()
