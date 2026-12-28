"""Strict artifact gates for a real-policy recovery pilot; no Torch import."""
import json
import math
from pathlib import Path
from sg_recover.training_records import file_sha256

POLICY_SHA256='2fca531c8ca0046e6151a473113e090d6084a35de506e284c9b469dfe52c9efd'
SCORES_SHA256='25aa9df3f3070187b6bf09ce6a448f8f2fe0cad6f20a2f925a65c67e26802b30'


def verify_calibration(folder,policy_sha,score_sha,settings,seeds):
    folder=Path(folder);summary=json.loads((folder/'summary.json').read_text())
    if summary.get('status')!='completed_calibration':raise ValueError('A completed real-policy calibration is required')
    identity=summary['identity']
    if (identity['policy_checkpoint_sha256']!=policy_sha or identity['score_models_sha256']!=score_sha
            or identity['policy_settings']!=settings):raise ValueError('Calibration belongs to a different policy, score or sampler')
    if file_sha256(folder/'band.npz')!=summary['band_sha256']:raise ValueError('Band hash mismatch')
    shape,quantile=summary['shape_seeds'],summary['quantile_seeds']
    if (len(shape)!=100 or len(quantile)!=100 or len(set(shape+quantile))!=200
            or set(seeds)&set(shape+quantile)):raise ValueError('Expected disjoint 100/100 successful calibration and separate pilot seeds')
    if summary.get('alpha')!=.05 or summary.get('band_quantile') is None or not math.isfinite(summary['band_quantile']):
        raise ValueError('Expected a finite alpha=.05 calibration band')
    return summary
