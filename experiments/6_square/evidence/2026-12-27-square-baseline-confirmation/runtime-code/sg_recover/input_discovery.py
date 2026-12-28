"""Dependency-free inventory and rejection reasons before any GPU setup."""
import json
from pathlib import Path


def discover_inputs(root,policy_sha,scores_sha):
    root=Path(root);names=('dataset','policy','scores','calibration')
    matches={name:[] for name in names};observed=[];warnings=[]
    def read(path):
        try:
            value=json.loads(path.read_text(encoding='utf-8'))
            return value if isinstance(value,dict) else {}
        except (OSError,ValueError) as error:
            warnings.append(dict(path=str(path),error=type(error).__name__));return {}
    for path in sorted(root.rglob('manifest.json')):
        value=read(path)
        if value.get('kind')=='selective_official_demonstration_preparation':
            exists=(path.parent/'can/ph/image_abs.hdf5').is_file() and (path.parent/'splits/can.json').is_file()
            ready=value.get('status')=='prepared' and exists
            observed.append(dict(role='dataset',path=str(path.parent),accepted=ready,reason='prepared Dataset with Can file/split' if ready else 'Dataset status or Can file/split missing'))
            if ready:matches['dataset'].append(str(path.parent.resolve()))
    for path in sorted(root.rglob('checkpoints.json')):
        value=read(path);best=value.get('best',{})
        if not isinstance(best,dict):continue
        ready=best.get('sha256')==policy_sha and (path.parent/'best.pt').is_file()
        observed.append(dict(role='policy',path=str(path.parent),accepted=ready,step=best.get('step'),
            advertised_sha256=best.get('sha256'),reason='selected policy and weight file found' if ready else 'wrong checkpoint identity or best.pt absent; a report ZIP has no weights'))
        if ready:matches['policy'].append(str(path.parent.resolve()))
    for path in sorted(root.rglob('summary.json')):
        value=read(path)
        if 'score_models_sha256' in value:
            ready=value.get('score_models_sha256')==scores_sha and (path.parent/'score-models.pt').is_file()
            observed.append(dict(role='scores',path=str(path.parent),accepted=ready,advertised_sha256=value.get('score_models_sha256'),
                reason='selected scores and weight file found' if ready else 'wrong score identity or score-models.pt absent'))
            if ready:matches['scores'].append(str(path.parent.resolve()))
        if value.get('kind')=='can_calibration' or (path.parent/'band.npz').exists():
            identity=value.get('identity',{});identity=identity if isinstance(identity,dict) else {}
            ready=(value.get('status')=='completed_calibration' and identity.get('policy_checkpoint_sha256')==policy_sha
                and identity.get('score_models_sha256')==scores_sha and (path.parent/'band.npz').is_file())
            observed.append(dict(role='calibration',path=str(path.parent),accepted=ready,status=value.get('status'),
                reason='completed calibration with matching identities and band' if ready else 'wrong/incomplete calibration identity or band.npz absent'))
            if ready:matches['calibration'].append(str(path.parent.resolve()))
    for name in names:matches[name]=sorted(set(matches[name]))
    states={name:('ready' if len(matches[name])==1 else 'missing' if not matches[name] else 'ambiguous') for name in names}
    return dict(kind='recovery_input_discovery',ready=all(v=='ready' for v in states.values()),states=states,matches=matches,
        observed=observed,warnings=warnings[:100],mounted_roots=[str(p) for p in sorted(root.iterdir())] if root.is_dir() else [],
        zip_files=[str(p) for p in sorted(root.rglob('*.zip'))],
        hints=dict(dataset='Attach prepared SG-Recover Demonstrations',policy='Attach FULL SG-10 version 3 output; old SG-08 is not the selected policy',
            scores='Attach FULL SG-09 fitted-score output, not its small report',calibration='Attach completed alarm-calibration output with band.npz and summary.json; appearance notebook output does not contain a band'),
        note='Discovery checks metadata/file presence only. Full file hashes and calibration separation are checked later. Archives must be unpacked or attached as saved notebook outputs; they are not silently accepted as weight directories.')
