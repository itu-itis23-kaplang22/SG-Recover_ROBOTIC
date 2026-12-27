"""Square report snapshots recognize both per-episode and per-seed video records."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED


def snapshot_archive(run_root,destination):
    run_root,destination=Path(run_root),Path(destination)
    temporary=destination.with_name(destination.name+'.partial');inventory=[];videos=0
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=1) as archive:
        for path in sorted(run_root.rglob('*')):
            if not path.is_file() or any(part in ('.cache','__pycache__') for part in path.parts):continue
            if path.suffix in ('.pt','.zip','.partial','.pyc') or path.name=='archive-inventory.json':continue
            if path.suffix=='.mp4':
                records=[path.parent/'episode.json',path.with_suffix('.json'),
                         path.parent.parent/'episodes'/(path.stem+'.json')]
                closed=False
                for record in records:
                    if record.is_file():
                        try:value=json.loads(record.read_text(encoding='utf-8'))
                        except (OSError,ValueError):continue
                        if isinstance(value,dict) and value.get('status') in ('completed','error'):
                            closed=True;break
                if not closed:continue
                videos+=1
            data=path.read_bytes();relative=path.relative_to(run_root).as_posix()
            archive.writestr(relative,data)
            inventory.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        archive.writestr('archive-inventory.json',json.dumps(inventory,indent=2)+'\n')
    temporary.replace(destination)
    print('Archived finalized Square videos:',videos)
    return len(inventory)
