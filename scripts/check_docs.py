"""Check local Markdown links and notebook structure/syntax without cloud execution."""

import argparse
import ast
import json
from pathlib import Path
import re


def check(root):
    documents = list(root.glob('*.md'))
    for folder in ('docs', 'experiments'):
        documents.extend((root/folder).rglob('*.md'))
    broken = []
    for path in documents:
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            relative = target.split('#')[0]
            if relative and not (path.parent/relative).exists():
                broken.append({'document': str(path.relative_to(root)), 'target': target})
    notebooks, code_cells = 0, 0
    for path in sorted((root/'experiments').glob('*/notebooks/*.ipynb')):
        notebook = json.loads(path.read_text(encoding='utf-8'))
        if notebook['nbformat'] != 4:
            raise ValueError(f'Unsupported notebook format: {path.name}')
        ids = [cell['id'] for cell in notebook['cells']]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate notebook cell IDs: {path.name}')
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                source = cell['source']
                source = ''.join(source) if isinstance(source, list) else source
                ast.parse(source, filename=path.name)
                code_cells += 1
        notebooks += 1
    result = dict(documents=len(documents), broken_local_links=broken,
                  notebooks=notebooks, notebook_code_cells=code_cells,
                  cloud_execution_verified=False)
    print(json.dumps(result, indent=2))
    return 1 if broken else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    raise SystemExit(check(parser.parse_args().root))
