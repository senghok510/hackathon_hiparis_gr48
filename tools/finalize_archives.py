"""Fingerprint and create full and lightweight local ZIPs; never upload them."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def include_light(p):
    rel = p.relative_to(ROOT)
    if rel.parts[0] in ['src', 'docs', 'configs', 'results', 'tools']:
        return True
    if rel.parts[0] == 'archive':
        return p.suffix in ['.py', '.md', '.ipynb', '.json', '.txt', '.sh', '.png', '.csv'] and p.stat().st_size < 2_000_000
    if rel.parts[0] == 'verification':
        return p.stat().st_size < 2_000_000 and p.suffix in ['.json', '.log']
    return rel.name in ['README.md', 'requirements-core.txt', 'requirements-optional.txt']


def main():
    omitted = []
    manifest_path = ROOT/'verification/source_copy_manifest.json'
    source = json.loads(manifest_path.read_text())
    retained = []
    for row in source:
        p = ROOT/row['package']
        if p.exists():
            assert sha(p) == row['sha256'], row['package']
            retained.append(row)
        else:
            omitted.append(dict(package=row['package'], reason='Standalone NRC lexicon omitted; official direct-download helper provided'))
    manifest_path.write_text(json.dumps(retained, indent=2))
    (ROOT/'verification/intentional_omissions.json').write_text(json.dumps(omitted, indent=2))
    files = [p for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
             and not p.name.endswith('.part') and p.name not in ['file_manifest.json', 'SHA256SUMS', 'archives.json']]
    records = [dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    (ROOT/'verification/file_manifest.json').write_text(json.dumps(records, indent=2))
    (ROOT/'SHA256SUMS').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in records))
    files += [ROOT/'verification/file_manifest.json', ROOT/'SHA256SUMS']
    paths = [('full', ROOT.parent/(ROOT.name+'_full.zip')), ('code_and_paper', ROOT.parent/(ROOT.name+'_code_and_paper.zip'))]
    archives = []
    for kind, target in paths:
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
            if kind == 'code_and_paper':
                z.writestr(ROOT.name+'/THIS_ARCHIVE.txt',
                    'This is the small code-and-paper companion. Large data, models, full predictions and raw inputs are omitted. '
                    'Use the full ZIP or original full handover folder to run final-model reproduction. '
                    'The full package contains complete final-head feature exports even though the upstream token checkpoint is unavailable.\n')
            for p in files:
                if kind == 'code_and_paper' and not include_light(p):
                    continue
                compression = zipfile.ZIP_STORED if p.suffix in ['.gz', '.parquet', '.npz'] else zipfile.ZIP_DEFLATED
                z.write(p, str(Path(ROOT.name)/p.relative_to(ROOT)), compress_type=compression)
        with zipfile.ZipFile(target) as z:
            bad = z.testzip()
            assert bad is None, bad
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
            count = len(z.infolist())
        archives.append(dict(kind=kind, file=target.name, bytes=target.stat().st_size, sha256=sha(target), entries=count, crc_verified=True))
        print(json.dumps(archives[-1]), flush=True)
    (ROOT/'verification/archives.json').write_text(json.dumps(archives, indent=2))


if __name__ == '__main__':
    main()
