"""Restore the archived runs locally. Python 3.11+, standard library only."""
from pathlib import Path, PurePosixPath
from hashlib import sha256
from tempfile import TemporaryFile
from zipfile import ZipFile
import shutil

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
DEST = ROOT / 'code' / 'wdpx' / 'paper_out'

def unpack(stream):
    with ZipFile(stream) as z:
        for entry in z.infolist():
            path = PurePosixPath(entry.filename)
            target = DEST / path
            if path.is_absolute() or '..' in path.parts or not target.resolve().is_relative_to(DEST.resolve()):
                raise ValueError(entry.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        print(f'Restored {len(z.infolist())} files')

def main():
    if DEST.exists():
        raise SystemExit(f'{DEST} already exists. Use a fresh checkout to restore again.')
    expected = {}
    for line in (DATA / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        h, name = line.split('  ', 1)
        if sha256((DATA / name).read_bytes()).hexdigest() != h:
            raise ValueError(f'Invalid data part {name}')
        expected[name] = h
    print('Data checksums match.')
    DEST.mkdir()
    for series in ('inst', 'ext'):
        with TemporaryFile(dir=DEST) as stream:
            for name in sorted(expected):
                if name.startswith(series + '.zip.'):
                    with (DATA / name).open('rb') as part:
                        shutil.copyfileobj(part, stream, 1024 * 1024)
            stream.seek(0)
            unpack(stream)
    unpack(DATA / 'runs.zip')
    for group, n in [('inst',21), ('ext',21), ('res',1650), ('res_rls',154), ('vcg',327), ('work',18)]:
        if len(list((DEST/group).iterdir())) != n:
            raise ValueError(f'Unexpected file count in {group}')
    print('Ready:', DEST)

if __name__ == '__main__':
    main()
