"""Materialize verified cache files with original names below a destination folder."""
import argparse
import hashlib
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List training cache prefixes and case counts')
    parser.add_argument('--prefix', help='Original workspace path from manifest.json')
    parser.add_argument('--out', type=Path, help='Restore the contents of the selected prefix here')
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    manifest = json.loads((base / 'manifest.json').read_bytes())
    if args.list:
        for path, details in manifest['training_caches'].items():
            print(f"{details['cases']:3d}  {path}")
        return
    if args.prefix is None or args.out is None:
        parser.error('specify --list or both --prefix and --out; use --prefix . for everything')
    prefix = Path(args.prefix).as_posix().strip('/')
    root = args.out.resolve()
    entries = [(name, digest) for name, digest in manifest['files'].items()
               if prefix == '.' or name.startswith(prefix + '/') or name == prefix]
    if not entries:
        parser.error('no files match this prefix')
    with ExitStack() as stack:
        archives = {}
        for name, digest in entries:
            suffix = Path(name).relative_to(prefix)
            target = (root / (suffix if suffix.parts else Path(name).name)).resolve()
            if root not in target.parents:
                raise ValueError('invalid destination path')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise FileExistsError(target)
                continue
            archive, member = manifest['objects'][digest]
            if archive not in archives:
                archives[archive] = stack.enter_context(zipfile.ZipFile(base.parent / archive))
            data = archives[archive].read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError('corrupt cache: '+name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
    print(f'Verified {len(entries)} files under {root}')

if __name__ == '__main__':
    main()
