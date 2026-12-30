"""Extract the authors' open v3 archive, checking all ZIP CRCs during extraction."""
from pathlib import Path, PurePosixPath
import hashlib
import shutil
import zipfile

from data_path import data_root
ROOT = data_root()
archive = ROOT / 'downloads/silver.zip'
output = ROOT / 'raw/silver'


def unpack():
    with archive.open('rb') as stream:
        print('SHA256', hashlib.file_digest(stream, 'sha256').hexdigest(), flush=True)
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            rel = PurePosixPath(info.filename).relative_to('SILVER-Pain Dataset/data')
            path = (output / rel).resolve()
            if not path.is_relative_to(output.resolve()) or path.suffix not in {'.feather','.txt','.csv','.avro'}:
                raise ValueError(info.filename)
            path.parent.mkdir(exist_ok=True, parents=True)
            with bundle.open(info) as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
        print('Extracted', len(bundle.infolist()), 'files')


if __name__ == '__main__':
    unpack()
