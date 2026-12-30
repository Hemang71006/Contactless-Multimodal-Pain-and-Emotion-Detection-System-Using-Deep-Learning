import io
import zipfile
import requests
from pathlib import Path

URL = 'https://search-data.ubfc.fr/dl_data.php?file=958'
from data_path import data_root
OUT = data_root() / 'raw/ubfc'


class PublicArchive(io.RawIOBase):
    """Read the university ZIP in ranges so the full 7 GiB file is never stored."""
    def __init__(self):
        self.http = requests.Session()
        self.http.mount('https://', requests.adapters.HTTPAdapter(max_retries=3))
        r = self.http.get(URL, headers={'Range': 'bytes=0-0'}, timeout=60, stream=True)
        with r:
            r.raise_for_status()
            if r.status_code != 206:
                raise RuntimeError('Partial download unavailable')
            self.url = r.url
            self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.pos = self.start = 0
        self.buf = b''

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if not n or self.pos >= self.size:
            return b''
        if not self.start <= self.pos < self.start + len(self.buf):
            self.start = self.pos
            end = min(self.size, self.pos + max(n, 16 * 1024**2)) - 1
            with self.http.get(self.url, headers={'Range': f'bytes={self.pos}-{end}'},
                               stream=True, timeout=120) as res:
                res.raise_for_status()
                if res.headers.get('Content-Range') != f'bytes {self.pos}-{end}/{self.size}':
                    raise IOError('Unexpected file range')
                self.buf = res.content
        i = self.pos - self.start
        data = self.buf[i:i+n]
        self.pos += len(data)
        if len(data) < n and self.pos < self.size:
            data += self.read(n-len(data))
        return data

def download():
    import shutil
    archive = PublicArchive()
    try:
        with zipfile.ZipFile(archive) as z:
            for subject in ('10-gt', '8-gt'):
                folder = OUT / subject
                folder.mkdir(parents=True, exist_ok=True)
                for filename in ('gtdump.xmp', 'vid.avi'):
                    dst = folder / filename
                    member = z.getinfo(f'DATASET_1/{subject}/{filename}')
                    if dst.exists():
                        if dst.stat().st_size != member.file_size:
                            raise ValueError(f'Unexpected existing file {dst}')
                        continue
                    tmp = dst.with_suffix('.part')
                    print('Downloading', subject, filename, flush=True)
                    with z.open(member) as src, tmp.open('wb') as f:
                        shutil.copyfileobj(src, f, 1024 * 1024)
                    if tmp.stat().st_size != member.file_size:
                        raise IOError('Incomplete file')
                    tmp.rename(dst)
                    print('CRC verified', subject, filename, dst.stat().st_size, flush=True)
    finally:
        archive.http.close()


if __name__ == '__main__':
    download()
