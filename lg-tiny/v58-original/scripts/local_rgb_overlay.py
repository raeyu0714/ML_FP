"""Offline seekable archive view with one verified retained repair segment."""
import hashlib
import io
import json
from pathlib import Path


class LocalRGBOverlay(io.RawIOBase):
    def __init__(self, archive_path, manifest_path, manifest_sha256):
        super().__init__()
        raw = Path(manifest_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise ValueError('RGB repair manifest changed')
        manifest = json.loads(raw)
        archive_path = Path(archive_path)
        if str(archive_path) != manifest['archive_path'] or archive_path.stat().st_size != manifest['archive_bytes']:
            raise ValueError('RGB repair archive identity changed')
        patch = Path(manifest['patch_path'])
        with patch.open('rb') as handle:
            if patch.stat().st_size != manifest['bytes'] or hashlib.file_digest(handle, 'sha256').hexdigest() != manifest['patch_sha256']:
                raise ValueError('RGB repair segment changed')
        self.archive = archive_path.open('rb')
        self.patch = patch.open('rb')
        self.start = manifest['compressed_start']
        self.end = self.start+manifest['bytes']
        self.size = manifest['archive_bytes']
        self.position = 0

    def readable(self): return True
    def seekable(self): return True
    def writable(self): return False
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET:0, io.SEEK_CUR:self.position, io.SEEK_END:self.size}
        position = bases[whence]+offset
        if position < 0: raise ValueError('Negative archive position')
        self.position = position
        return position

    def read(self, size=-1):
        size = min(16*2**20 if size is None or size < 0 else size, max(0, self.size-self.position))
        pieces = []
        while size:
            patched = self.start <= self.position < self.end
            boundary = self.end if patched else self.start if self.position < self.start else self.size
            amount = min(size, boundary-self.position)
            handle = self.patch if patched else self.archive
            handle.seek(self.position-self.start if patched else self.position)
            data = handle.read(amount)
            if len(data) != amount: raise EOFError('RGB archive/repair segment truncated')
            pieces.append(data); size -= amount; self.position += amount
        return b''.join(pieces)

    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)

    def close(self):
        for name in ('archive', 'patch'):
            handle = getattr(self, name, None)
            if handle is not None: handle.close()
        super().close()
