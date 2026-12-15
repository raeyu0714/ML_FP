"""Budgeted seekable public HTTP resource for an imported gzip index.

No TLS bypass, unlimited retry, credentials, whole-archive cache or silent
HTTP200 fallback. Optional bounded early-EOF reconnects resume the exact
compressed position and revalidate size and ETag/Last-Modified on every GET.
"""
import io
from collections import OrderedDict
import re
import urllib.parse
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, size, *, etag=None, last_modified=None,
                 budget_bytes, check=lambda: None, on_body=lambda n: None,
                 before_network=lambda n: None, timeout=30, allow_local_fixture=False,
                 max_eof_reconnects=0):
        super().__init__()
        parsed = urllib.parse.urlsplit(url)
        local = allow_local_fixture and parsed.scheme == 'http' and parsed.hostname == '127.0.0.1'
        if (parsed.scheme != 'https' and not local) or parsed.username or parsed.password or parsed.fragment:
            raise ValueError('Only unauthenticated HTTPS public sources or explicit local fixture allowed')
        if not isinstance(size, int) or size <= 0 or not 0 < budget_bytes:
            raise ValueError('Size and bounded network budget required')
        if etag is not None and etag.startswith('W/'):
            etag = None
        if not etag and not last_modified:
            raise ValueError('Stable source validator required for indexed random access')
        if type(max_eof_reconnects) is not int or not 0 <= max_eof_reconnects <= 3:
            raise ValueError('EOF reconnect limit must be an integer0..3')
        self.url, self.size, self.etag, self.last_modified = url, size, etag, last_modified
        self.budget_bytes, self.check, self.timeout = budget_bytes, check, timeout
        self.on_body = on_body
        self.before_network = before_network
        self.position = 0
        self.response, self.response_position, self.response_end = None, 0, -1
        self.body_bytes, self.requests = 0, 0
        self.read_starts = []
        self.last_error = None
        self.max_eof_reconnects = max_eof_reconnects
        self.eof_reconnects = 0
        self.eof_events = []
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.cached_bytes_returned = 0
        # Retain a16MiB decoded prefetch's compressed footprint plus back-seek.
        # gzip overhead makes exactly16MiB too small even for incompressible data.
        self.cache_limit = 32*2**20
        # HTTP read1 may yield8KiB fragments. Coalesce only contiguous bodies
        # into bounded1MiB pages; accounting still happens per physical read.
        self.cache_page_limit = 2**20
        self.name, self.mode = url, 'rb'

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if self.closed:
            raise ValueError('Closed range source')
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        if whence not in bases or type(offset) is not int or bases[whence]+offset < 0:
            raise ValueError('Invalid compressed-source seek')
        self.position = bases[whence]+offset
        return self.position

    def _open(self):
        if self.response is not None:
            self.response.close()
            self.response = None
        self.check()
        headers = {'Range': f'bytes={self.position}-', 'Accept-Encoding': 'identity',
                   'User-Agent': 'G2L-Tiny-indexed-acquisition/1'}
        if self.etag:
            headers['If-Match'] = self.etag
        else:
            headers['If-Unmodified-Since'] = self.last_modified
        response = urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=self.timeout)
        self.requests += 1
        match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
        valid = (response.status == 206 and match and int(match[1]) == self.position
                 and int(match[3]) == self.size and self.position <= int(match[2]) < self.size)
        if self.etag:
            valid = valid and response.headers.get('ETag') == self.etag
        elif self.last_modified:
            valid = valid and response.headers.get('Last-Modified') == self.last_modified
        if not valid:
            response.close()
            raise ValueError('Range/status/source validator changed; no fallback')
        if response.headers.get('Content-Encoding', 'identity') != 'identity':
            response.close()
            raise ValueError('Unexpected HTTP content encoding')
        self.response = response
        self.response_position = self.position
        self.response_end = int(match[2])
        self.read_starts.append(self.position)

    def read(self, size=-1):
        try:
            return self._read(size)
        except Exception as exc:
            self.last_error = {'error_type': type(exc).__name__, 'error': str(exc),
                               'requested_bytes': size, 'position': self.position}
            raise

    def _store_cache(self, start, data):
        """Keep fragmented sequential bodies bounded without quadratic lookup.

        Pages contain received bytes only: never fill gaps or overwrite a
        different range. Public resource validators keep overlapping bytes
        immutable. LRU applies to pages, not to arbitrary socket fragments.
        """
        offset = 0
        if self.cache:
            previous = next(reversed(self.cache))
            page = self.cache[previous]
            if previous+len(page) == start and len(page) < self.cache_page_limit:
                count = min(len(data), self.cache_page_limit-len(page))
                if not isinstance(page, bytearray):
                    page = self.cache[previous] = bytearray(page)
                page.extend(data[:count])
                self.cache_bytes += count
                offset = count
        while offset < len(data):
            count = min(len(data)-offset, self.cache_page_limit)
            position = start+offset
            removed = self.cache.pop(position, None)
            if removed is not None:
                self.cache_bytes -= len(removed)
            self.cache[position] = bytearray(data[offset:offset+count])
            self.cache_bytes += count
            offset += count
        while self.cache_bytes > self.cache_limit:
            _, removed = self.cache.popitem(last=False)
            self.cache_bytes -= len(removed)

    def _read(self, size=-1):
        if self.closed:
            raise ValueError('Closed range source')
        if size == 0 or self.position >= self.size:
            return b''
        self.check()
        amount = min(size if size >= 0 else 2**20, 2**20, self.size-self.position)
        output = bytearray()
        while len(output) < amount:
            self.check()
            cached_start = next((start for start, data in reversed(self.cache.items())
                                 if start <= self.position < start+len(data)), None)
            if cached_start is not None:
                data = self.cache[cached_start]
                offset = self.position-cached_start
                chunk = data[offset:offset+amount-len(output)]
                output.extend(chunk)
                self.position += len(chunk)
                self.cached_bytes_returned += len(chunk)
                self.cache.move_to_end(cached_start)
                continue
            remaining = self.budget_bytes-self.body_bytes
            if remaining <= 0:
                raise RuntimeError('HTTP body network budget reached')
            if self.response is None or self.response_position != self.position or self.position > self.response_end:
                self._open()
            needed = min(amount-len(output), remaining, self.response_end-self.position+1)
            self.before_network(needed)
            start = self.position
            # read1 reports each received chunk without waiting for a full1MiB;
            # a later socket timeout must not hide already consumed chunks.
            receive = getattr(self.response, 'read1', self.response.read)
            data = receive(needed)
            if not data:
                if self.eof_reconnects >= self.max_eof_reconnects:
                    raise EOFError('Source truncated before declared compressed size; '
                                   'bounded EOF reconnect limit reached')
                # Preserve both partially accumulated output and decoder state.
                # A GET resumes at the next unreceived compressed byte, never
                # byte0 or an uncompressed tar offset. _open revalidates the
                # source before receiving more body; check enforces the same
                # deadline/reserve/ledger. Empty reads do not count as body.
                self.check()
                self.eof_reconnects += 1
                self.eof_events.append({'position': self.position,
                                        'response_end': self.response_end,
                                        'reconnect': self.eof_reconnects})
                self._open()
                continue
            self.body_bytes += len(data)
            self.on_body(len(data))
            self.position += len(data)
            self.response_position = self.position
            self._store_cache(start, data)
            output.extend(data)
        self.check()
        return bytes(output)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None
        super().close()
