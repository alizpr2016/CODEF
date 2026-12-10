"""Read UBnormal.zip on Hugging Face without downloading it: a seekable file object
backed by HTTP Range requests, so zipfile reads only the central directory and the
members asked for.  Usage:
    python3 ub_remote.py list            -> writes ~/vad/ub/index.tsv, prints summary
"""
import io, os, sys, time, zipfile, urllib.request, collections

URL = "https://huggingface.co/datasets/Dxuan77/UBnormal/resolve/main/UBnormal.zip"
SIZE = 16037804331


class HTTPRange(io.RawIOBase):
    def __init__(self, url, size, block=1 << 20):
        self.url, self.size, self.pos, self.block = url, size, 0, block
        self.cache = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, a, b):
        for k in range(6):
            try:
                r = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (a, b)})
                return urllib.request.urlopen(r, timeout=120).read()
            except Exception as e:
                time.sleep(5 * (k + 1)); err = e
        raise err

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > self.block:                      # large member data: fetch directly
            d = self._get(self.pos, self.pos + n - 1)
        else:                                   # small reads (headers): block cache
            bi = self.pos // self.block
            if bi not in self.cache:
                if len(self.cache) > 64:
                    self.cache.clear()
                a = bi * self.block
                self.cache[bi] = self._get(a, min(self.size, a + self.block) - 1)
            off = self.pos - bi * self.block
            d = self.cache[bi][off:off + n]
            if len(d) < n:
                self.pos += len(d)
                return d + self.read(n - len(d))
        self.pos += len(d)
        return d

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def open_zip():
    return zipfile.ZipFile(io.BufferedReader(HTTPRange(URL, SIZE), buffer_size=1 << 20))


if __name__ == "__main__" and sys.argv[1:] == ["list"]:
    z = open_zip()
    os.makedirs(os.path.expanduser("~/vad/ub"), exist_ok=True)
    with open(os.path.expanduser("~/vad/ub/index.tsv"), "w") as f:
        for i in z.infolist():
            f.write("%s\t%d\t%d\n" % (i.filename, i.file_size, i.compress_size))
    ext = collections.Counter(os.path.splitext(i.filename)[1] for i in z.infolist())
    print("members", len(z.infolist()), "by extension", ext.most_common(10))
    for i in z.infolist()[:15]:
        print(" ", i.filename, i.file_size)
