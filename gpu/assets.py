"""Fetch only the pinned inputs of a selected GPU experiment and rebuild Wu's buffers."""
import hashlib
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import urllib.request
import zlib

import numpy as np

from support import digest

WU = "7021c83b7681f9208d62e3d74acaff8a3ba2fc3e"
RTXDI = "b67f61cd0bfa6792acbf5429bb29a68ee5cdd808"
LIB = f"RTXDI-Library-{RTXDI}.zip"
DEMO = f"https://raw.githubusercontent.com/lwwu2/glint24/{WU}/demo"
FILES = {
    "wu/demo/scratched.exr": (f"{DEMO}/scratched.exr", "ca0b3a83a4b6e205a2e0d0668075379ee5ef1e40d42a3eeed29a345dd9eabee1"),
    "wu/demo/scene1.xml": (f"{DEMO}/scene1.xml", "d78a00bf4ae3104c76fb5f725d8f982c1fb045b635f7eb51c7c03dd847a937ff"),
    "wu/demo/surface.obj": (f"{DEMO}/surface.obj", "0638bc0e4773fe47f8e0cfb20983570a2ced5c67e0e58a9a6777d0b818c07529"),
    "bunny.tar.gz": ("https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz",
                     "a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84"),
    "teapot.zip": ("https://casual-effects.com/g3d/data10/common/model/teapot/teapot.zip",
                   "a6163f5bd662915c21f5a40d2cf6a7231afe25f09cd34679a9d82948ed891ac4"),
    LIB: (f"https://codeload.github.com/NVIDIA-RTX/RTXDI-Library/zip/{RTXDI}",
          "acb3de842f8f234af76303abc0c67c93b389be70bc3e5c9660248b2fef774e08")
}
NORMAL = "fe93c7d30481a7d5f46237126d7d53ccbbcbe7374547b1dcbcda6da8cc4145be"
BOUNDS = "aca2e059ddac6f9811259452ae4d41279cbcfe33edd1089a467a265edccc1183"


def verify(path, expected):
    actual = digest(path)
    # The archive recorded a Windows Git checkout. GitHub serves LF text.
    if actual != expected and path.suffix in {".xml", ".obj"}:
        crlf = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if hashlib.sha256(crlf).hexdigest() == expected:
            return
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual} (expected {expected})")


def obtain(root, key, fetch):
    url, expected = FILES[key]
    dst = root / key
    if dst.is_file():
        verify(dst, expected)
        return dst
    if not fetch:
        raise FileNotFoundError(f"Supply {dst} from {url} or enable --fetch")
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {url}", flush=True)
    with TemporaryDirectory(dir=dst.parent) as folder:
        tmp = Path(folder) / dst.name
        request = urllib.request.Request(url, headers={"User-Agent": "Glint-Integration/1.0", "Accept": "*/*"})
        with urllib.request.urlopen(request, timeout=90) as response:
            tmp.write_bytes(response.read(32 * 1024**2))
        if key.endswith((".xml", ".obj")):
            tmp.write_bytes(tmp.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        verify(tmp, expected)
        tmp.replace(dst)
    return dst


def height_map(path):
    """Read the blue channel of this exact 1024² float ZIP scanline EXR."""
    verify(path, FILES["wu/demo/scratched.exr"][1])
    buf = path.read_bytes()
    # Skip the magic, version and null-terminated attribute list. The file
    # fingerprint fixes all channel, compression and data window parameters.
    pos = 8
    while buf[pos]:
        pos = buf.index(b"\0", buf.index(b"\0", pos)+1)+1
        pos += 4 + struct.unpack_from("<I", buf, pos)[0]
    height = np.empty((1024,1024), "<f4")
    for offset in struct.unpack_from("<64Q", buf, pos+1):
        y, size = struct.unpack_from("<II", buf, offset)
        data = zlib.decompress(buf[offset+8:offset+8+size])
        # Undo OpenEXR's predictor and byte shuffle, then read B, G, R planes.
        diff = np.frombuffer(data, "u1").copy()
        diff[1:] -= 128
        raw = np.cumsum(diff, dtype=np.uint8).reshape(2,-1).T.copy()
        height[y:y+16] = raw.ravel().view("<f4").reshape(16,3,1024)[:,0]
    return height


def corner_bounds(a, b, c):
    ab, ac = a-c, b-c
    flat = np.abs(ab[...,0]*ac[...,1] - ab[...,1]*ac[...,0]) < 1e-6
    lo = np.minimum(np.minimum(a,b),c)
    hi = np.maximum(np.maximum(a,b),c)
    lo[flat] = b[flat] + np.array([-.000537284965911771,-.00031020161970069985], "<f4")
    hi[flat] = b[flat] + np.array([ .000537284965911771, .0006204032394013997], "<f4")
    return lo, hi


def convert(exr, dest):
    """Reproduce the projected normals and unbiased bounds used by Wu et al."""
    h = height_map(exr)
    normals = np.stack([.5 * (np.roll(h,-1,i)-np.roll(h,1,i)) for i in (1,0)], -1)
    normals.tofile(dest/"normal")
    verify(dest/"normal", NORMAL)
    right = np.roll(normals,-1,1)
    down = np.roll(normals,-1,0)
    l0,h0 = corner_bounds(normals,right,down)
    l1,h1 = corner_bounds(down,right,np.roll(down,-1,1))
    lo,hi = np.minimum(l0,l1),np.maximum(h0,h1)
    with (dest/"bound2").open("wb") as stream:
        np.array([8],"<f4").tofile(stream)
        for level in range(9):
            np.concatenate([lo,hi],axis=-1).tofile(stream)
            n = 512 >> level
            lo = lo.reshape(n,2,n,2,2).min(axis=(1,3))
            hi = hi.reshape(n,2,n,2,2).max(axis=(1,3))
    verify(dest/"bound2", BOUNDS)


def prepare(root, cases, fetch=False):
    if set(cases) & {"area", "ibl", "solar"}:
        for file in ("scene1.xml", "surface.obj"):
            obtain(root, "wu/demo/"+file, fetch)
    if set(cases) & {"ibl","solar"}:
        obtain(root, "bunny.tar.gz", fetch)
    if "panels" in cases:
        for key in (LIB, "teapot.zip"):
            obtain(root, key, fetch)
    converted = root / "converted"
    outputs = {"normal": NORMAL, "bound2": BOUNDS}
    for key, expected in outputs.items():
        if (converted/key).is_file():
            verify(converted/key, expected)
    if not all((converted/key).is_file() for key in outputs):
        src = obtain(root, "wu/demo/scratched.exr", fetch)
        converted.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=converted) as folder:
            convert(src, Path(folder))
            for key in outputs:
                if not (converted/key).exists():
                    (Path(folder)/key).replace(converted/key)
    print("Verified input files in", root, flush=True)
