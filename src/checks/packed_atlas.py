"""Check byte layout and quantization against every site of a generated atlas."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ibl"))
from atlas import bake
from pack import pack


def check():
    y, x = np.mgrid[:16, :32]
    normals = np.stack((0.2*np.sin(2*np.pi*x/32), 0.1*np.cos(2*np.pi*y/16)), axis=-1)
    atlas = bake(normals)
    packed = pack(atlas)
    count, padded = packed["parents"], packed["padded_parents"]
    assert count == padded == 128
    assert packed["children"].shape == (128,8,6)
    assert packed["tilt"].shape == (128,7)
    for key in ("children","tilt","covariance"):
        assert np.isfinite(packed[key]).all() and packed[key].dtype == np.dtype("<f4")
        np.testing.assert_allclose(packed[key], atlas[key], rtol=1e-6, atol=1e-12)
    words = packed["words"]
    header = words[:5*padded].view("<f4").reshape(padded, 5)
    np.testing.assert_allclose(header[:count, 3:], atlas["centers"], atol=1e-7)
    body = words[5*padded:].reshape(-1, padded//4, 2)
    for i, (offset, w, h, _) in enumerate(packed["layers"].astype(int)):
        iy, ix = divmod(i, len(atlas["supports"]))
        reference = atlas[f"layer_{iy}_{ix}"].reshape(h*w, count, 3)
        for k in range(count):
            pair = (body[offset:offset+w*h, k//4] >> (8*(k%4))) & 255
            m = pair[:, 0].astype(float)
            scale = header[k, 0]
            # Half an LSB in sqrt-mass bounds the decoded error.
            np.testing.assert_array_less(np.abs(m**2*scale-reference[:, k, 0]),
                                         (m+0.25)*scale + 1e-7)
            live = m>0
            d = np.column_stack((pair[live, 1]&15, pair[live, 1]>>4)).astype(float)-7
            delta = reference[live,k,1:]/reference[live,k,:1]
            factor = header[k,1:3]
            np.testing.assert_array_less(np.abs(d*abs(d)*factor-delta),
                                         (abs(d)+0.25)*factor + 1e-7)
    print("Packed atlas passed: decoded mass and centroid offsets within quantization bounds")


if __name__ == "__main__":
    check()
