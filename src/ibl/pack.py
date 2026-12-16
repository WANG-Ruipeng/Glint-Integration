"""Pack a floating-point atlas into the research shader's 8/4/4-bit format."""
import argparse
from pathlib import Path

import numpy as np


def pack(atlas):
    centers = atlas["centers"]
    parents = len(centers)
    padded = (parents + 3) // 4 * 4
    widths = atlas["supports"]
    keys = [f"layer_{y}_{x}" for y in range(len(widths)) for x in range(len(widths))]
    peak_mass = np.zeros(parents)
    centroid_range = np.zeros((parents, 2))
    layers = []
    total_sites = 0
    for key in keys:
        layer = atlas[key]
        height, width = layer.shape[:2]
        layers.append((total_sites, width, height, 0))
        total_sites += height * width
        peak_mass = np.maximum(peak_mass, layer[..., 0].max(axis=(0, 1)))
    scale = peak_mass / 255**2
    for key in keys:
        for row in atlas[key]:
            mass = row[..., :1]
            delta = np.divide(row[..., 1:], mass, out=np.zeros_like(row[..., 1:]),
                              where=(mass > 0) & (mass >= 0.25 * scale[:, None]))
            centroid_range = np.maximum(centroid_range, abs(delta).max(axis=0))
    words = np.zeros(5*padded + total_sites*(padded//2), dtype="<u4")
    header = words[:5*padded].view("<f4").reshape(padded, 5)
    header[:parents] = np.column_stack((scale, centroid_range/49, centers))
    packed = words[5*padded:].reshape(total_sites, padded//4, 2)
    shifts = np.arange(4, dtype=np.uint32)*8
    for key, (offset, width, _, _) in zip(keys, layers):
        for index, row in enumerate(atlas[key]):
            mass = row[..., 0]
            codes = np.zeros((width, padded, 2), dtype=np.uint32)
            mass_code = np.rint(np.sqrt(mass/np.maximum(scale, 1e-30))).clip(0, 255)
            delta = row[..., 1:] / np.maximum(mass[..., None], 1e-30)
            signed = np.sign(delta) * np.sqrt(abs(delta)/np.maximum(centroid_range, 1e-30))
            signed = np.rint(7*signed).clip(-7, 7)
            nibbles = (np.where(mass_code[..., None] > 0, signed, 0)+7).astype(np.uint32)
            codes[:, :parents, 0] = mass_code
            codes[:, :parents, 1] = nibbles[..., 0] | (nibbles[..., 1] << 4)
            start = offset + index*width
            grouped = codes.reshape(width, padded//4, 4, 2)
            packed[start:start+width] = np.bitwise_or.reduce(grouped << shifts[:, None], axis=2)
    return dict(words=words, layers=np.asarray(layers, dtype="<u4"),
                supports=widths.astype("<f4"), covariance=atlas["covariance"].astype("<f4"),
                children=atlas["children"].astype("<f4"), tilt=atlas["tilt"].astype("<f4"),
                size_xy=atlas["size_xy"], parents=parents, padded_parents=padded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.atlas, allow_pickle=False) as atlas, args.output.open("xb") as out:
        np.savez(out, **pack(atlas))
