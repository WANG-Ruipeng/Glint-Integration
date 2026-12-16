"""Sec. 4.2 and Supplement S2.2. Import as src.solar.integrate."""
from statistics import NormalDist

import numpy as np

from ..area.rectangle import (_clip, _cross, _unit, conductor_response,
                              footprint_polygon, gaussian)


LUMA = np.array([.2126, .7152, .0722])


def solar_chart(cells, view, to_local=np.eye(3)):
    """Return the center and two columns of the grid-to-projected-normal map."""
    height, width = cells["background"].shape[:2]
    left, top = cells["cell_xy"][0]
    phi, theta = np.meshgrid((left + np.arange(5) + .5)*(2*np.pi/width),
                            (top + np.arange(4) + .5)*(np.pi/height))
    directions = np.stack((np.sin(theta)*np.sin(phi), np.cos(theta),
                           -np.sin(theta)*np.cos(phi)), axis=-1)
    bisector = directions @ np.asarray(to_local).T + _unit(np.asarray(view, float))
    length = np.linalg.norm(bisector, axis=-1, keepdims=True)
    if np.min(length) <= 1e-12:
        raise ValueError("Undefined solar half-vector")
    p = bisector[..., :2]/length
    mid = (p[1]+p[2])/2
    basis = np.column_stack(((mid[3]-mid[1])/2, p[2, 2]-p[1, 2]))
    return mid[2], basis


def moments(polygon):
    """Positive chart moments of 1, s, t and st, for either winding."""
    a = np.asarray(polygon, float)
    b = np.roll(a, -1, axis=0)
    cross = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
    mixed = (2*a[:, 0]*a[:, 1] + a[:, 0]*b[:, 1] +
             b[:, 0]*a[:, 1] + 2*b[:, 0]*b[:, 1])
    result = np.r_[cross.sum()/2, cross @ (a+b)/6, cross @ mixed/24]
    return result if result[0] >= 0 else -result


def _integral(corners, m):
    a, b, c, d = corners
    return a*m[0] + (b-a)*m[1] + (c-a)*m[2] + (a-b-c+d)*m[3]


def _weighted(poly, corners, center_uv, half_extent, to_uv):
    """Three Gaussian-weighted bilinear samples per triangle, with a luminance centroid."""
    color, first = np.zeros(3), np.zeros(2)
    a = poly[0]
    for b, c in zip(poly[1:], poly[2:]):
        weight = abs(_cross(b-a, c-a))/6
        for q in (a, b, c):
            xy = (a+b+c)/6 + .5*q
            s, t = xy
            flux = (weight*gaussian(to_uv(xy), center_uv, half_extent)
                    * _integral(corners, [1, s, t, s*t]))
            color += flux
            first += (flux @ LUMA)*xy
    return color, first


def shade_core(faces, view, chart, corner_rgb, center_uv, half_extent, eta, extinction, alpha):
    """Integrate the core only. Faces are the same (UV, normal XY) pairs as in Sec. 3."""
    mid, basis = chart
    inverse = np.linalg.inv(basis)
    colors = np.asarray(corner_rgb, float).reshape(12, 4, 3)
    narrow = min(half_extent) < 6
    total = np.zeros(3)
    for uv, p in faces:
        face = footprint_polygon(uv, p, center_uv, half_extent)
        if len(face) < 3:
            continue
        uv, p = np.asarray(uv, float), np.asarray(p, float)
        grid = (p-mid) @ inverse.T + [2, 1.5]
        face_grid = (np.array(face)[:, 2:]-mid) @ inverse.T + [2, 1.5]
        # Row-vector transform for the inverse UV Jacobian on this face.
        matrix = np.linalg.solve(grid[1:]-grid[0], uv[1:]-uv[0])
        jacobian = abs(np.linalg.det(matrix))

        def to_uv(xy):
            return uv[0] + (xy-grid[0]) @ matrix

        def optics(xy):
            return conductor_response(mid + basis @ (xy-[2, 1.5]), view, eta, extinction, alpha)

        mass, first = np.zeros(3), np.zeros(2)
        for i, corners in enumerate(colors):
            origin = np.array([i % 4, i // 4])
            poly = list(face_grid-origin)
            for axis in range(2):
                poly = _clip(poly, lambda z: z[axis])
                poly = _clip(poly, lambda z: 1-z[axis])
            if len(poly) < 3:
                continue
            if narrow:
                flux, local = _weighted(poly, corners, center_uv, half_extent,
                                        lambda z: to_uv(z + origin))
                if flux @ LUMA > 0:
                    total += jacobian * flux * optics(origin + local/(flux @ LUMA))
            else:
                m = moments(poly)
                if m[0] <= 0:
                    continue
                flux = _integral(corners, m)
                mass += flux
                first += (flux @ LUMA)*(origin + m[1:3]/m[0])
        if mass @ LUMA > 0:
            xy = first/(mass @ LUMA)
            total += jacobian * mass * gaussian(to_uv(xy), center_uv, half_extent) * optics(xy)
    return total


def shade_sky(center_uv, half_extent, atlas, uv_response):
    """Blend two callbacks for the sky only. uv_response returns unfiltered RGB at N UVs."""
    t = np.clip((np.asarray(half_extent)-8)/8, 0, 1)
    w = np.prod(t*t*(3-2*t))
    color = w*np.asarray(atlas()) if w > 0 else np.zeros(3)
    if w < 1:
        normal = NormalDist()
        low, high = normal.cdf(-3), normal.cdf(3)
        lattice = ((np.arange(512)[:, None]+.5)*[1, 67]/512) % 1
        z = np.vectorize(normal.inv_cdf)(low+(high-low)*lattice)
        samples = np.asarray(center_uv) + z*np.asarray(half_extent)/3
        color += (1-w)*(high-low)**2 * np.mean(uv_response(samples), axis=0)
    return color


def check_integrals():
    np.testing.assert_allclose(moments([[0, 0], [0, 1], [1, 0]]), [.5, 1/6, 1/6, 1/24])
    np.testing.assert_allclose(moments([[0, 0], [1, 0], [1, 1], [0, 1]]), [1, .5, .5, .25])
    # One cell in a mirrored chart, UV area 1/2. Its integrated st term is 1/8.
    colors = np.zeros((12, 4, 3))
    colors[0, 3] = [1, 2, 3]
    basis = np.diag([-.03, .03])
    grid = np.array([[0, 0], [2, 0], [0, 2]])
    uv, p = grid*[.5, 1], (grid-[2, 1.5]) @ basis.T
    args = ([(uv, p)], [0, 0, 1], (np.zeros(2), basis), colors, [.25, .5])
    wide = shade_core(*args, [8, 8], 0, 1, 0)
    np.testing.assert_allclose(wide, colors[0, 3] * (.125*4.5/(64*np.pi)))
    narrow = shade_core(*args, [1, 1], 0, 1, 0)
    assert (narrow > wide).all() and (narrow < colors[0, 3]*(.125*4.5/np.pi)).all()
    unit = (NormalDist().cdf(3)-NormalDist().cdf(-3))**2
    for width in [4, 12, 20]:
        sky = shade_sky([0, 0], [width]*2, lambda: unit*np.ones(3), lambda uv: np.ones((len(uv), 3)))
        np.testing.assert_allclose(sky, unit)
