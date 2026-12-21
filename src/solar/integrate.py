"""Group the 12 bilinear cells by their six shared, nonzero vertices (Sec. S2.2)."""
import numpy as np

from ..area.rectangle import _unit, conductor_response, footprint_polygon, gaussian


LUMA = np.array([.2126, .7152, .0722])
VERTICES = np.array([(i, j) for j in (1, 2) for i in (1, 2, 3)])
GAUSS = np.polynomial.legendre.leggauss(3)
SIMPSON = np.array([-1., 0., 1.]), np.array([1., 4., 1.])/3


def solar_chart(shape, origin, view, to_local):
    """Map grid coordinates relative to (2, 1.5) to projected half-vectors."""
    height, width = shape[:2]
    x, y = origin
    phi, theta = np.meshgrid((x + np.arange(5) - .5)*(2*np.pi/width),
                             (y + np.arange(4) - .5)*(np.pi/height))
    directions = np.stack((np.sin(theta)*np.sin(phi), np.cos(theta),
                           -np.sin(theta)*np.cos(phi)), axis=-1)
    h = directions @ np.asarray(to_local).T + _unit(np.asarray(view, float))
    length = np.linalg.norm(h, axis=-1, keepdims=True)
    if length.min() <= 1e-12:
        raise ValueError("Undefined solar half-vector")
    p = h[..., :2]/length
    mid = (p[1]+p[2])/2
    return mid[2], np.column_stack(((mid[3]-mid[1])/2, p[2, 2]-p[1, 2]))


def tent_moments(polygon):
    """Grid area and first moments for all six tents, in either winding."""
    a = np.asarray(polygon, float)
    b = np.roll(a, -1, axis=0)
    orientation = np.sign(a[:, 0] @ b[:, 1] - a[:, 1] @ b[:, 0])
    result = np.zeros((6, 3))
    for p, q in zip(a, b):
        dx, dy = q-p
        if dy == 0:
            continue
        for row in range(3):
            y0, y1 = np.clip([p[1], q[1]], row, row+1)
            if y0 == y1:
                continue
            x0, x1 = p[0] + dx*((np.array([y0, y1])-p[1])/dy)
            # Near-vertical edges use Simpson's rule. Else split at column
            # knots and integrate each polynomial (degree <= 4) exactly.
            if abs(x1-x0) < .125:
                cuts, (nodes, weights) = [0., 1.], SIMPSON
            else:
                t = (np.arange(5)-x0)/(x1-x0)
                cuts = np.r_[0., np.sort(t[(t>0) & (t<1)]), 1.]
                nodes, weights = GAUSS
            for lo, hi in zip(cuts, cuts[1:]):
                t = .5*(lo+hi+(hi-lo)*nodes[:, None])
                x = x0+(x1-x0)*t - VERTICES[:, 0]
                y = y0+(y1-y0)*t
                # U' = B and J' = x B for B(x) = max(1-|x|,0).
                r = np.maximum(1-np.abs(x), 0)
                u = np.where(x<0, .5*r*r, 1-.5*r*r)
                j = r*r*(r/3-.5)
                w = .5*(hi-lo)*(y1-y0)*weights[:, None]*np.maximum(1-np.abs(y-VERTICES[:, 1]), 0)
                result[:, 0] += (w*u).sum(axis=0)
                result[:, 1] += (w*(j+VERTICES[:, 0]*u)).sum(axis=0)
                result[:, 2] += (w*y*u).sum(axis=0)
    result *= orientation
    result[result[:, 0] <= 0] = 0
    return result


def _clamp_to_face(point, poly):
    """Project a centroid outside a convex face to the nearest segment."""
    edges = np.roll(poly, -1, axis=0)-poly
    delta = point-poly
    side = edges[:, 0]*delta[:, 1]-edges[:, 1]*delta[:, 0]
    if side.min() >= 0 or side.max() <= 0:
        return point
    t = (delta*edges).sum(axis=1)/np.maximum((edges*edges).sum(axis=1), 1e-30)
    nearest = poly+np.clip(t, 0, 1)[:, None]*edges
    return nearest[np.argmin(np.linalg.norm(nearest-point, axis=1))]


def shade_core(faces, view, cells, center_uv, half_extent, eta, extinction, alpha,
               to_local=np.eye(3)):
    """Evaluate the Gaussian and optical response once per clipped face and window."""
    charts = []
    for origin, rgb in zip(cells["origins"], cells["vertices"]):
        mid, basis = solar_chart(cells["background"].shape, origin, view, to_local)
        charts.append((mid, np.linalg.inv(basis), rgb.reshape(6, 3)))
    total = np.zeros(3)
    if not charts:
        return total
    for uv, p in faces:
        face = np.asarray(footprint_polygon(uv, p, center_uv, half_extent))
        if len(face) < 3:
            continue
        uv, p = np.asarray(uv, float), np.asarray(p, float)
        du = uv[1:] - uv[0]
        gradient = np.linalg.solve(du, p[1:] - p[0])
        for mid, inverse, rgb in charts:
            grid = (face[:, 2:]-mid) @ inverse.T + [2, 1.5]
            if np.any(grid.max(axis=0) <= 0) or np.any(grid.min(axis=0) >= [4, 3]):
                continue
            m = tent_moments(grid)
            flux = m[:, 0] @ rgb
            if flux @ LUMA <= 0:
                continue
            first = m[:, 1:] if len(charts) == 1 else m[:, :1]*VERTICES
            xy = ((rgb @ LUMA) @ first)/(flux @ LUMA)
            to_uv = np.linalg.inv(gradient @ inverse.T)
            u = _clamp_to_face(face[0, :2]+(xy-grid[0]) @ to_uv, face[:, :2])
            optics = conductor_response(p[0]+(u-uv[0]) @ gradient, view, eta, extinction, alpha)
            total += abs(np.linalg.det(to_uv))*flux*gaussian(u, center_uv, half_extent)*optics
    return total


def check_integrals():
    # In the first cell the only nonzero tent is x*y. Its centroid is (2/3,2/3).
    cell = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for polygon in (cell, cell[::-1]):
        m = tent_moments(polygon)
        np.testing.assert_allclose(m[0], [.25, 1/6, 1/6], atol=1e-14)
        np.testing.assert_allclose(m[1:], 0, atol=1e-14)
    np.testing.assert_allclose(tent_moments(cell*[4, 3]), np.c_[np.ones(6), VERTICES], atol=1e-14)
    np.testing.assert_allclose(tent_moments(cell[[0, 1, 3]])[0], [1/24, 1/60, 1/60])
    # Map a triangle of UV area 1/4 to the first half-cell, reversing winding.
    cells = dict(background=np.zeros((128, 256, 3)), origins=[[126, 63]], vertices=np.ones((1, 2, 3, 3)))
    view = [0., 0., 1.]
    mid, basis = solar_chart((128, 256), [126, 63], view, np.eye(3))
    grid = cell[[0, 1, 3]]
    uv = grid*[-.5, 1]
    p = (grid-[2, 1.5]) @ basis.T + mid
    center = [-.2, .4]
    value = shade_core([(uv, p)], view, cells, center, [1, 1], 0, 1, 0)
    np.testing.assert_allclose(value, np.ones(3)*4.5/(48*np.pi))
