"""CPU reference for the rectangular emitter's six-chord first pass (NumPy)."""

import numpy as np


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _unit(vector):
    length = np.linalg.norm(vector)
    if length == 0 or not np.isfinite(length):
        raise ValueError("Expected a finite nonzero vector")
    return vector / length


def _project(position, view):
    return _unit(_unit(position) + view)[:2]


def rectangle_contour(center, half_u, half_v, view):
    """Project a rectangle in the local tangent frame at the shading point."""
    center, u, v = (np.asarray(a, dtype=float) for a in (center, half_u, half_v))
    view = _unit(np.asarray(view, dtype=float))
    corners = [center - u - v, center + u - v, center + u + v, center - u + v]
    if view[2] <= 0 or min(p[2] for p in corners) <= 0:
        raise ValueError("The view and entire light must be above the horizon")
    if abs(u @ v) > 1e-8 * np.linalg.norm(u) * np.linalg.norm(v):
        raise ValueError("Rectangle half axes must be perpendicular")

    supports = []
    for edge, (start, stop) in enumerate(zip(corners, corners[1:] + corners[:1])):
        segments = 2 if edge in (0, 2) else 1
        for k in range(segments):
            a = start + (stop - start) * (k / segments)
            b = start + (stop - start) * ((k + 1) / segments)
            first, last = _project(a, view), _project(b, view)
            direction = _unit(last - first)
            normal = np.array([-direction[1], direction[0]])
            sagitta = normal @ (_project((a + b) / 2, view) - first)
            supports.append((normal, normal @ first + (2 / 3) * sagitta))

    vertices = []
    for previous, current in zip(supports[-1:] + supports[:-1], supports):
        axes = np.array([previous[0], current[0]])
        if abs(np.linalg.det(axes)) < 1e-10:
            raise ValueError("The corrected support lines are nearly parallel")
        vertices.append(np.linalg.solve(axes, [previous[1], current[1]]))
    origin = _project(center, view)
    directions = [p - origin for p in vertices]
    turns = [_cross(a, b) for a, b in zip(directions, directions[1:] + directions[:1])]
    if all(t < 0 for t in turns):
        vertices.reverse()
    elif not all(t > 0 for t in turns):
        raise ValueError("Corrected contour is outside the supported star-shaped domain")
    return np.array(vertices), origin


def _clip(vertices, signed_distance):
    if not vertices:
        return []
    result = []
    previous = vertices[-1]
    previous_d = signed_distance(previous)
    for point in vertices:
        d = signed_distance(point)
        if (d >= 0) != (previous_d >= 0):
            result.append(previous + (point - previous) * (previous_d / (previous_d - d)))
        if d >= 0:
            result.append(point)
        previous, previous_d = point, d
    return result


def _moments(vertices):
    """Fan integrals of one, UV and projected normal in the UV measure."""
    area, moment = 0.0, np.zeros(4)
    for b, c in zip(vertices[1:], vertices[2:]):
        a = vertices[0]
        weight = abs(_cross(b[:2] - a[:2], c[:2] - a[:2])) / 2
        area += weight
        moment += weight * (a + b + c) / 3
    return area, moment


def _clip_to_normal_polygon(vertices, boundary):
    for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge = b - a
        vertices = _clip(vertices, lambda point: _cross(edge, point[2:] - a))
    return vertices


def face_mass(uv, projected_xy, contour, center_uv, half_extent):
    """Return the Gaussian mass estimate and mean projected normal for one face.

    uv and projected_xy are corresponding (3,2) arrays. contour is the pair
    produced by rectangle_contour. half_extent is three Gaussian std devs.
    """
    uv, projected_xy = (np.asarray(a, dtype=float) for a in (uv, projected_xy))
    if uv.shape != (3, 2) or projected_xy.shape != (3, 2):
        raise ValueError("Supply three UV vertices and three projected normals")
    center_uv = np.asarray(center_uv, dtype=float)
    half_extent = np.asarray(half_extent, dtype=float)
    if (center_uv.shape != (2,) or half_extent.shape != (2,)
            or not np.all(np.isfinite([center_uv, half_extent])) or np.any(half_extent <= 0)):
        raise ValueError("Supply a 2D footprint center and two positive half extents")
    if not np.all(np.isfinite([uv, projected_xy])) or np.any((projected_xy**2).sum(axis=1) >= 1):
        raise ValueError("Projected normals must be finite and strictly inside the unit disk")
    polygon = list(np.column_stack((uv, projected_xy)))
    for axis in range(2):
        low, high = center_uv[axis] - half_extent[axis], center_uv[axis] + half_extent[axis]
        polygon = _clip(polygon, lambda point: point[axis] - low)
        polygon = _clip(polygon, lambda point: high - point[axis])
    boundary, origin = contour
    turns = [_cross(b - a, c - b) for a, b, c in
             zip(boundary, np.roll(boundary, -1, axis=0), np.roll(boundary, -2, axis=0))]
    if min(turns) >= 0:
        area, moment = _moments(_clip_to_normal_polygon(polygon, boundary))
    else:
        # A nondegenerate map gives fan boundaries zero UV area.
        side1, side2 = projected_xy[1:] - projected_xy[0]
        if abs(_cross(side1, side2)) < 1e-14:
            raise ValueError("Concave contour requires a nondegenerate projected-normal triangle")
        area, moment = 0.0, np.zeros(4)
        for a, b in zip(boundary, np.roll(boundary, -1, axis=0)):
            piece = np.array([origin, a, b])
            weight, integral = _moments(_clip_to_normal_polygon(polygon, piece))
            area += weight
            moment += integral
    if area == 0:
        return 0.0, np.zeros(2)
    centroid = moment / area
    delta = (centroid[:2] - center_uv) / half_extent
    density = 4.5 * np.exp(-4.5 * (delta @ delta)) / (np.pi * np.prod(half_extent))
    return area * density, centroid[2:]


def conductor_response(projected_xy, view, eta, extinction, alpha):
    """Unpolarized conductor Fresnel times Smith masking and the reflection weight."""
    view = _unit(np.asarray(view, dtype=float))
    p = np.asarray(projected_xy, dtype=float)
    if p @ p >= 1 or view[2] <= 0:
        return np.zeros(3)
    h = np.r_[p, np.sqrt(1 - p @ p)]
    cosine = min(1.0, view @ h)
    reflected_z = 2 * cosine * h[2] - view[2]
    if cosine <= 0 or reflected_z <= 0:
        return np.zeros(3)

    def masking(z):
        return 2 / (1 + np.sqrt(1 + alpha**2 * (1 / z**2 - 1)))

    index = np.asarray(eta) + 1j * np.asarray(extinction)
    transmitted = np.sqrt(index**2 - (1 - cosine**2))
    rs = (cosine - transmitted) / (cosine + transmitted)
    rp = (index**2 * cosine - transmitted) / (index**2 * cosine + transmitted)
    fresnel = (abs(rs)**2 + abs(rp)**2) / 2
    return fresnel * masking(view[2]) * masking(reflected_z) * cosine / (view[2] * h[2])


def shade_faces(faces, view, contour, center_uv, half_extent, radiance, eta, extinction, alpha):
    """Sum the first-pass per-face RGB contributions for one pixel."""
    total = np.zeros(3)
    for uv, projected_xy in faces:
        mass, p = face_mass(uv, projected_xy, contour, center_uv, half_extent)
        if mass:
            total += mass * conductor_response(p, view, eta, extinction, alpha)
    return np.asarray(radiance) * total
