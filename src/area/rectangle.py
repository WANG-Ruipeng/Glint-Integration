"""Sec. 3. First pass, selective peak tests and physical-edge refinement."""

import numpy as np


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _unit(vector):
    length = np.linalg.norm(vector)
    if length == 0 or not np.isfinite(length):
        raise ValueError("Expected a finite nonzero vector")
    return vector / length


def projected_faces(normals, x, y):
    """Projected vertices of both faces for a texel or a grid of texels (Sec. 3.1)."""
    height, width = normals.shape[:2]
    right, down = (x+1) % width, (y+1) % height
    x, y = x % width, y % height
    a, b, c, d = normals[y, x], normals[y, right], normals[down, x], normals[down, right]
    # Both singular triangles use the top-right vertex as the shared anchor.
    for p, q, r, sign in ((a, b, c, 1), (d, c, b, -1)):
        # Match the shader's subtraction order at the FP32 degeneracy threshold.
        v, w = (p-r, q-r) if sign > 0 else (r-p, q-p)
        singular = (abs(v[..., 0]*w[..., 1] - v[..., 1]*w[..., 0]) < np.float32(1e-6))[..., None]
        dx, dy = sign*.000537284965911771, .0003102016197007
        fan = np.array([[0, 2*dy], [dx, -dy], [-dx, -dy]], dtype=np.float32)
        yield tuple(np.where(singular, b+offset, vertex)
                    for vertex, offset in zip((p, q, r), fan))


def texel_faces(normals, x, y):
    """Return UV and projected-normal triangles for a single periodic texel."""
    uv = np.array([[x, y], [x+1, y], [x, y+1], [x+1, y+1]])
    for order, face in zip(([0, 1, 2], [3, 2, 1]), projected_faces(normals, x, y)):
        yield uv[order], np.array(face)


def _project(position, view):
    return _unit(_unit(position) + view)[:2]


def _rectangle(center, half_u, half_v, view):
    center, u, v = (np.asarray(a, dtype=float) for a in (center, half_u, half_v))
    view = _unit(np.asarray(view, dtype=float))
    corners = [center - u - v, center + u - v, center + u + v, center - u + v]
    if view[2] <= 0 or min(p[2] for p in corners) <= 0:
        raise ValueError("The view and entire light must be above the horizon")
    if abs(u @ v) > 1e-8 * np.linalg.norm(u) * np.linalg.norm(v):
        raise ValueError("Rectangle half axes must be perpendicular")
    if not np.isfinite(corners).all() or np.cross(u, v) @ center == 0:
        raise ValueError("Degenerate or edge-on rectangle")
    return corners, _project(center, view), view


def rectangle_contour(center, half_u, half_v, view, chords=6):
    """Project a rectangle in the local tangent frame at the shading point."""
    corners, origin, view = _rectangle(center, half_u, half_v, view)
    if chords not in (4, 6, 8):
        raise ValueError("Use 4, 6 or 8 chords")

    supports = []
    for edge, (start, stop) in enumerate(zip(corners, corners[1:] + corners[:1])):
        segments = 2 if chords == 8 or (chords == 6 and edge % 2 == 0) else 1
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
        if (d < 0 < previous_d) or (previous_d < 0 < d):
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


def footprint_polygon(uv, projected_xy, center_uv, half_extent):
    """Clip one face to the pixel, carrying both UV and projected normals."""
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
    return polygon


def gaussian(uv, center_uv, half_extent):
    """Evaluate the density inside the footprint, with no truncation rescaling."""
    delta = (uv - np.asarray(center_uv)) / half_extent
    return 4.5 * np.exp(-4.5 * (delta @ delta)) / (np.pi * np.prod(half_extent))


def face_mass(uv, projected_xy, contour, center_uv, half_extent):
    """Return Gaussian mass and mean projected normal for a clipped UV triangle."""
    polygon = footprint_polygon(uv, projected_xy, center_uv, half_extent)
    boundary, origin = contour
    turns = [_cross(b - a, c - b) for a, b, c in
             zip(boundary, np.roll(boundary, -1, axis=0), np.roll(boundary, -2, axis=0))]
    if min(turns) >= 0:
        area, moment = _moments(_clip_to_normal_polygon(polygon, boundary))
    else:
        # A nondegenerate map gives fan boundaries zero UV area.
        side1, side2 = np.asarray(projected_xy)[1:] - projected_xy[0]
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
    return area * gaussian(centroid[:2], center_uv, half_extent), centroid[2:]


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


def _smooth_domain(boundary, view):
    """Conservatively bound the optical validity tests on the contour box."""
    lo, hi = boundary.min(axis=0), boundary.max(axis=0)
    z2 = 1 - np.maximum(lo**2, hi**2).sum()
    if z2 <= 1e-6 or view[2] <= 1e-6:
        return False
    hz = np.sqrt(z2)
    vh = np.minimum(view[:2]*lo, view[:2]*hi).sum() + view[2]*hz
    return vh > 1e-6 and 2*vh*hz - view[2] > 1e-6


def shade_faces(faces, view, contour, center_uv, half_extent, radiance, eta, extinction, alpha,
                *, merge=True):
    """First pass. Evaluate optics once if all positive-mass means are valid."""
    view = _unit(np.asarray(view, float))
    merge = merge and _smooth_domain(contour[0], view)
    mass_sum, first = 0., np.zeros(2)
    total = np.zeros(3)
    for uv, projected_xy in faces:
        mass, p = face_mass(uv, projected_xy, contour, center_uv, half_extent)
        if merge:
            mass_sum += mass
            first += mass*p
        elif mass:
            total += mass * conductor_response(p, view, eta, extinction, alpha)
    if mass_sum > 0:
        total = mass_sum * conductor_response(first/mass_sum, view, eta, extinction, alpha)
    return np.asarray(radiance) * total


def peak_mask(luminance, *, peak_height=False, threshold=.05, tolerance=.002):
    """Supplement S1.6. Select near ties and their competing neighbors."""
    image = np.asarray(luminance, float)
    if image.ndim != 2 or not np.isfinite(image).all() or (image < 0).any():
        raise ValueError("Expected a finite nonnegative luminance image")
    padded = np.pad(image, 1, constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    other = np.ones((3, 3), dtype=bool)
    other[1, 1] = False
    neighbor = windows[..., other].max(axis=-1)
    ref = np.maximum(threshold, neighbor)
    selected = (image >= (1-tolerance)*ref) & (image <= (1+tolerance)*ref)
    if peak_height:
        selected |= (image >= threshold) & (image > neighbor)
    # Use the original trigger set once. Do not recursively expand the queue.
    cutoff = np.where(selected, (1-tolerance)*np.maximum(image, neighbor), np.inf)
    local = np.lib.stride_tricks.sliding_window_view(np.pad(cutoff, 1, constant_values=np.inf), (3, 3))
    return image >= local.min(axis=(-2, -1))


def _dunavant():
    yield 1/3, 1/3, .225
    for a, weight in ((.470142064105115, .132394152788506), (.101286507323456, .125939180544827)):
        b = 1 - 2*a
        yield a, a, weight
        yield a, b, weight
        yield b, a, weight


def refine_faces(faces, view, center, half_u, half_v, center_uv, half_extent,
                 radiance, eta, extinction, alpha):
    """Replace the first pass at one queued pixel. Start with the unshifted corners."""
    corners, anchor, view = _rectangle(center, half_u, half_v, view)
    orientation = np.sign(np.cross(half_u, half_v) @ center)
    # Each projected triangle contributes with the sign of its winding.
    pieces = []
    for start, end in zip(corners, corners[1:] + corners[:1]):
        edge = np.array([_project(p, view) for p in np.linspace(start, end, 17)])
        pieces.append((0, np.array([anchor, edge[0], edge[-1]])))
        for step in (16, 8, 4, 2):
            for i in range(0, 16, step):
                pieces.append((step, edge[[i, i+step//2, i+step]]))

    total = np.zeros(3)
    for uv, p in faces:
        face = footprint_polygon(uv, p, center_uv, half_extent)
        if len(face) < 3:
            continue
        d1, d2 = np.asarray(p)[1:] - p[0]
        if abs(_cross(d1, d2)) < 1e-14:
            raise ValueError("Regularize singular faces before refinement with texel_faces")
        lo, hi = np.min(face, axis=0)[2:], np.max(face, axis=0)[2:]
        for step, triangle in pieces:
            if (triangle.min(axis=0) > hi).any() or (triangle.max(axis=0) < lo).any():
                continue
            a, b, c = triangle
            sign = np.sign(_cross(b-a, c-a))
            if not sign:
                continue
            overlap = _clip_to_normal_polygon(face, triangle if sign > 0 else triangle[::-1])
            # I16 + (I16-I8)/3 multiplies only the last generation by 4/3.
            scale = sign * orientation * (4/3 if step == 2 else 1)
            for b, c in zip(overlap[1:], overlap[2:]):
                a = overlap[0]
                area = abs(_cross(b[:2]-a[:2], c[:2]-a[:2])) / 2
                for x, y, weight in _dunavant():
                    q = a + x*(b-a) + y*(c-a)
                    total += (scale * area * weight * gaussian(q[:2], center_uv, half_extent)
                              * conductor_response(q[2:], view, eta, extinction, alpha))
    return np.asarray(radiance) * total
