"""Rebuild the paper's 384 x 384 teapot G-buffer from the original G3D OBJ."""
import zipfile

import numpy as np


SIDE = 384


def normalize_mesh(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def teapot(path):
    with zipfile.ZipFile(path) as z:
        obj = z.read("teapot.obj").decode("ascii")
    positions, texcoords, vi, ti = [], [], [], []
    for line in obj.splitlines():
        a = line.split()
        if not a:
            continue
        if a[0] == "v":
            positions.append(list(map(float, a[1:4])))
        elif a[0] == "vt":
            texcoords.append(list(map(float, a[1:3])))
        elif a[0] == "f":
            corners = [[int(i)-1 for i in c.split("/")] for c in a[1:]]
            for i in range(1, len(corners)-1):
                tri = (corners[0], corners[i], corners[i+1])
                vi.append([c[0] for c in tri])
                ti.append([c[1] for c in tri])
    xyz, vi = np.asarray(positions), np.asarray(vi)
    tri = xyz[vi]
    area = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals = np.zeros_like(xyz)
    for col in vi.T:
        np.add.at(normals, col, area)
    xyz, uv, norm = tri, np.asarray(texcoords)[ti], normalize_mesh(normals)[vi]
    bbox = (xyz.min(axis=(0,1)), xyz.max(axis=(0,1)))
    xyz = (xyz - (bbox[0]+bbox[1])/2)*(.82/np.max(bbox[1]-bbox[0]))
    # Gallery normalization precedes OBJ quantization and the shot rotation.
    angle = np.deg2rad(55.0)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    xyz, norm = xyz @ rot.T, norm @ rot.T
    xyz += np.array([0., .1501-xyz[:,:,1].min(), .05])
    cross = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
    keep = np.linalg.norm(cross,axis=1)>1e-13
    xyz, uv, norm, cross = xyz[keep], uv[keep], norm[keep], cross[keep]
    bad = np.abs(np.linalg.det(uv[:,1:]-uv[:,:1])) <= 1e-12
    # Use local geometry for just the singular UV faces. Keep each geometric face.
    for axis in range(3):
        indices = bad & (np.argmax(abs(cross),axis=1)==axis)
        uv[indices] = xyz[indices][:,:,np.arange(3)!=axis]/.82 + .5
    invalid = np.linalg.norm(norm,axis=2)<.5
    if np.any(invalid):
        norm[invalid] = np.broadcast_to(normalize_mesh(cross)[:,None,:],norm.shape)[invalid]

    # The benchmark used twelve significant digits in its intermediate OBJ.
    def quantize(field):
        return np.char.mod("%.12g", field).astype(float)

    p, uv, n = map(quantize, (xyz, uv, norm))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    uv[..., 1] = 1 - uv[..., 1]
    angle = np.deg2rad(-67)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    p = p @ rotation.T
    lo, hi = p.min((0, 1)), p.max((0, 1))
    anchor = np.array([(hi[0] + lo[0]) / 2, lo[1], (hi[2] + lo[2]) / 2])
    p = (p - anchor) * (1.2 / (hi - lo).max()) + [0, .04, 0]
    return p, uv * 1.5, n @ rotation.T


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def normalise(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-20)


def camera_rays(camera, width, height):
    eye = np.array(camera["eye"])
    fwd = normalise(np.array(camera["target"]) - eye)
    right = normalise(np.cross(fwd, [0, 1, 0]))
    up = np.cross(right, fwd)
    focal = (height / 2) / np.tan(np.deg2rad(camera["fov_y"] / 2))
    y, x = np.indices((height, width))
    ray = np.stack((x + .5 - width / 2, height / 2 - y - .5, np.full_like(x, focal, dtype=float)), axis=-1)
    rays = ray @ np.array([right, up, fwd])
    return eye, np.stack((right, up, fwd)), focal, normalise(rays)


def ray_differentials(pos, eye, n, rays, basis, focal):
    # Neighboring normalized rays are interpolated
    # by 1/sqrt(256) before intersecting the geometric tangent plane.
    right, up, fwd = basis
    raster_rays = rays * (focal / (rays @ fwd))[:, None]
    plane = dot(pos - eye, n)
    for raster_delta in (right, -up):
        dr = rays + (normalise(raster_rays+raster_delta) - rays) / 16
        yield eye + dr*(plane/dot(dr,n))[:,None] - pos


def triangle_buffer(screen, z, width, height):
    # Enumerate each projected face's integer bounding box in chunks. Coverage
    # and reciprocal-depth interpolation both use pixel centers.
    e1, e2 = screen[:, 1] - screen[:, 0], screen[:, 2] - screen[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lo = np.maximum(0, np.ceil(screen.min(1)-.5).astype(int))
    hi = np.minimum([width-1, height-1], np.floor(screen.max(1)-.5).astype(int))
    extent = np.maximum(hi-lo+1, 0)
    count = extent[:, 0] * extent[:, 1]
    valid = np.flatnonzero((z.min(axis=1) > 0) & (abs(det) > 1e-12) & (count > 0))
    candidates = np.cumsum(count[valid])
    visible = np.full(width * height, -1, dtype=np.int32)
    depth = np.full(width * height, np.inf)
    uvw = np.zeros((width * height, 3))
    start = 0
    while start < len(valid):
        stop = max(start + 1, int(np.searchsorted(candidates, (candidates[start-1] if start else 0) + 450000, side="right")))
        faces = valid[start:stop]
        f = np.repeat(faces, count[faces])
        offset = np.arange(len(f)) - np.repeat(np.cumsum(count[faces])-count[faces], count[faces])
        px = lo[f, 0] + offset % extent[f, 0]
        py = lo[f, 1] + offset // extent[f, 0]
        dx = px + .5 - screen[f, 0, 0]
        dy = py + .5 - screen[f, 0, 1]
        b = (dx*e2[f, 1] - dy*e2[f, 0]) / det[f]
        c = (dy*e1[f, 0] - dx*e1[f, 1]) / det[f]
        weights = np.stack((1-b-c, b, c), axis=-1)
        inside = np.flatnonzero(weights.min(1) >= -1e-10)
        f = f[inside]
        idx = px[inside] + py[inside]*width
        wb = weights[inside] / z[f]
        d = 1 / wb.sum(axis=1)
        order = np.lexsort((d, idx))
        if len(order):
            best = order[np.r_[True, np.diff(idx[order]) != 0]]
            best = best[d[best] < depth[idx[best]]]
            j = idx[best]
            depth[j] = d[best]
            visible[j] = f[best]
            uvw[j] = wb[best] * d[best, None]
        start = stop
    return visible, depth, uvw


def box_surface(box, eye, rays, distance, gb, basis, focal):
    center = np.array(box["center"])
    size = np.array(box["size"])
    lo, hi = center-size/2, center+size/2
    with np.errstate(divide="ignore"):
        a, b = (lo - eye) / rays, (hi - eye) / rays
    tnear = np.minimum(a, b).max(-1)
    tfar = np.maximum(a, b).min(-1)
    d = np.where(tnear >= .0001, tnear, tfar)
    mask = (tnear <= tfar) & (d > 0) & (d < distance)
    if not np.any(mask):
        return
    distance[mask] = d[mask]
    pos = eye + rays[mask]*d[mask, None]
    local = 2*(pos-center)/size
    axis = np.abs(local).argmax(1)
    n = np.eye(3)[axis] * np.sign(local[np.arange(len(pos)), axis])[:, None]
    tangent = np.eye(3)[np.where(axis == 0, 2, 0)]
    bitangent = np.cross(n, tangent)
    tspan = np.abs(tangent) @ size
    bspan = np.abs(bitangent) @ size
    uv = np.c_[dot(tangent, pos-center)/tspan + .5, dot(bitangent, pos-center)/bspan + .5] * box["tiles"]
    footprint = np.zeros_like(uv)
    for dp in ray_differentials(pos, eye, n, rays[mask], basis, focal):
        footprint += np.abs(np.c_[dot(tangent, dp)/tspan, dot(bitangent, dp)/bspan] * box["tiles"])
    sigma = np.clip(0.5*(600000/16)*footprint, 1, 128)
    gb[mask, 0, :3] = pos
    gb[mask, 0, 3] = 1
    gb[mask, 1, :3] = tangent
    gb[mask, 2, :3] = bitangent
    gb[mask, 3, :3] = n
    gb[mask, 1:3, 3] = uv
    gb[mask, 3:5, 3] = sigma


def geometry(mesh, work):
    p, uv, normals = teapot(mesh)
    points = p.reshape(-1, 3)
    eye_offset = [.12, .63, 2.0]
    target = (points.max(axis=0) + points.min(axis=0)) / 2
    eye = target + eye_offset
    # Frame the projected mesh with fixed margins, using geometry alone.
    for _ in range(3):
        fwd = normalise(target-eye)
        right = normalise(np.cross(fwd,[0,1,0]))
        up = np.cross(right,fwd)
        local = (points-eye) @ np.stack((right,up,fwd)).T
        projected = local[:,:2] / local[:,2,None]
        center = .5 * (projected.max(0)+projected.min(0))
        target += (right*center[0]+up*center[1])*np.linalg.norm(target-eye)
    fov = 2*np.rad2deg(np.arctan(np.max(np.abs(projected))/.89))
    width = height = SIDE
    camera = dict(eye=eye, target=target, fov_y=fov)
    eye, basis, focal, rays = camera_rays(camera, SIDE, SIDE)
    right, up, fwd = basis
    view = np.array([[*eye, focal], [*fwd, 0], [*right, SIDE/2], [*up, SIDE/2]], dtype='<f4')
    np.stack((view, view)).tofile(work / "camera.bin")
    table = dict(center=[0, .005, 0], size=[20, .07, 20], tiles=1.)
    gb = np.zeros((width*height, 5, 4), "<f4")
    flat_ray = rays.reshape(-1, 3)
    gb[:, 4, :3] = -flat_ray
    dist = np.full(width*height, np.inf)
    box_surface(table, eye, flat_ray, dist, gb, basis, focal)
    rel = (p - eye) @ basis.T
    z = rel[:, :, 2]
    screen = rel[:, :, :2] / z[:, :, None] * [focal, -focal] + [width/2, height/2]
    visible, depth, uvw = triangle_buffer(screen, z, width, height)
    hit = np.flatnonzero((visible >= 0) & (depth < dist*(flat_ray@fwd)))
    face, w = visible[hit], uvw[hit]
    v = p[face]
    tex = uv[face]
    pos = (w[..., None] * v).sum(1)
    n = normalise((w[..., None] * normals[face]).sum(1))
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    uv1, uv2 = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
    duvdet = uv1[:, 0]*uv2[:, 1] - uv1[:, 1]*uv2[:, 0]
    dpdu = (e1*uv2[:, 1:2] - e2*uv1[:, 1:2]) / duvdet[:, None]
    tangent = normalise(dpdu - dot(n, dpdu)[:, None]*n)
    bitangent = np.cross(n, tangent)
    interp_uv = (w[..., None] * tex).sum(1)
    ng = np.cross(e1, e2)
    length2 = dot(ng, ng)[:,None]
    dual1, dual2 = np.cross(e2,ng)/length2, np.cross(ng,e1)/length2
    footprint = np.zeros_like(interp_uv)
    for dp in ray_differentials(pos, eye, ng, flat_ray[hit], basis, focal):
        footprint += np.abs(dot(dp,dual1)[:,None]*uv1 + dot(dp,dual2)[:,None]*uv2)
    sigma = np.clip(.5*(600000/16)*footprint, 1, 128)
    gb[hit, 0, :3] = pos
    gb[hit, 1, :3] = tangent
    gb[hit, 2, :3] = bitangent
    gb[hit, 3, :3] = n
    gb[hit, 1:3, 3] = interp_uv
    gb[hit, 3:5, 3] = sigma
    gb[:, 0, 3] = 0
    gb[hit, 0, 3] = 1
    if len(hit) != 35684 or not np.isfinite(gb).all():
        raise ValueError("Unexpected geometry. Check the pinned teapot and NumPy version.")
    gb.tofile(work / "gbuffer.bin")
    return gb[:, 0, 3].reshape(SIDE, SIDE) == 1
