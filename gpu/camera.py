"""Reconstruct deterministic pixel-center shading records for Wu's scratched demo."""
import xml.etree.ElementTree as ET

import numpy as np


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return (a*b).sum(axis=-1)


def rotate_y(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def xyz(node):
    return np.array([float(node.get(c, 0)) for c in 'xyz'])


def read_mesh(path, rotation):
    pos, uv, normal, faces = [], [], [], []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'f':
            faces.append([[int(v)-1 for v in corner.split('/')] for corner in fields[1:]])
        elif fields[0] in {'v', 'vt', 'vn'}:
            {'v':pos, 'vt':uv, 'vn':normal}[fields[0]].append(list(map(float, fields[1:])))
    faces = np.asarray(faces)
    pos = np.asarray(pos) @ rotation.T
    uv = np.asarray(uv)
    uv[:, 1] = 1-uv[:, 1]
    normal = unit(np.asarray(normal) @ rotation.T)
    return pos[faces[..., 0]], uv[faces[..., 1]], normal[faces[..., 2]]


def render(res, frame, mesh, cfg, *, tiled_uv_derivatives=None):
    target = np.array(cfg['target'])
    eye = target + rotate_y(2*frame/31) @ (np.array(cfg['eye']) - target)
    fwd = unit(target-eye)
    right = unit(np.cross(fwd, cfg['up']))
    up = np.cross(right, fwd)
    focal = (res/2) / np.tan(np.deg2rad(cfg['fov']/2))
    gy, gx = np.indices((res, res))
    camera_ray = (gx+.5-res/2)[..., None]*right - (gy+.5-res/2)[..., None]*up + focal*fwd
    ray = unit(camera_ray)
    ray_x = ray + (unit(camera_ray+right)-ray) / np.sqrt(cfg['spp'])
    ray_y = ray + (unit(camera_ray-up)-ray) / np.sqrt(cfg['spp'])
    records = np.zeros((res, res, 5, 4), dtype='<f4')
    if tiled_uv_derivatives is not None:
        if tiled_uv_derivatives.shape != (res, res, 4):
            raise ValueError('Expected four signed UV partials per pixel')
        tiled_uv_derivatives.fill(0)
    records[..., 4, :3] = -ray
    closest = np.full((res, res), np.inf)
    floor = np.asarray(cfg['floor'])
    n = unit(floor[:3, 2])
    d = dot(floor[:3, 3]-eye, n) / dot(ray,n)
    p = eye + d[..., None]*ray
    floor_hit = (d>0) & (np.max(np.abs((p-floor[:3, 3]) @ np.linalg.pinv(floor[:3,:2]).T), axis=-1)<=1)
    closest[floor_hit] = d[floor_hit]
    records[floor_hit, 0, :3] = p[floor_hit]
    records[floor_hit, 0, 3] = 2
    records[floor_hit, 1, :3] = unit(floor[:3, 0])
    records[floor_hit, 2, :3] = unit(floor[:3, 1])
    records[floor_hit, 3, :3] = n

    for i, (center, radius) in enumerate(cfg['spheres']):
        center = np.asarray(center)
        if i == 0:
            n = np.asarray(cfg['rect_normal'])
            a = np.asarray(cfg['rect_axis0'])
            b = np.asarray(cfg['rect_axis1'])
            d = dot(center-eye, n)/dot(ray,n)
            offset = eye-center+d[...,None]*ray
            hit = (abs(dot(offset,a))<=cfg['rect_half']) & (abs(dot(offset,b))<=cfg['rect_half'])
        else:
            e = center-eye
            closest_approach = dot(ray, e)
            disc = closest_approach**2 - dot(e,e) + radius**2
            hit = disc>=0
            d = closest_approach - np.sqrt(np.maximum(0,disc))
        hit &= (d>0) & (d<closest)
        if np.any(hit):
            p = eye + d[hit,None]*ray[hit]
            closest[hit] = d[hit]
            records[hit, 0, :3] = p
            records[hit, 0, 3] = 3
            records[hit, 3, :3] = n if i==0 else unit(p-center)

    vertices, uvs, normals = mesh
    rel = vertices - eye
    z = rel @ fwd
    screen = np.stack((res/2+focal*(rel@right)/z, res/2-focal*(rel@up)/z),-1)
    for v, uv, ns, q in zip(vertices, uvs, normals, screen):
        lo = np.maximum(0, np.ceil(q.min(0)-.5).astype(int))
        hi = np.minimum(res-1, np.floor(q.max(0)-.5).astype(int))
        if np.any(hi<lo):
            continue
        tri_rays = ray[lo[1]:hi[1]+1, lo[0]:hi[0]+1]
        e1,e2 = v[1]-v[0], v[2]-v[0]
        ng = unit(np.cross(e1,e2))
        plane = dot(v[0]-eye,ng)
        d = plane / (tri_rays @ ng)
        pos = eye + d[...,None]*tri_rays
        # Pick stable dimensions for the triangle's 2x2 barycentric solve.
        axes = np.argsort(abs(ng))[:2]
        bary_map = np.linalg.inv(np.stack((e1[axes],e2[axes])))
        bary12 = (pos-v[0])[...,axes] @ bary_map
        hit = (bary12.min(-1)>=0) & (bary12.sum(-1)<=1) & (d>0)
        hit &= d<closest[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        if not np.any(hit):
            continue
        y,x = np.nonzero(hit)
        hit_pos = pos[y,x]
        bary = np.column_stack((1-bary12[hit].sum(-1), bary12[hit]))
        y,x = y+lo[1], x+lo[0]
        closest[y,x] = d[hit]
        normal = unit(bary@ns)
        duv = uv[1:] - uv[0]
        dpdu, _ = np.linalg.solve(duv, np.stack((e1,e2)))
        tangent = unit(dpdu - dot(normal,dpdu)[:,None]*normal)
        bitangent = np.cross(normal,tangent)
        # Mitsuba Intersection::computePartials uses geometric tangent plane.
        gradients = np.zeros((len(x),2))
        for axis, directions in enumerate((ray_x[y,x], ray_y[y,x])):
            diff = eye+directions*(plane/(directions@ng))[:,None]-hit_pos
            partial = diff[...,axes] @ bary_map @ duv
            gradients += abs(partial)
            if tiled_uv_derivatives is not None:
                tiled_uv_derivatives[y,x,axis*2:axis*2+2] = cfg['tiles']*partial
        sigma = np.clip(.5*cfg['sigma']*gradients,1,128)
        scaled_uv = (bary @ uv)*cfg['tiles']
        records[y,x,0,:3] = hit_pos
        records[y,x,0,3] = 1
        records[y,x,1,:3] = tangent
        records[y,x,1,3] = scaled_uv[:,0]
        records[y,x,2,:3] = bitangent
        records[y,x,2,3] = scaled_uv[:,1]
        records[y,x,3,:3] = normal
        records[y,x,3,3] = sigma[:,0]
        records[y,x,4,3] = sigma[:,1]

    metal = records[..., 0, 3]==1
    sigma = records[metal, 3:5, 3]
    assert np.isfinite(records).all()
    triad = records[metal, 1:4, :3]
    assert np.max(abs(np.cross(triad[:,0], triad[:,1])-triad[:,2])) < 1e-5
    stats = dict(frame=frame, sky=np.count_nonzero(records[...,0,3]==0),
                 metal=int(metal.sum()), floor=np.count_nonzero(records[...,0,3]==2),
                 emitter=np.count_nonzero(records[...,0,3]==3),
                 sigmaUmin=sigma[:,0].min(),sigmaUmedian=np.median(sigma[:,0]),sigmaUmax=sigma[:,0].max(),
                 sigmaVmin=sigma[:,1].min(),sigmaVmedian=np.median(sigma[:,1]),sigmaVmax=sigma[:,1].max(),
                 camera_x=eye[0],camera_y=eye[1],camera_z=eye[2])
    return records, stats


def configuration(repo):
    scene = ET.parse(repo/'scene1.xml')
    camera = scene.find('sensor')
    look = camera.find('transform/lookat')
    vec = lambda s: np.fromstring(s,sep=' ')
    scalar = lambda node,name: float(node.find(f"*[@name='{name}']").get('value'))
    delta = xyz(camera.find('transform/translate'))
    shape = scene.find("shape[@id='shape0']")
    floor = scene.find("shape[@id='floor']/transform/matrix")
    sphere = [(xyz(s.find('transform/translate')).tolist(),scalar(s,'radius'))
              for s in scene.findall("shape[@type='sphere']")]
    center = np.asarray(sphere[0][0])
    axis = vec(look.get('target'))-center
    distance,r = np.linalg.norm(axis),sphere[0][1]
    n = unit(axis)
    axis0 = unit(np.cross([0,1,0], n))
    # On-axis square solid angle = 4 asin(a²/(d²+a²)).
    # Use rationalized spherical-cap height to avoid cancellation.
    omega = 2*np.pi*(r/distance)**2/(1+np.sqrt(1-(r/distance)**2))
    k = np.sin(omega/4)
    cfg = dict(eye=(vec(look.get('origin'))+delta).tolist(),target=(vec(look.get('target'))+delta).tolist(),
               up=vec(look.get('up')).tolist(),fov=scalar(camera,'fov'),spp=scalar(camera.find('sampler'),'sampleCount'),
               floor=vec(floor.get('value')).reshape(4,4).tolist(),spheres=sphere,
               sigma=scalar(shape.find('bsdf'),'sigma'),tiles=scalar(shape.find('bsdf'),'texture_scale'),
               rect_normal=n.tolist(),rect_axis0=axis0.tolist(),rect_axis1=np.cross(n,axis0).tolist(),
               rect_half=distance*np.sqrt(k/(1-k)),omega=omega)
    return cfg, read_mesh(repo/shape.find("string[@name='filename']").get('value'),
                          rotate_y(float(shape.find('transform/rotate').get('angle'))))
