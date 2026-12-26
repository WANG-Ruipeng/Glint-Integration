import math,tarfile,hashlib
import numpy as np
import camera as geo
SUB="bunny/reconstruction/bun_zipper_res2.ply"
HEIGHT=.82;YAW=55.;FLOOR=.15
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def mesh(assets):
    with tarfile.open(assets/'bunny.tar.gz') as t:
        raw=t.extractfile(SUB).read()
    lines=raw.decode('ascii').splitlines();start=1+lines.index('end_header')
    nv=int(next(q for q in lines if q.startswith('element vertex ')).split()[-1])
    nf=int(next(q for q in lines if q.startswith('element face ')).split()[-1])
    v=np.array([list(map(float,s.split()[:3])) for s in lines[start:start+nv]])
    ix=np.array([list(map(int,s.split()[1:])) for s in lines[start+nv:start+nv+nf]])
    assert ix.shape==(nf,3)
    center=(v.max(0)+v.min(0))*.5;xn=v-center
    # Published scan has no material chart. Use angular coordinates of each vertex
    # in normalized bounding-box space, unwrapping each face across the seam.
    ball=geo.unit(xn/(v.max(0)-v.min(0)))
    uv=np.c_[np.arctan2(ball[:,2],ball[:,0])/(2*math.pi)+.5,np.arccos(np.clip(ball[:,1],-1,1))/math.pi][ix]
    seam=np.ptp(uv[:,:,0],axis=1)>.5
    u=uv[seam,:,0];uv[seam,:,0]=np.where(u<.5,u+1,u)
    texdet=np.linalg.det(uv[:,1:]-uv[:,:1])
    scale=HEIGHT/np.ptp(v[:,1]);v=xn*scale@geo.rotate_y(YAW).T
    v[:,1]+=FLOOR-v[:,1].min()+.0001;v[:,2]+=.05
    tri=v[ix];area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    valid=np.linalg.norm(area,axis=1)>1e-14
    safeuv=np.abs(texdet)>1e-12
    for i in np.flatnonzero(valid&~safeuv):
        axes=np.argsort(abs(area[i]))[:2]
        uv[i]=tri[i][:,axes]/HEIGHT
    # Vertex normal is the normalized sum of unnormalized incident triangle normals.
    n=np.zeros_like(v)
    for i in range(3):np.add.at(n,ix[:,i],area)
    nl=np.linalg.norm(n,axis=1,keepdims=True)
    n=np.divide(n,nl,out=np.zeros_like(n),where=nl>0)
    info=dict(source_archive_sha256=digest(assets/'bunny.tar.gz'),source_ply_sha256=hashlib.sha256(raw).hexdigest(),
       source_member=SUB,vertices=nv,source_triangles=nf,nondegenerate_triangles=int(valid.sum()),
       zero_area_faces=int((~valid).sum()),uv_planar_fallbacks=int((valid&~safeuv).sum()),uv_seam_faces=int(seam.sum()),
       height_world=HEIGHT,yaw_deg=YAW,world_bounds=[v.min(0).tolist(),v.max(0).tolist()])
    return (tri[valid],uv[valid],n[ix][valid]),info
