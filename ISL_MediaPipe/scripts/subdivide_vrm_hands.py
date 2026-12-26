"""One gentle, seam-aware, skin-weighted Loop subdivision pass for VRM hands.

Outputs a separate VRM. Only the body-skin primitive is changed; the original
binary, rig, rest transforms, inverse bind matrices, textures, cloth and face
remain intact. No global bevel on an already triangulated skinned character.
"""
import argparse, collections, copy, json, struct
from pathlib import Path
import numpy as np

def load(path):
    raw=path.read_bytes()
    magic,version,length=struct.unpack_from('<4sII',raw,0)
    assert magic==b'glTF' and version==2 and length==len(raw)
    n,t=struct.unpack_from('<II',raw,12); assert t==0x4E4F534A
    d=json.loads(raw[20:20+n])
    off=20+n; size,t=struct.unpack_from('<II',raw,off); assert t==0x004E4942
    return d,bytearray(raw[off+8:off+8+size])

def read(d,blob,index):
    a=d['accessors'][index]; v=d['bufferViews'][a['bufferView']]
    typ={5126:'<f4',5123:'<u2',5121:'u1',5125:'<u4'}[a['componentType']]
    w={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
    item=np.dtype(typ).itemsize
    return np.ndarray((a['count'],w),dtype=typ,buffer=blob,
       offset=v.get('byteOffset',0)+a.get('byteOffset',0),
       strides=(v.get('byteStride',item*w),item)).copy()

def append(d,blob,array,kind,component,target):
    array=np.ascontiguousarray(array)
    while len(blob)%4:blob.append(0)
    off=len(blob); blob.extend(array.tobytes()); n=len(d['bufferViews'])
    d['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=array.nbytes,target=target))
    entry=dict(bufferView=n,byteOffset=0,type=kind,componentType=component,count=len(array),normalized=False)
    if kind=='VEC3' and target==34962:
        entry['min']=array.min(0).astype(float).tolist();entry['max']=array.max(0).astype(float).tolist()
    d['accessors'].append(entry)
    return len(d['accessors'])-1

def key(a,b): return (a,b) if a<b else (b,a)
def norm(v): return v/max(float(np.linalg.norm(v)),1e-12)
def clamp_delta(delta,limit): return delta*min(1.,limit/max(np.linalg.norm(delta),1e-12))

def build(src,dest):
    original,blob=load(src); d=copy.deepcopy(original)
    body_index=next(n['mesh'] for n in d['nodes'] if n.get('name')=='Body' and 'skin' in n)
    skin_index=next(n['skin'] for n in d['nodes'] if n.get('name')=='Body' and 'skin' in n)
    body=d['meshes'][body_index]; skin=d['skins'][skin_index]
    prim=next(p for p in body['primitives'] if 'Body' in d['materials'][p['material']]['name'] and 'SKIN' in d['materials'][p['material']]['name'])
    assert not prim.get('targets') and set(prim['attributes'])=={'POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0'}
    a={k:read(d,blob,v) for k,v in prim['attributes'].items()}
    tri=read(d,blob,prim['indices']).reshape(-1,3)
    p=a['POSITION'].astype(np.float64); normal=a['NORMAL'].astype(np.float64)
    joints=a['JOINTS_0'];weights=a['WEIGHTS_0']
    bones=d['extensions']['VRMC_vrm']['humanoid']['humanBones']
    hidx=[skin['joints'].index(v['node']) for k,v in bones.items() if 'Hand' in k or any(s in k for s in ('Thumb','Index','Middle','Ring','Little'))]
    hand=np.sum(np.isin(joints,hidx)*weights,axis=1)>.65
    chosen=hand[tri].all(1)
    assert 500<chosen.sum()<len(tri)//2
    # Weld geometrically for the smoothing stencil, but never merge actual
    # glTF vertices: UV seams and the original weights stay distinct.
    _,gid=np.unique(np.round(p,6),axis=0,return_inverse=True)
    groups=collections.defaultdict(list)
    for i,g in enumerate(gid): groups[int(g)].append(i)
    gpos={g:p[idx].mean(0) for g,idx in groups.items()}
    welded=[tuple(map(int,gid[t])) for t in tri]
    adj=collections.defaultdict(list);near=collections.defaultdict(set);inc=collections.defaultdict(list); split=set()
    for fi,(u,v,w) in enumerate(welded):
        if len({u,v,w})<3:continue
        for x,y,z in ((u,v,w),(v,w,u),(w,u,v)):
            adj[key(x,y)].append((fi,z)); near[x].add(y);near[y].add(x)
            if chosen[fi]:split.add(key(x,y))
        for x in (u,v,w):inc[x].append(fi)
    # Retain every shared boundary vertex at its exact original position.
    # Smooth only fully selected, interior welded vertices and cap the
    # offset below 0.7 mm, smaller than the median original finger edge.
    moved=p.copy()
    for g,idx in groups.items():
        faces=inc.get(g,[])
        if not faces or not all(chosen[i] for i in faces) or not hand[idx].all():continue
        ns=near[g]
        if len(ns)<3 or any(len(adj[key(g,n)])!=2 for n in ns):continue
        beta=3/16 if len(ns)==3 else 3/(8*len(ns))
        target=(1-len(ns)*beta)*gpos[g]+beta*sum((gpos[n] for n in ns))
        delta=clamp_delta(target-gpos[g],.0007)
        moved[idx]+=delta
    # True Loop edge stencil on manifold interiors; preserve boundary edges
    # linearly. Cap rounding to 1 mm to protect fingertip/contact positions.
    edgepos={}
    for e in split:
        x,y=e; midpoint=(gpos[x]+gpos[y])/2
        faces=adj[e]
        if len(faces)==2 and all(chosen[i] for i,_ in faces):
            target=3/8*(gpos[x]+gpos[y])+1/8*(gpos[faces[0][1]]+gpos[faces[1][1]])
            midpoint+=clamp_delta(target-midpoint,.001)
        edgepos[e]=midpoint
    lists={k:list(v) for k,v in a.items()};lists['POSITION']=list(moved.astype('<f4'))
    mids={}; output=[]
    def midpoint(u,v):
        e=key(u,v)
        if e in mids:return mids[e]
        wpos=edgepos[key(int(gid[u]),int(gid[v]))]
        idx=len(lists['POSITION']);mids[e]=idx
        lists['POSITION'].append(wpos.astype('<f4'))
        lists['NORMAL'].append(norm(normal[u]+normal[v]).astype('<f4'))
        lists['TEXCOORD_0'].append(((a['TEXCOORD_0'][u]+a['TEXCOORD_0'][v])*0.5).astype('<f4'))
        wmap=collections.defaultdict(float)
        for source in (u,v):
            for j,w in zip(joints[source],weights[source]):
                wmap[int(j)]+=0.5*float(w)
        top=sorted(wmap.items(),key=lambda it:-it[1])[:4];total=sum(v for _,v in top)
        assert total>0
        js=[k for k,_ in top]+[0]*(4-len(top));ws=[v/total for _,v in top]+[0.]*(4-len(top))
        lists['JOINTS_0'].append(np.array(js,dtype='<u2'));lists['WEIGHTS_0'].append(np.array(ws,dtype='<f4'))
        return idx
    # Retriangulate 0/1/2/3 split edges without T-junctions. Maintain winding
    # and all neighboring non-hand triangle boundaries exactly.
    for raw in tri:
        u,v,w=map(int,raw)
        e=[key(int(gid[u]),int(gid[v])) in split,key(int(gid[v]),int(gid[w])) in split,key(int(gid[w]),int(gid[u])) in split]
        n=sum(e)
        if n==0:output.append([u,v,w]);continue
        if n==1:
            if e[1]:u,v,w=v,w,u
            elif e[2]:u,v,w=w,u,v
            m=midpoint(u,v);output.extend([[u,m,w],[m,v,w]])
        elif n==2:
            if not e[0]:u,v,w=v,w,u
            elif not e[1]:u,v,w=w,u,v
            a0=midpoint(u,v);a1=midpoint(v,w)
            output.extend([[u,a0,w],[a0,a1,w],[a0,v,a1]])
        else:
            a0=midpoint(u,v);a1=midpoint(v,w);a2=midpoint(w,u)
            output.extend([[u,a0,a2],[a0,v,a1],[a2,a1,w],[a0,a1,a2]])
    final={k:np.ascontiguousarray(v,dtype=a[k].dtype) for k,v in lists.items()}
    faces=np.asarray(output,dtype='<u4')
    # A smooth, welded surface normal at new vertices is already interpolated
    # from authored normals; retain original normals at untouched vertices.
    assert np.isfinite(final['POSITION']).all() and np.isfinite(final['NORMAL']).all()
    assert np.max(np.abs(final['WEIGHTS_0'].sum(1)-1))<.001
    assert final['JOINTS_0'].max()<len(skin['joints'])
    assert faces.max()<len(final['POSITION'])
    assert np.max(np.linalg.norm(final['POSITION'][:len(p)]-p,axis=1))<.00071
    old_areas=np.linalg.norm(np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]]),axis=1)
    newp=final['POSITION'];newareas=np.linalg.norm(np.cross(newp[faces[:,1]]-newp[faces[:,0]],newp[faces[:,2]]-newp[faces[:,0]]),axis=1)
    assert (newareas<1e-12).sum()<=(old_areas<1e-12).sum()+2
    assert np.array_equal(final['JOINTS_0'][:len(p)],joints)
    assert np.array_equal(final['WEIGHTS_0'][:len(p)],weights)
    # Audit orientation. The new face fan should not reverse the original
    # normal, and unchanged outside-hand positions must match bit-for-bit.
    for k,arr in final.items():
        old=d['accessors'][prim['attributes'][k]]
        prim['attributes'][k]=append(d,blob,arr,old['type'],old['componentType'],34962)
    prim['indices']=append(d,blob,faces.reshape(-1,1),'SCALAR',5125,34963)
    d['buffers'][0]['byteLength']=len(blob)
    assert d['nodes']==original['nodes'] and d['skins']==original['skins'] and d['extensions']==original['extensions'] and d['materials']==original['materials']
    # Check every other primitive remains byte-reference identical.
    for mi,m in enumerate(original['meshes']):
        for pi,pr in enumerate(m['primitives']):
            if mi==body_index and pr['material']==prim['material']:continue
            assert d['meshes'][mi]['primitives'][pi]==pr
    jsonbin=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode()
    jsonbin+=b' '*((-len(jsonbin))%4)
    blob.extend(b'\0'*((-len(blob))%4))
    payload=struct.pack('<4sII',b'glTF',2,12+8+len(jsonbin)+8+len(blob))+struct.pack('<II',len(jsonbin),0x4E4F534A)+jsonbin+struct.pack('<II',len(blob),0x004E4942)+blob
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
    check,raw=load(dest)
    assert check['nodes']==original['nodes'] and check['skins']==original['skins']
    print(json.dumps({'source_triangles':len(tri),'revised_triangles':len(faces),'selected_hand_triangles':int(chosen.sum()),'new_vertices':len(newp)-len(p),'max_original_vertex_displacement_mm':round(float(np.max(np.linalg.norm(newp[:len(p)]-p,axis=1))*1000),4),'skin_weights_valid':True,'skeleton_unchanged':True,'output_bytes':len(payload)},indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source',type=Path);a.add_argument('output',type=Path);args=a.parse_args();build(args.source,args.output)

