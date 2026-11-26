"""Construct approach frames and measure horizontal grasp sections from RGB-D."""
import math
from pathlib import Path
import yaml
import numpy as np


FINGER_SECTIONS=yaml.safe_load((Path(__file__).with_name('data')/'finger_sections.yaml').read_text())


def number(reply,key,low,high):
    value=reply.get(key)
    if type(value) not in (int,float) or not low<=value<=high:
        raise ValueError(f'{key} must be between {low} and {high}')
    return float(value)


def direction(azimuth,elevation):
    """Travel toward the object, elevation in radians below horizontal."""
    return np.array([math.cos(elevation)*math.cos(azimuth),
                     math.cos(elevation)*math.sin(azimuth),-math.sin(elevation)])


def approach_frame(position,forward,jaw):
    z=forward/np.linalg.norm(forward)
    x=jaw-z*np.dot(z,jaw)
    if np.linalg.norm(x)<.05:
        raise ValueError('Closing direction is parallel to approach')
    x/=np.linalg.norm(x)
    frame=np.eye(4)
    frame[:3,:3]=np.column_stack((x,np.cross(z,x),z))
    frame[:3,3]=position
    return frame


def round_section(cloud,anchor,height):
    """Fit the visible arc at the requested height; reject flat or poorly observed arcs."""
    points=cloud[(abs(cloud[:,2]-height)<.0018)&
                 (np.linalg.norm(cloud[:,:2]-anchor[:2],axis=1)<.072),:2]
    if len(points)<18:
        return None
    origin=points.mean(axis=0)
    xy=points-origin
    for _ in range(2):
        A=np.column_stack((2*xy,np.ones(len(xy))))
        q=np.linalg.lstsq(A,(xy*xy).sum(axis=1),rcond=None)[0]
        dist=np.linalg.norm(xy-q[:2],axis=1)
        radius=np.median(dist)
        keep=abs(dist-radius)<.0018
        if keep.sum()<18 or keep.mean()<.78:
            return None
        xy=xy[keep]
    angle=np.sort(np.arctan2(*(xy-q[:2]).T[::-1]))
    coverage=2*math.pi-np.diff(np.r_[angle,angle[0]+2*math.pi]).max()
    center=origin+q[:2]
    if coverage<1.35 or not .006<radius<.075 or np.linalg.norm(center-anchor[:2])>.03:
        return None
    return np.r_[center,height],float(2*radius)


def width_samples(cloud,anchor,support,view=None):
    result={}
    for mm in (12,15,18,21,25,30,40,55,70,85,100):
        section=round_section(cloud,anchor,support+mm/1000)
        if section is None:
            continue
        center, width = section
        diameter = round(width*1000, 1)
        if view is None:
            result[str(mm)] = diameter
            continue
        # Project the camera-facing surface of the measured band into this wrist view.
        towards = view.tf[:2, 3] - center[:2]
        if np.linalg.norm(towards) < .001:
            continue
        front = center.copy()
        front[:2] += .5 * width * towards / np.linalg.norm(towards)
        optical = view.tf[:3, :3].T @ (front - view.tf[:3, 3])
        if optical[2] <= 0:
            continue
        u, v, _ = view.k @ (optical / optical[2])
        h, w = view.depth.shape
        x, y = round(u), round(v)
        if 0 <= x < w and 0 <= y < h and abs(view.depth[y,x] - optical[2]) < .004:
            result[str(mm)] = {'width_mm': diameter,
                               'point': [round(1000*v/(h-1)), round(1000*u/(w-1))]}
    return result


def underside(tip,forward):
    vertical=np.sqrt(max(0.,1.-forward[2]**2))
    return min(tip[2]-back*forward[2]-half*vertical for back,half in
               ((0,.0105),(.016,.014),(.032,.0165),(.051,.0205),(.065,.024),(.09,.029)))


def finger_surface_returns(points, frame, mesh_name):
    """Match measured depth to the rendered finger surface, in the link frame."""
    local=(points-frame[:3,3])@frame[:3,:3]
    matched=np.zeros(len(local),dtype=bool)
    if not len(local):
        return matched
    path=Path(__file__).with_name('data')/mesh_name
    layout=np.dtype([('normal','<f4',3),('vertices','<f4',(3,3)),('attribute','<u2')])
    triangles=np.fromfile(path,dtype=layout,offset=84)['vertices']
    margin=.002
    lower=triangles.min(axis=1)-margin
    upper=triangles.max(axis=1)+margin
    overlap=((lower<=local.max(axis=0))&(upper>=local.min(axis=0))).all(axis=1)
    for tri,lo,hi in zip(triangles[overlap],lower[overlap],upper[overlap]):
        ids=np.flatnonzero(~matched & ((local>=lo)&(local<=hi)).all(axis=1))
        if not len(ids):
            continue
        edges=np.roll(tri,-1,axis=0)-tri
        normal=np.cross(edges[0],edges[1])
        length=np.linalg.norm(normal)
        if length<1e-12:
            continue
        normal/=length
        delta=local[ids,None,:]-tri
        plane=abs(delta[:,0,:]@normal)<=margin
        inside=(np.cross(edges,delta)@normal>=-margin*np.linalg.norm(edges,axis=1)).all(axis=1)
        matched[ids[plane & inside]]=True
    return matched


def side_grasp(view,reply,anchor,support,aperture,forward,jaw):
    advance=number(reply,'insertion_mm',2,45)/1000
    visible=view.point(*view.pixel(reply['point']),thin=reply.get('mode')=='local_feature')
    if np.linalg.norm(visible[:2]-anchor[:2])>.082 or visible[2]<=support:
        raise ValueError('Wrist point falls outside the target or on the table')
    cloud=view.cloud()
    height=visible[2]
    if reply.get('mode')=='round_body':
        section=round_section(cloud,anchor,height)
        if section is None:
            raise ValueError('No supported round section at selected contact height')
        center,width=section
        # Check the opening at the upper edge of the finite-height fingertip pad.
        upper=round_section(cloud,anchor,height+.008)
        if upper is not None and upper[1]>aperture:
            raise ValueError('Upper edge of the open finger pads cannot clear this band')
    elif reply.get('mode')=='local_feature':
        edges=reply.get('edges')
        if not isinstance(edges,list) or len(edges)!=2:
            raise ValueError('Two wrist contact edges required')
        depth=(view.tf[:3,:3].T@(visible-view.tf[:3,3]))[2]
        points=np.array([view.xyz(*view.pixel(e),depth) for e in edges])
        span=points[1]-points[0]
        closing=span-forward*(span@forward)
        width=np.linalg.norm(closing)
        if width<.002:
            raise ValueError('Two distinct edges across the finger closing direction are required')
        closing/=width
        jaw=closing if closing@jaw>=0 else -closing
        center=points.mean(axis=0)
        if np.linalg.norm(center-visible)>.025 or abs(center[2]-height)>.012:
            raise ValueError('Wrist feature and edge heights disagree')
    else:
        raise ValueError('Unsupported side contact geometry')
    if not .002<width<=aperture-.0005:
        raise ValueError(f'{width*1000:.1f} mm feature cannot clear the open jaws')
    tip=center+advance*forward
    normal=np.cross(forward,jaw)
    delta=cloud-center
    along=delta@forward
    across=abs(delta@jaw)
    up=abs(delta@normal)
    # Only solid parts of the open gripper can obstruct entry. The gap accepts the feature.
    palm_end=FINGER_SECTIONS[-1][1]
    obstructed=((along>=advance-.16)&(along<=advance-palm_end)&(up<.029)&(across<aperture/2+.012))
    for near,far,pad_width,inner,outer in FINGER_SECTIONS:
        low=tip[2]-near*forward[2]-(aperture/2+outer)*abs(jaw[2])-pad_width/2*abs(normal[2])
        if low<support+.002:
            raise ValueError('Open fingers would intersect the measured table')
        obstructed|=((along>=advance-far-.065)&(along<=advance-near)&(up<=pad_width/2)&
                     (across>=aperture/2+inner)&(across<=aperture/2+outer))
    if underside(tip,forward)<support+.002:
        raise ValueError('Selected approach leaves insufficient clearance under the hand')
    obstructed&=cloud[:,2]>support+.003
    # Remove only returns inside the actual open finger geometry at the image timestamp.
    corridor=cloud[obstructed]
    is_finger=np.zeros(len(corridor),dtype=bool)
    for frame,mesh in zip(view.fingers,('18_link7.STL','19_link8.STL')):
        is_finger |= finger_surface_returns(corridor,frame,mesh)
    if np.count_nonzero(~is_finger)>15:
        remaining=corridor[~is_finger]
        raise ValueError(f'Observed obstacle in side path ({len(remaining)} samples at {remaining.mean(axis=0).round(3)} in base frame)')
    return center,tip,jaw
