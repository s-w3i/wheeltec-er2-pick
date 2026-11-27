"""Synchronized registered RGB-D observations, transforms, and pixel grounding."""
import struct
import time
import zlib

import message_filters
import numpy as np
import PyKDL
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


def transform_matrix(t, q):
    rot = PyKDL.Rotation.Quaternion(q.x, q.y, q.z, q.w)
    out = np.eye(4)
    out[:3, :3] = [[rot[i, j] for j in range(3)] for i in range(3)]
    out[:3, 3] = [t.x, t.y, t.z]
    return out


def png(rgb):
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
    h, w = rgb.shape[:2]
    pixels = b''.join(b'\0' + row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(pixels, 3)) + chunk(b'IEND', b''))


def images(rgb, dep, info, depth_info=None):
    shape = (rgb.height, rgb.width)
    if not rgb.header.frame_id or not rgb.header.frame_id == dep.header.frame_id == info.header.frame_id:
        raise ValueError('Depth must be registered to the color optical frame')
    if shape != (info.height, info.width) or rgb.encoding not in ('rgb8', 'bgr8'):
        raise ValueError('Color image and calibration disagree or unsupported encoding')
    image = np.ndarray((*shape, 3), np.uint8, buffer=rgb.data, strides=(rgb.step, 3, 1))
    if rgb.encoding == 'bgr8':
        image = image[:, :, ::-1]
    types = {'16UC1': 'u2', '32FC1': 'f4'}
    if dep.encoding not in types:
        raise ValueError(f'Unsupported depth encoding: {dep.encoding}')
    dtype = np.dtype(('>' if dep.is_bigendian else '<') + types[dep.encoding])
    z = np.ndarray((dep.height, dep.width), dtype, buffer=dep.data, strides=(dep.step, dtype.itemsize))
    if dep.encoding == '16UC1':
        z = z.astype(np.float32) * .001
    k = np.asarray(info.k).reshape(3, 3)
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError('Color intrinsics unavailable')
    if z.shape != shape:
        # Deployed wrist publishes a shorter registered grid with the same pixel origin.
        if (depth_info is None or depth_info.header.frame_id != info.header.frame_id
                or (depth_info.height, depth_info.width) != z.shape
                or not np.allclose(depth_info.k, info.k)
                or not np.array_equal(depth_info.d, info.d)
                or depth_info.distortion_model != info.distortion_model
                or dep.height > rgb.height or dep.width > rgb.width):
            raise ValueError('Depth grid mismatch: need matching registered depth CameraInfo')
        aligned = np.full(shape, np.nan, dtype=np.float32)
        aligned[:dep.height, :dep.width] = z
        z = aligned
    if any(info.d):
        if info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
            raise ValueError(f'Unsupported camera distortion: {info.distortion_model}')
        import cv2
        maps = cv2.initUndistortRectifyMap(k, np.asarray(info.d), None, k, shape[::-1], cv2.CV_32FC1)
        image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
        z = cv2.remap(z.astype(np.float32), *maps, cv2.INTER_NEAREST, borderValue=float('nan'))
    return image, z, k


class Cameras:
    def __init__(self, node):
        self.node = node
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, node)
        self.frames = {}
        self.syncs = []
        self.ask = None
        self.depth_infos = {}
        self.depth_sub = node.create_subscription(
            CameraInfo, '/gripper_camera/depth/camera_info', self.remember_depth_info,
            qos_profile_sensor_data)
        for name in ('head_camera', 'gripper_camera'):
            subs = [message_filters.Subscriber(node, typ, f'/{name}/{topic}', qos_profile=qos_profile_sensor_data)
                    for typ, topic in [(Image, 'color/image_raw'), (Image, 'depth/image_raw'), (CameraInfo, 'color/camera_info')]]
            sync = message_filters.ApproximateTimeSynchronizer(subs, 12, .04)
            sync.registerCallback(lambda *msgs, camera=name: self.frames.update({camera: msgs}))
            self.syncs.append((subs, sync))

    def remember_depth_info(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        self.depth_infos[stamp] = msg
        if len(self.depth_infos) > 20:
            del self.depth_infos[min(self.depth_infos)]

    def tf(self, parent, child, stamp=None):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                transform=self.buffer.lookup_transform(parent, child, stamp or Time()).transform
                return transform_matrix(transform.translation,transform.rotation)
            except TransformException:
                rclpy.spin_once(self.node, timeout_sec=.02)
        raise RuntimeError(f'Missing transform from {child} to {parent}')

    def capture(self, name):
        start = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.05)
            if name not in self.frames:
                continue
            rgb, dep, info = self.frames[name]
            stamp = Time.from_msg(rgb.header.stamp)
            if start == 0 or stamp.nanoseconds <= start:
                if start == 0:
                    start = self.node.get_clock().now().nanoseconds
                continue
            depth_stamp = Time.from_msg(dep.header.stamp).nanoseconds
            if depth_stamp <= start or stamp.nanoseconds > self.node.get_clock().now().nanoseconds + 50_000_000:
                continue
            d_info = None
            if (rgb.height, rgb.width) != (dep.height, dep.width):
                nearest = min(self.depth_infos, key=lambda t: abs(t-depth_stamp), default=None)
                if name != 'gripper_camera':
                    raise ValueError('Head depth grid must match color')
                if nearest is None or abs(nearest-depth_stamp) > 40_000_000:
                    continue
                d_info = self.depth_infos[nearest]
            im, z, k = images(rgb, dep, info, d_info)
            try:
                view=View(im, z, k, self.tf('base_footprint', info.header.frame_id, stamp))
                view.infer = self.ask
                if name=='gripper_camera':
                    view.fingers=[self.tf('base_footprint',f,stamp) for f in ('link7','link8')]
            except RuntimeError:
                # A new TF listener can start after the first synchronized image.
                # Discard that image and use the next timestamp covered by its buffer.
                continue
            return view
        raise RuntimeError(f'No fresh synchronized frame from {name}')


class View:
    def __init__(self, image, depth, k, tf):
        self.infer = None
        self.image, self.depth, self.k, self.tf = image, depth, k, tf

    def ask(self, stage, target, context=None, mark=None):
        image = self.image
        if mark is not None:
            image = image.copy()
            row, col = self.pixel(mark)
            y, x = np.ogrid[:image.shape[0], :image.shape[1]]
            radius_sq = (y-row)**2 + (x-col)**2
            image[(radius_sq >= 36) & (radius_sq <= 64)] = [0, 255, 255]
        data = png(image)
        reply = self.infer(stage, target, data, context)
        if reply.get('visible') is not True:
            message = f"ER2 rejected {target} at {stage}: {reply.get('reason','not visible')}"
            if stage in ('wrist', 'side_wrist', 'handle_trace', 'handle_choice'):
                raise ValueError(message)
            raise RuntimeError(message)
        return reply

    def pixel(self, point):
        if not isinstance(point, list) or len(point) != 2 or any(type(v) not in (float, int) or not 0 <= v <= 1000 for v in point):
            raise ValueError('Expected ER2 point [y,x] in 0..1000')
        return np.rint(np.asarray(point) * (np.asarray(self.depth.shape) - 1) / 1000).astype(int)

    def xyz(self, y, x, depth):
        v = np.stack([(x-self.k[0, 2])*depth/self.k[0, 0], (y-self.k[1, 2])*depth/self.k[1, 1], depth], axis=-1)
        return v @ self.tf[:3,:3].T + self.tf[:3,3]

    def point(self, y, x, *, thin=False):
        patch = self.depth[max(0,y-2):y+3, max(0,x-2):x+3]
        valid = patch[np.isfinite(patch) & (patch>.065) & (patch<3)]
        if thin:
            # Use the selected ray on a narrow strip; the surrounding patch may see through a loop.
            central = self.depth[y,x]
            nearby = valid[abs(valid-central)<.004]
            if not np.isfinite(central) or len(nearby)<3:
                raise ValueError('Point at visible material with consistent depth, away from the opening')
            return self.xyz(y,x,np.median(nearby))
        if len(valid)<12 or np.ptp(np.percentile(valid,[10,90]))>.04:
            raise ValueError('ER2 point has mixed or missing foreground depth')
        return self.xyz(y, x, np.median(valid))

    def cord_in_front(self,y,x,normal):
        """Look for farther measured surfaces on both sides of the traced cord."""
        h,w=self.depth.shape
        center=self.depth[y,x]
        for radius in (8,16,24):
            flanks=np.rint(np.array([y,x])+np.array([-radius,radius])[:,None]*normal).astype(int)
            if not all(1<=r<h-1 and 1<=c<w-1 for r,c in flanks):
                continue
            for r,c in flanks:
                patch=self.depth[r-1:r+2,c-1:c+2]
                valid=patch[np.isfinite(patch)&(patch>.065)&(patch<3)]
                if len(valid)<5 or np.median(valid)<=center+.004:
                    break
            else:
                return True
        return False

    def handle_candidates(self, traces, anchor):
        """Sample ER2's cord centerlines in this frame, keeping depth-supported pixels."""
        if not isinstance(traces,list) or len(traces)>4:
            raise ValueError('Expected up to four visible handle segments')
        h,w=self.depth.shape
        points=[]
        sampled=set()
        depth_ok=foreground_ok=location_ok=0
        for line in traces:
            if not isinstance(line,list) or not 2<=len(line)<=32:
                raise ValueError('Expected a polyline along the cord')
            pixels=[self.pixel(p) for p in line]
            for start,end in zip(pixels,pixels[1:]):
                delta=end-start
                length=np.linalg.norm(delta)
                if length==0:
                    continue
                normal=np.array([-delta[1],delta[0]])/length
                centerline=np.linspace(start,end,1+int(length))
                for offset in (0,-1,1,-2,2,-3,3,-4,4):
                    for y,x in np.rint(centerline+offset*normal).astype(int):
                        if not (0<=y<h and 0<=x<w) or (y,x) in sampled:
                            continue
                        sampled.add((y,x))
                        try:
                            xyz=self.point(y,x,thin=True)
                        except ValueError:
                            continue
                        depth_ok+=1
                        if not self.cord_in_front(y,x,normal):
                            continue
                        foreground_ok+=1
                        if np.linalg.norm(xyz[:2]-anchor[:2])>=.082:
                            continue
                        location_ok+=1
                        if all((y-r)**2+(x-c)**2>=16**2 for r,c in points):
                            points.append((y,x))
        print(f'Handle band: {len(sampled)} sampled, {depth_ok} consistent depth, '
              f'{foreground_ok} in front of both flanks, {location_ok} within target',flush=True)
        return [[round(1000*y/(h-1)),round(1000*x/(w-1))] for y,x in points]

    def choose_handle(self,target,points,context):
        import cv2
        image=self.image.copy()
        for idx,p in enumerate(points,1):
            y,x=self.pixel(p)
            cv2.circle(image,(x,y),4,(0,255,255),1)
            cv2.putText(image,str(idx),(max(0,x-14),max(13,y-6)),
                        cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1,cv2.LINE_AA)
        reply=self.infer('handle_choice',target,png(image),dict(context,candidate_points=points))
        idx=reply.get('candidate_id')
        if reply.get('visible') is not True or type(idx) is not int or not 1<=idx<=len(points):
            raise ValueError('ER2 could not select a marked cord point: '+str(reply.get('reason','')))
        return dict(reply,point=points[idx-1],mode='local_feature',feature='handle')

    def cloud(self):
        ys,xs = np.indices(self.depth.shape)
        valid = np.isfinite(self.depth) & (self.depth>.065) & (self.depth<3)
        return self.xyz(ys[valid],xs[valid],self.depth[valid])

    def support_height(self,seed):
        cloud=self.cloud()
        distance=np.linalg.norm(cloud[:,:2]-seed[:2],axis=1)
        local=cloud[(distance>.065)&(distance<.20)&(cloud[:,2]<=seed[2]+.006),2]
        if len(local)<80:
            raise ValueError('No measured support near the target')
        bins,count=np.unique(np.rint(local/.005).astype(int),return_counts=True)
        level=bins[count.argmax()]*.005
        plane=local[abs(local-level)<.006]
        if len(plane)<max(80,.20*len(local)):
            raise ValueError('Ambiguous tabletop height')
        return float(np.median(plane))

    def project_to_level(self,pixel,z):
        y,x=pixel
        ray=self.xyz(y,x,1.)-self.tf[:3,3]
        if abs(ray[2])<.5:
            raise ValueError('Expected an overhead view')
        return self.tf[:3,3]+ray*((z-self.tf[2,3])/ray[2])

    def grasp(self,reply,support,aperture):
        mode=reply.get('mode')
        if mode not in ('surface_center','local_feature') or not isinstance(reply.get('feature'),str):
            raise ValueError('ER2 must specify a grasp feature and centering mode')
        seed=self.point(*self.pixel(reply['point']),thin=mode=='local_feature')
        if seed[2]<=support+.006:
            raise ValueError('The chosen point sees the support through the target; select a point on solid material')
        edges=reply.get('edges')
        if not isinstance(edges,list) or len(edges)!=2:
            raise ValueError('ER2 must give two opposing contact edges')
        a,b=[self.project_to_level(self.pixel(edge),seed[2]) for edge in edges]
        axis=b[:2]-a[:2]
        width=float(np.linalg.norm(axis))
        if not .002<width<=aperture or np.linalg.norm((a+b)[:2]/2-seed[:2])>max(.006,width*.25):
            raise ValueError(f'Invalid contact pair or proposed width {width*1000:.1f} mm exceeds jaw opening')
        axis/=width
        center=(a+b)/2
        if mode=='surface_center':
            cloud=self.cloud()
            local=cloud[(abs(cloud[:,2]-seed[2])<.003)&(np.linalg.norm(cloud[:,:2]-seed[:2],axis=1)<.085)]
            if len(local)<60:
                raise ValueError('Insufficient depth on the selected grasp surface')
            # Orthogonal extent centers rectangular and round tops without fitting an OBB.
            cross=np.array([-axis[1],axis[0]])
            basis=np.stack((axis,cross))
            bounds=np.percentile(local[:,:2]@basis.T,[.5,99.5],axis=0)
            measured=bounds[1,0]-bounds[0,0]
            if measured>aperture or abs(measured-width)>max(.010,width*.25):
                raise ValueError('Depth and ER2 disagree on the grasp width')
            center=np.r_[bounds.mean(axis=0)@basis,np.median(local[:,2])]
        depth=reply.get('insertion_mm')
        if type(depth) not in (int,float) or not 2<=depth<=52:
            raise ValueError('ER2 insertion must be within the 2–52 mm usable finger range')
        insertion=float(depth)/1000
        if center[2]-insertion<support+.006:
            raise ValueError('Proposed fingertip depth intersects the measured support')
        return center, float(np.arctan2(axis[1],axis[0])), insertion
