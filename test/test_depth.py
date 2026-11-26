import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo, Image

from wheeltec_er2_pick.er2_vision import images, View


def registered_camera(height, width):
    info = CameraInfo(height=height, width=width, k=[491., 0., 316., 0., 491., 213., 0., 0., 1.])
    info.header.frame_id = 'gripper_camera_color_optical_frame'
    return info


def test_deployed_wrist_crop_and_depth_units():
    color = registered_camera(480, 640)
    depth = registered_camera(400, 640)
    rgb = Image(header=color.header, height=480, width=640, step=1920,
                encoding='bgr8', data=bytes([3, 2, 1]) * (480 * 640))
    z = Image(header=depth.header, height=400, width=640, step=1280, encoding='16UC1',
              is_bigendian=1, data=np.full((400, 640), 420, dtype='>u2').tobytes())
    im, metric, k = images(rgb, z, color, depth)
    np.testing.assert_array_equal(im[0, 0], [1, 2, 3])
    np.testing.assert_allclose(metric[:400], .42)
    assert np.isnan(metric[400:]).all()
    with pytest.raises(ValueError, match='missing foreground depth'):
        View(im, metric, k, np.eye(4)).point(450, 320)
    depth.k[2] += 1
    with pytest.raises(ValueError, match='grid mismatch'):
        images(rgb, z, color, depth)
    depth.header.frame_id = z.header.frame_id = 'unregistered'
    with pytest.raises(ValueError, match='optical frame'):
        images(rgb, z, color, depth)
