import base64

import numpy as np
import pytest

from wheeltec_er2_pick import er2_grasp
from wheeltec_er2_pick.er2_vision import View, png


@pytest.mark.parametrize('retained', [True, False, None])
def test_retention_uses_before_and_after_head_views(tmp_path, monkeypatch, retained):
    before = np.zeros((2, 2, 3), dtype=np.uint8)
    after = np.full_like(before, 255)

    (tmp_path / 'before_close.png').write_bytes(png(before))
    (tmp_path / 'wrist_after_lift.png').write_bytes(png(after))

    def infer(stage, target, image, key, context, head_image, wrist_pair=None):
        if stage == 'head':
            return {'visible': True, 'point': [500, 500]}
        assert stage == 'after_lift'
        assert [base64.b64decode(frame) for frame in wrist_pair] == [png(before), png(after)]
        assert base64.b64decode(head_image) == png(before)
        assert base64.b64decode(image) == png(after)
        return {'visible': retained, 'reason': 'retention check'}

    monkeypatch.setattr(er2_grasp, 'infer', infer)
    view = View(before, np.ones((2, 2)), np.eye(3), np.eye(4))
    view.infer = er2_grasp.recorded_inference('test', tmp_path)
    view.ask('head', 'paper bag')
    view.image = after
    if retained:
        assert view.ask('after_lift', 'paper bag')['visible'] is True
    else:
        with pytest.raises(RuntimeError, match='after_lift'):
            view.ask('after_lift', 'paper bag')
    assert (tmp_path / 'after_lift.png').read_bytes() == png(after)
