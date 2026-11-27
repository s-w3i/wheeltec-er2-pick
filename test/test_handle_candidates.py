import numpy as np
from wheeltec_er2_pick.er2_vision import View

def test_only_depth_supported_strand_is_offered():
    depth=np.full((101,101),.31)
    depth[10:91,73:76]=.3
    view=View(np.zeros((101,101,3),np.uint8),depth,
              np.array([[500,0,50],[0,500,50],[0,0,1]]),np.eye(4))
    points=view.handle_candidates([[[100,300],[900,300]],[[100,700],[900,700]]],np.zeros(3))
    assert len(points)>1 and all(x==730 for y,x in points)
    view.infer=lambda *args: {'visible':True,'candidate_id':2}
    assert view.choose_handle('bag',points,{})['point']==points[1]

def test_tilted_background_is_not_a_cord():
    depth=np.tile(np.linspace(.28,.32,101),(101,1))
    view=View(np.zeros((101,101,3),np.uint8),depth,
              np.array([[500,0,50],[0,500,50],[0,0,1]]),np.eye(4))
    assert not view.handle_candidates([[[100,500],[900,500]]],np.zeros(3))
    depth[:]=np.nan
    depth[:,49:52]=.30
    assert not view.handle_candidates([[[100,500],[900,500]]],np.zeros(3))
