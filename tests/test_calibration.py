import numpy as np
import pytest

from eyetrack.calibration import attach_roles,robust_keep,summarize_errors
from eyetrack.scene_targets import order_quad


def test_robust_window_excludes_blink_outlier():
    data=np.vstack([np.tile([100.,50.],(20,1)),[150.,130.]])
    keep=robust_keep(data)
    assert keep[:-1].all() and not keep[-1]


def test_target_roles_remain_separated_and_last_stable_window_used():
    segments=[{'segment':0,'duration_s':9.,'target_norm':[.5,.5],'start_host_us':1000000,'end_host_us':10000000},
              {'segment':1,'duration_s':3.,'target_norm':[.3,.3],'start_host_us':11000000,'end_host_us':14000000}]
    manifest={'slides':[{'kind':'target','role':'prepare_not_fit','x_norm':.5,'y_norm':.5,'duration_s':5.,'target_id':'CENTER','slide':1},
                        {'kind':'target','role':'fit','x_norm':.5,'y_norm':.5,'duration_s':4.,'target_id':'C5','slide':2},
                        {'kind':'target','role':'validation_unseen','x_norm':.3,'y_norm':.3,'duration_s':3.,'target_id':'V1','slide':3}]}
    rows=attach_roles(segments,manifest)
    assert rows[0]['window_start_us']==7600000
    assert rows[1]['role']=='validation_unseen'
    assert rows[0]['window_end_us']==9750000


def test_manifest_mismatch_stops_instead_of_fabricating_targets():
    with pytest.raises(ValueError):attach_roles([],{'slides':[{'kind':'target','role':'fit'}]})


def test_order_quad_and_error_metrics():
    q=order_quad([[100,100],[10,100],[100,5],[10,5]])
    assert np.allclose(q,[[10,5],[100,5],[100,100],[10,100]])
    assert summarize_errors([3,4])['median_px']==3.5
