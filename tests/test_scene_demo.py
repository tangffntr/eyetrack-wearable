import numpy as np

from eyetrack.scene_demo import direction_basis, nearest_index, project_direction


def test_reference_direction_projects_to_center_and_axes_are_consistent():
    basis=direction_basis([[0,0,-1],[0,0,-1]])
    point,status=project_direction([0,0,-1],basis,1280,720)
    assert status=='illustrative_point'
    assert np.allclose(point,[640,360])
    assert project_direction([.1,0,-1],basis,1280,720)[0][0]>640
    assert project_direction([0,.1,-1],basis,1280,720)[0][1]>360


def test_behind_and_out_of_view_are_not_clamped():
    basis=direction_basis([[0,0,-1]])
    assert project_direction([0,0,1],basis,1280,720)[1]=='behind_assumed_view'
    point,status=project_direction([5,0,-1],basis,1280,720)
    assert status=='outside_assumed_view' and point[0]>1280


def test_nearest_timestamp_includes_invalid_neighbors_and_boundaries():
    times=[100,110,130]
    assert nearest_index(times,109)==1
    assert nearest_index(times,0)==0
    assert nearest_index(times,999)==2
    assert nearest_index(times,120)==1
