import cv2
import numpy as np

from eyetrack.diagnostics import PreviewWriter


def test_preview_writes_distinct_sizes_and_samples_by_time(tmp_path):
    writer = PreviewWriter(tmp_path, (320,240), 30)
    row = {
        "frame":1,"timestamp_s":0.,"status_2d":"valid","status_3d":"model_estimate",
        "pupil_x_px":160.,"pupil_y_px":120.,"ellipse_axis0_px":40.,"ellipse_axis1_px":50.,
        "ellipse_angle_deg":10.,"confidence_2d":.9,"confidence_3d":.9,"model_confidence":1.,
        "sphere_x":0.,"sphere_y":0.,"sphere_z":30.,"sphere_radius":10.,
        "circle_center_x":0.,"circle_center_y":0.,"circle_center_z":20.,
        "normal_x":0.,"normal_y":0.,"normal_z":-1.,"pupil_radius_model":2.,
    }
    gray = np.full((240,320),128,np.uint8)
    writer.write(gray,row)
    writer.write(gray,dict(row,frame=2,timestamp_s=.008))
    writer.write(gray,dict(row,frame=3,timestamp_s=.04,status_3d="invalid_2d"))
    writer.close()
    for name, size in [("pupil_overlay.mp4",(320,240)),("model_preview.mp4",(960,540))]:
        cap=cv2.VideoCapture(str(tmp_path/name))
        assert cap.isOpened()
        count=0
        while True:
            ok,image=cap.read()
            if not ok:break
            assert (image.shape[1],image.shape[0]) == size
            count += 1
        cap.release()
        assert count==2
