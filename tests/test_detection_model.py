import math

import numpy as np

from eyetrack.cli import clean
from eyetrack.detection import assess_detection
from eyetrack.model3d import EyeModel, assess_model, model_columns


SETTINGS = {"min_confidence": .6, "min_axis_px": 20, "max_axis_px": 150}


def test_ellipse_gate_rejects_nonfinite_and_degenerate():
    result = {"ellipse": {"center": [160,120], "axes": [50,70], "angle": 20}, "confidence": .9}
    assert assess_detection(result, (320,240), SETTINGS) == "valid"
    result["ellipse"]["axes"][0] = 0
    assert assess_detection(result, (320,240), SETTINGS) == "implausible_axes"
    result["ellipse"]["axes"][0] = float("nan")
    assert assess_detection(result, (320,240), SETTINGS) == "nonfinite_detection"


def test_ellipse_coordinates_and_confidence():
    assert assess_detection({}, (320,240), SETTINGS) == "invalid_ellipse"
    result = {"ellipse": {"center": [350,120], "axes": [50,70], "angle": 20}, "confidence": .9}
    assert assess_detection(result, (320,240), SETTINGS) == "center_out_of_frame"
    result["ellipse"]["center"] = [120,100]
    result["confidence"] = .2
    assert assess_detection(result, (320,240), SETTINGS) == "low_confidence"


def model_result():
    return {"confidence": .95, "model_confidence": 1., "sphere": {"center": [0,0,30], "radius": 10},
            "circle_3d": {"normal": [0,0,-1], "center": [0,0,20], "radius": 2}}


def test_model_direction_convention_and_invalid_radius():
    result = model_result()
    columns = model_columns(result)
    assert columns["model_yaw_deg"] == 0
    assert columns["model_pitch_deg"] == 0
    assert assess_model(result, .6) == "model_estimate"
    result["circle_3d"]["radius"] = -1
    assert assess_model(result, .6) == "invalid_model_geometry"


def test_model_columns_keep_model_and_detection_confidence_separate():
    result = model_result()
    result["model_confidence"] = .1
    columns = model_columns(result)
    assert columns["confidence_3d"] == .95
    assert columns["model_confidence"] == .1
    assert assess_model(result, .6) == "model_out_of_range"


def test_rejects_nonfinite_model_confidence_and_circle_center():
    result = model_result()
    result["model_confidence"] = float("nan")
    assert assess_model(result, .6) == "nonfinite_model"
    result = model_result()
    result["circle_3d"]["center"][0] = float("inf")
    assert assess_model(result, .6) == "nonfinite_model"


def test_clean_converts_nested_nonfinite_numpy():
    result = clean({"x":np.array([1.,np.nan]),"y":np.float64(np.inf),"n":np.int64(2)})
    assert result == {"x":[1.,None],"y":None,"n":2}


def test_model_timestamp_duplicate_is_explicit():
    class FakeDetector:
        def update_and_detect(self, result, gray):
            self.timestamp = result["timestamp"]
            return model_result()

    model = EyeModel.__new__(EyeModel)
    model.detector = FakeDetector()
    model.settings = {"min_confidence":.6,"max_input_gap_seconds":.1,"warmup_seconds":5}
    model.first_valid_time = 0.
    model.last_valid_time = 1.
    result, _ = model.update({"timestamp":1.},np.zeros((2,2),np.uint8))
    assert math.isclose(result["model_input_timestamp_s"],1.000001)
    assert model.detector.timestamp > 1.
