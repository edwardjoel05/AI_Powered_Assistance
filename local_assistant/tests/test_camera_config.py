import os
import time

import numpy as np
import pytest

from apa_local.camera import SharedFrameCamera, parse_source, scaled_size
from apa_local.config import Config, load_config


@pytest.mark.parametrize("w,h,maxw,expected", [
    (1920, 1080, 640, (640, 360)),    # 16:9 stays 16:9
    (3280, 2464, 640, (640, 480)),    # IMX219 full sensor 4:3 stays 4:3
    (1280, 720, 1920, (1280, 720)),   # never upscaled
])
def test_scaled_size_keeps_aspect(w, h, maxw, expected):
    assert scaled_size(w, h, maxw) == expected


def test_encoded_frame_not_stretched():
    cv2 = pytest.importorskip("cv2")
    from apa_local.camera import encode_frame
    import base64

    frame = np.zeros((2464, 3280, 3), np.uint8)
    b64 = encode_frame(frame, 640, 75)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (480, 640)


def test_shared_frame_camera(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "latest.jpg"
    cam = SharedFrameCamera(str(path), max_width=320, max_age_s=2.0)
    assert cam.jpeg_b64() is None  # no file yet
    cv2.imwrite(str(path), np.zeros((720, 1280, 3), np.uint8))
    assert cam.jpeg_b64() is not None
    old = time.time() - 10
    os.utime(path, (old, old))
    assert cam.jpeg_b64() is None  # stale frames are ignored


def test_parse_source():
    assert parse_source("0") == 0
    assert parse_source("nvarguscamerasrc ! appsink") == "nvarguscamerasrc ! appsink"


def test_load_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  context_tokens: 2048\ncamera:\n  source: 1\n")
    cfg = load_config(p)
    assert cfg.llm.context_tokens == 2048
    assert cfg.camera.source == "1"
    assert cfg.llm.max_tokens == Config().llm.max_tokens


def test_unknown_config_key_is_an_error(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  contxt_tokens: 2048\n")
    with pytest.raises(ValueError, match="llm.contxt_tokens"):
        load_config(p)


def test_repo_config_loads():
    cfg = load_config()
    assert cfg.llm.context_tokens == 4096


def test_blank_yaml_value_keeps_default(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  base_url:\n")
    assert load_config(p).llm.base_url == Config().llm.base_url


def test_frame_sharer_feeds_shared_camera(tmp_path):
    pytest.importorskip("cv2")
    from apa_local.frame_share import FrameSharer

    path = tmp_path / "apa_latest.jpg"
    sharer = FrameSharer(str(path), interval_s=0.25)
    frame = np.zeros((480, 640, 3), np.uint8)
    assert sharer.offer(frame) is True
    assert sharer.offer(frame) is False  # throttled
    assert sharer.offer(None) is False
    assert SharedFrameCamera(str(path)).jpeg_b64() is not None
    assert not (tmp_path / "apa_latest.tmp.jpg").exists()


def test_frame_sharer_never_raises(tmp_path):
    from apa_local.frame_share import FrameSharer

    sharer = FrameSharer(str(tmp_path / "missing_dir" / "x.jpg"))
    assert sharer.offer(np.zeros((10, 10, 3), np.uint8)) is False


def test_scaled_size_with_pixel_cap_keeps_shape():
    from apa_local.camera import READ_MAX_PIXELS, scaled_size
    assert scaled_size(1280, 720, 1280, READ_MAX_PIXELS) == (1280, 720)   # 0.92 MP fits
    w, h = scaled_size(1280, 1888, 1280, READ_MAX_PIXELS)                 # tall receipt
    assert w * h <= READ_MAX_PIXELS and abs(w / h - 1280 / 1888) < 0.01
    assert scaled_size(640, 360, 1280, READ_MAX_PIXELS) == (640, 360)     # never upscaled
    assert scaled_size(1280, 720, 640) == (640, 360)                      # old behaviour


def test_reading_questions_detected():
    from apa_local.prompt import is_reading_question
    for q in ["Can you read the sign?", "What's the total on this receipt?",
              "What does it say?", "What's the name of this place?", "Which buses stop here?",
              "Which way is the train to HarbourFront?"]:
        assert is_reading_question(q), q
    for q in ["Where's the door?", "Is anyone in my way?", "Is the path ahead clear?"]:
        assert not is_reading_question(q), q
