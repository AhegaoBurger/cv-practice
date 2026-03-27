import numpy as np
from unittest.mock import patch, MagicMock
from src.camera import Camera


def test_camera_read_returns_frame():
    """Test that camera.read() returns a numpy frame when capture succeeds."""
    mock_cap = MagicMock()
    mock_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        frame = cam.read()
        assert frame is not None
        assert frame.shape == (480, 640, 3)


def test_camera_read_returns_none_on_failure():
    """Test that camera.read() returns None when capture fails."""
    mock_cap = MagicMock()
    mock_cap.read.return_value = (False, None)
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        frame = cam.read()
        assert frame is None


def test_camera_release():
    """Test that release calls the underlying capture's release."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    with patch("src.camera.cv2.VideoCapture", return_value=mock_cap):
        cam = Camera(device=0, width=640, height=480)
        cam.release()
        mock_cap.release.assert_called_once()
