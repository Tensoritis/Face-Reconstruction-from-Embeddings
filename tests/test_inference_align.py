"""Checks for the alignment maths. Needs only numpy, Pillow and OpenCV."""
import numpy as np
import pytest

from face_reconstruction.inference import CROP_H, CROP_W, TEMPLATE, align_to_celeba, similarity_transform


def moved(points, scale, degrees, shift):
    a = np.radians(degrees)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return scale * points @ rotation.T + shift


@pytest.mark.parametrize("scale,degrees", [(1, 0), (3.5, 25), (0.6, -40), (9, 170)])
def test_transform_recovers_template(scale, degrees):
    points = moved(TEMPLATE, scale, degrees, np.array([120.0, -30.0]))
    matrix = similarity_transform(points, TEMPLATE)
    np.testing.assert_allclose(points @ matrix[:, :2].T + matrix[:, 2], TEMPLATE, atol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 8.0])
def test_crop_puts_markers_on_template(scale):
    cv2 = pytest.importorskip("cv2")
    points = moved(TEMPLATE, scale, 15, np.array([90 * scale, 40 * scale]))
    side = int(points.max() + 100 * scale)
    photo = np.zeros((side, side, 3), np.uint8)
    for x, y in points:
        cv2.circle(photo, (int(round(x)), int(round(y))), int(3 * scale), (255, 255, 255), -1)
    crop = align_to_celeba(photo, points)
    assert crop.shape == (CROP_H, CROP_W, 3)
    for x, y in TEMPLATE:
        window = crop[int(y) - 5:int(y) + 7, int(x) - 5:int(x) + 7, 0].astype(float)
        yy, xx = np.mgrid[int(y) - 5:int(y) + 7, int(x) - 5:int(x) + 7]
        assert abs((xx * window).sum() / window.sum() - x) < 1
        assert abs((yy * window).sum() / window.sum() - y) < 1
