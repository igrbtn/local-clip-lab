"""Warp slides onto the blank screen of the keyframe. QUAD = screen corners TL, TR, BR, BL in 1280x704."""
import cv2
import numpy as np

QUAD = np.float32([[90, 10], [742, 66], [742, 530], [90, 600]])


def slide_43(path):
    s = cv2.imread(path)
    h, w = s.shape[:2]
    pad = (w * 3 // 4 - h) // 2
    return cv2.copyMakeBorder(s, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=s[h // 2, w - 5].tolist())


def layer(path, shape):
    s = slide_43(path)
    h, w = s.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), QUAD)
    warped = cv2.warpPerspective(s, m, (shape[1], shape[0]), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (shape[1], shape[0]))
    mask = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32)[..., None] / 255
    return warped.astype(np.float32) * 0.88, mask


def paste(frame, lay):
    warped, mask = lay
    return (frame.astype(np.float32) * (1 - mask) + warped * mask).astype(np.uint8)


if __name__ == "__main__":
    k = cv2.imread("keys/s2102.png")
    cv2.imwrite("keys/key.png", paste(k, layer("slide1.png", k.shape)))
