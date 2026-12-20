import cv2
import numpy as np


def clothing_descriptor(image, outfit_crop=False):
    """Describe the central shirt and shorts without using facial features."""
    if image is None or min(image.shape[:2]) < 12:
        return None
    hsv = cv2.cvtColor(cv2.resize(image, (48, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    bands = ((5, 33), (43, 71)) if outfit_crop else ((23, 48), (52, 76), (85, 96))
    histograms = []
    for v0, v1 in bands:
        h, s, v = np.moveaxis(hsv[v0:v1, 10:38], -1, 0)
        neutral = s < 60
        hue_bins = ((h.astype(int) + 7) % 180) // 15
        classes = np.where(v < 67, 0, np.where(neutral, np.where(v < 158, 1, 2), 3 + hue_bins))
        hist = np.bincount(classes.ravel(), minlength=15).astype(np.float32)
        histograms.append(hist / hist.sum())
    return np.stack(histograms)


def clothing_distance(left, right, upper_weight=.70):
    if left is None or right is None:
        return float("inf")
    if len(left)!=len(right):
        left,right=left[:2],right[:2]
    similarity = np.sqrt(left * right).sum(axis=1).clip(0, 1)
    distances = np.sqrt(1 - similarity)
    if len(distances)==3:
        return float(.65*distances[0]+.25*distances[1]+.10*distances[2])
    return float(upper_weight * distances[0] + (1 - upper_weight) * distances[1])
