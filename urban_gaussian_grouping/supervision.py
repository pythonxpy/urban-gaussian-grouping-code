"""Global–local detection fusion and pixel ownership on full-image masks."""
from dataclasses import dataclass

import numpy as np


# Half-open image windows in the 960 x 540 working coordinate system.
PAPER_WINDOWS = ((0, 0, 640, 360), (320, 0, 960, 360),
                 (0, 180, 640, 540), (320, 180, 960, 540))


@dataclass(frozen=True)
class Selected:
    """Retained proposals in descending confidence order, ready to prompt SAM."""

    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray
    source_indices: np.ndarray


def _vector(values, size, name, *, integers=False):
    values = np.asarray(values)
    if values.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    if integers and not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must contain integers")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


def fuse_proposals(boxes, scores, classes, windows, image_shape, *, margin=2., nms_iou=0.50):
    """Reject truncated crop boxes, translate to image coordinates, and run class-wise NMS.

    Each row of boxes uses XYXY coordinates local to its window. Each row of
    windows uses absolute XYXY coordinates. Represent a full-image detection
    with the full image rectangle. image_shape is (height, width). Class 0 is
    reserved for background. Equal detector scores retain input order.
    """
    height, width = image_shape
    if (not all(isinstance(n, (int, np.integer)) for n in image_shape)
            or height <= 0 or width <= 0):
        raise ValueError("image_shape must contain positive integer height and width")
    if not (np.isfinite(margin) and margin >= 0 and 0 <= nms_iou <= 1):
        raise ValueError("margin must be nonnegative and nms_iou must be in [0,1]")
    boxes = np.asarray(boxes, dtype=np.float64)
    windows = np.asarray(windows, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or windows.shape != boxes.shape:
        raise ValueError("boxes and windows must both have shape (N,4)")
    if not np.isfinite(boxes).all() or not np.isfinite(windows).all():
        raise ValueError("box and window coordinates must be finite")
    if (np.any(boxes[:, 2:] <= boxes[:, :2])
            or np.any(windows[:, 2:] <= windows[:, :2])
            or np.any(windows[:, :2] < 0)
            or np.any(windows[:, 2:] > (width, height))):
        raise ValueError("boxes must have positive area and windows must lie inside the image")
    scores = _vector(scores, len(boxes), "scores").astype(np.float64)
    classes = _vector(classes, len(boxes), "classes", integers=True)
    if np.any((scores < 0) | (scores > 1)) or np.any(classes <= 0):
        raise ValueError("use detector scores in [0,1] and positive class IDs")

    offset = windows[:, :2]
    image_boxes = boxes + np.tile(offset, (1, 2))
    internal_low = offset > 0
    internal_high = windows[:, 2:] < (width, height)
    near_low = (boxes[:, :2] <= margin) & internal_low
    near_high = (windows[:, 2:] - image_boxes[:, 2:] <= margin) & internal_high
    eligible = np.flatnonzero(~(near_low | near_high).any(axis=1))
    pending = eligible[np.argsort(-scores[eligible], kind="stable")]
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    kept = []
    while len(pending):
        top = pending[0]
        kept.append(top)
        other = pending[1:]
        lower = np.maximum(image_boxes[top, :2], image_boxes[other, :2])
        upper = np.minimum(image_boxes[top, 2:], image_boxes[other, 2:])
        intersection = np.prod(np.maximum(upper - lower, 0), axis=1)
        iou = intersection / (areas[top] + areas[other] - intersection)
        pending = other[(classes[other] != classes[top]) | (iou <= nms_iou)]
    indices = np.asarray(kept, dtype=np.intp)
    return Selected(image_boxes[indices], scores[indices], classes[indices], indices)


def assign_pixels(masks, detector_scores, mask_scores, classes):
    """Resolve overlapping masks by detector score times predicted mask quality.

    Inputs are aligned in retained proposal order, with masks shaped (N,H,W).
    Returns (instance_ids, semantic_ids). Instance IDs refer to mask index + 1,
    and zero denotes uncovered pixels. On exact equality the later mask wins.
    """
    masks = np.asarray(masks)
    if masks.ndim != 3 or 0 in masks.shape[1:]:
        raise ValueError("masks must have shape (N,H,W) with positive spatial dimensions")
    if masks.dtype != bool:
        if not np.isin(masks, (0, 1)).all():
            raise ValueError("masks must contain only binary values")
        masks = masks.astype(bool)
    n = len(masks)
    scores = _vector(detector_scores, n, "detector_scores").astype(np.float64)
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("detector scores must be in [0,1]")
    qualities = _vector(mask_scores, n, "mask_scores").astype(np.float64)
    classes = _vector(classes, n, "classes", integers=True)
    if np.any(classes <= 0):
        raise ValueError("class IDs must be positive")
    ids = np.zeros(masks.shape[1:], dtype=np.intp)
    for i in np.argsort(scores * qualities, kind="stable"):
        ids[masks[i]] = i + 1
    lookup = np.concatenate((np.zeros(1, dtype=classes.dtype), classes))
    return ids, lookup[ids]
