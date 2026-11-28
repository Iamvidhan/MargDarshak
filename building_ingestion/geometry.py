from collections.abc import Iterator

import cv2
import numpy as np

from .schemas import Pixel, Span

MAX_REGION_MASK_PIXELS = 64_000_000


def inside(point: Pixel, width: int, height: int) -> bool:
    return 0 <= point[0] < width and 0 <= point[1] < height


def pixel_is_set(mask: np.ndarray, point: Pixel) -> bool:
    x, y = point
    return inside(point, mask.shape[1], mask.shape[0]) and bool(mask[y, x])


def polygon_mask(polygon: list[Pixel], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 1)
    return mask.view(np.bool_)


def validate_polygon(polygon: list[Pixel], width: int, height: int) -> None:
    if len(set(polygon)) != len(polygon) or not all(inside(p, width, height) for p in polygon):
        raise ValueError("Polygon vertices must be distinct and inside the image.")
    if cv2.contourArea(np.asarray(polygon, np.int32)) == 0:
        raise ValueError("Polygon must have nonzero area.")

    def turn(a: Pixel, b: Pixel, c: Pixel) -> int:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for index, b in enumerate(polygon):
        a, c = polygon[index - 1], polygon[(index + 1) % len(polygon)]
        if turn(a, b, c) == 0 and (a[0] - b[0]) * (c[0] - b[0]) + (a[1] - b[1]) * (c[1] - b[1]) > 0:
            raise ValueError("Polygon boundary doubles back.")

    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    for i, (a, b) in enumerate(edges):
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            c, d = edges[j]
            if max(a[0], b[0]) < min(c[0], d[0]) or max(c[0], d[0]) < min(a[0], b[0]):
                continue
            if max(a[1], b[1]) < min(c[1], d[1]) or max(c[1], d[1]) < min(a[1], b[1]):
                continue
            if turn(a, b, c) * turn(a, b, d) <= 0 and turn(c, d, a) * turn(c, d, b) <= 0:
                raise ValueError("Polygon boundary intersects itself.")


def segment_pixels(start: Pixel, end: Pixel) -> Iterator[Pixel]:
    """Visit touched pixels, including both side pixels at an exact corner."""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    nx, ny = abs(dx), abs(dy)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ix = iy = 0
    yield x, y
    while ix < nx or iy < ny:
        x_time = (2 * ix + 1) * ny
        y_time = (2 * iy + 1) * nx
        if x_time == y_time:
            yield x + sx, y
            yield x, y + sy
            x, y = x + sx, y + sy
            ix, iy = ix + 1, iy + 1
        elif x_time < y_time:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        yield x, y


def clear_segment(mask: np.ndarray, start: Pixel, end: Pixel) -> bool:
    if not (pixel_is_set(mask, start) and pixel_is_set(mask, end)):
        return False
    return all(mask[y, x] for x, y in segment_pixels(start, end))


def mask_to_spans(mask: np.ndarray) -> list[Span]:
    changes = np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)
    starts = zip(*np.where(changes == 1))
    ends = zip(*np.where(changes == -1))
    return [(int(y), int(x1), int(x2)) for (y, x1), (_, x2) in zip(starts, ends)]


def spans_to_mask(spans: list[Span], width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), bool)
    previous_y, previous_end = -1, -1
    for y, left, right in spans:
        if not (0 <= y < height and 0 <= left < right <= width):
            raise ValueError("Raster span is outside the image or empty.")
        if y < previous_y or (y == previous_y and left <= previous_end):
            raise ValueError("Raster spans must be sorted and neither touch nor overlap.")
        mask[y, left:right] = True
        previous_y, previous_end = y, right
    return mask
