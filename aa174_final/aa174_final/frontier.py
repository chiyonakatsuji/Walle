"""Frontier detection (no ROS imports).

Map values (ROS OccupancyGrid): -1 = unknown, 0..100 = occupancy probability in %.

A frontier is a KNOWN FREE cell that touches UNKNOWN space (the classic definition,
Yamauchi 1997): driving there lets the lidar see into the unknown.
Two filters remove noise:
  * small unknown "holes" inside the mapped area (gaps between lidar rays) are ignored:
    an unknown region must have at least ``min_unknown_region`` cells to count;
  * frontier cells are grouped into connected pieces and pieces smaller than
    ``min_cluster`` cells are dropped.
We then go to the closest frontier cell that the planner considers free (not too close to a wall).

Why not the HW4 window rule (13x13 window: >=20% unknown, no occupied cell, >=30% free)?
We tried it in the course's project_city world: the streets there are narrow, so almost every
window touches a wall, the rule found no frontier and exploration stopped with most of the
city unmapped. ``frontier_mask_window`` below is that HW4 rule, kept for comparison.
"""
import typing as T

import numpy as np
from scipy import ndimage
from scipy.signal import convolve2d

EIGHT = np.ones((3, 3), dtype=int)  # 8-connected neighbourhood


def frontier_mask(probs: np.ndarray,
                  min_unknown_region: int = 20,
                  min_cluster: int = 4,
                  occupied_thresh: float = 50.0) -> np.ndarray:
    """Boolean array (same shape as ``probs``, rows = y, cols = x) of frontier cells."""
    probs = np.asarray(probs, dtype=float)
    unknown = probs < 0
    free = (probs >= 0) & (probs < occupied_thresh)

    # keep only unknown regions that are big enough to be worth exploring
    labels, n = ndimage.label(unknown, structure=EIGHT)
    if n == 0:
        return np.zeros_like(free)
    sizes = ndimage.sum(unknown, labels, index=np.arange(1, n + 1))
    big_unknown = np.isin(labels, np.nonzero(sizes >= min_unknown_region)[0] + 1)

    # free cells with at least one big-unknown neighbour
    touches = convolve2d(big_unknown.astype(int), EIGHT, mode="same", boundary="fill", fillvalue=0) > 0
    mask = free & touches

    # drop tiny frontier pieces
    flabels, fn = ndimage.label(mask, structure=EIGHT)
    if fn == 0:
        return mask
    fsizes = ndimage.sum(mask, flabels, index=np.arange(1, fn + 1))
    return np.isin(flabels, np.nonzero(fsizes >= min_cluster)[0] + 1)


def frontier_mask_window(probs: np.ndarray,
                         window_size: int = 13,
                         unknown_frac: float = 0.2,
                         free_frac: float = 0.3,
                         occupied_thresh: float = 50.0) -> np.ndarray:
    """HW4 rule (kept for comparison, not used by the explorer)."""
    probs = np.asarray(probs, dtype=float)
    unknown = (probs < 0).astype(float)
    occupied = (probs >= occupied_thresh).astype(float)
    free = ((probs >= 0) & (probs < occupied_thresh)).astype(float)
    kernel = np.ones((window_size, window_size))
    n = float(window_size * window_size)
    n_unknown = convolve2d(unknown, kernel, mode="same", boundary="fill", fillvalue=0)
    n_occupied = convolve2d(occupied, kernel, mode="same", boundary="fill", fillvalue=0)
    n_free = convolve2d(free, kernel, mode="same", boundary="fill", fillvalue=0)
    return (n_unknown / n >= unknown_frac) & (n_occupied < 0.5) & (n_free / n >= free_frac)


def frontier_points(probs: np.ndarray, resolution: float, origin_xy: T.Sequence[float],
                    **kwargs) -> np.ndarray:
    """(N, 2) array of world (x, y) coordinates of all frontier cells."""
    mask = frontier_mask(probs, **kwargs)
    rows, cols = np.nonzero(mask)
    xs = cols * resolution + origin_xy[0]
    ys = rows * resolution + origin_xy[1]
    return np.column_stack([xs, ys])


def choose_frontier(points: np.ndarray,
                    robot_xy: T.Sequence[float],
                    blacklist: T.Sequence[T.Sequence[float]] = (),
                    blacklist_radius: float = 0.4,
                    min_distance: float = 0.25,
                    is_free: T.Optional[T.Callable[[np.ndarray], bool]] = None) -> T.Optional[np.ndarray]:
    """Closest frontier point that is not blacklisted, not under the robot, and free.

    ``blacklist``: goals that already failed (unreachable), so we do not retry them forever.
    ``min_distance``: ignore frontiers practically under the robot (they would be
    reached instantly and the robot would get stuck re-choosing them).
    """
    if len(points) == 0:
        return None
    robot = np.asarray(robot_xy, dtype=float)
    d = np.linalg.norm(points - robot, axis=1)
    ok = d >= min_distance
    for b in blacklist:
        ok &= np.linalg.norm(points - np.asarray(b, dtype=float), axis=1) > blacklist_radius
    for i in np.argsort(d):
        if not ok[i]:
            continue
        if is_free is None or is_free(points[i]):
            return points[i]
    return None
