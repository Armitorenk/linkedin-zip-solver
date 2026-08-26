"""
LinkedIn Zip Auto-Solver (v3.8)
"""

import sys
import os
import re
import time
import warnings
warnings.filterwarnings('ignore')
import threading
import tkinter as tk
from tkinter import messagebox, simpledialog
from typing import Dict, List, Tuple, Optional, Set, FrozenSet
from collections import Counter

import cv2
import numpy as np
import pyautogui
from PIL import Image, ImageGrab

# Windows DPI scaling compatibility (prevents click/coordinate drift)
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

sys.setrecursionlimit(10000)
pyautogui.FAILSAFE = True

# NOTE: PyAutoGUI's default 0.1s PAUSE after every call made the "Draw Speed"
# setting feel like it had no effect (the fixed 0.1s dominated). Setting PAUSE
# to exactly 0 fixed that but broke reliability: the page's mousedown/mousemove
# listeners didn't get enough time to register each cell, so Auto-Play skipped
# cells or the drag broke. This small non-zero value is a middle ground: fast,
# but the browser's event loop still gets a chance to catch up.
pyautogui.PAUSE = 0.02

# Every Fast Solve / Manual Snip run overwrites these two images with what it
# actually saw and decided. If detection misbehaves, open this folder - no
# more guessing blind at thresholds without seeing the real capture.
DEBUG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zip_debug")


def _save_debug_image(name: str, image_bgr: np.ndarray) -> None:
    """Best-effort debug dump. Never raises - a failed debug save must never
    break the actual solve/draw pipeline."""
    try:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, name), image_bgr)
    except Exception:
        pass


# =====================================================================
# 1. CORE ALGORITHM: HAMILTONIAN PATH BACKTRACKING SOLVER
# =====================================================================
WallSet = Set[FrozenSet[Tuple[int, int]]]


def make_edge(r1: int, c1: int, r2: int, c2: int) -> FrozenSet[Tuple[int, int]]:
    """Turns an edge between two adjacent cells into a direction-independent (canonical) key."""
    return frozenset({(r1, c1), (r2, c2)})


def has_wall(walls: Optional[WallSet], r1: int, c1: int, r2: int, c2: int) -> bool:
    """Is there a wall (impassable barrier) between (r1,c1) and (r2,c2)?"""
    if not walls:
        return False
    return make_edge(r1, c1, r2, c2) in walls


def solve_zip(
    grid: List[List[int]],
    target_nums: Dict[int, Tuple[int, int]],
    walls: Optional[WallSet] = None,
    max_seconds: float = 15.0,
) -> Optional[List[Tuple[int, int]]]:
    """
    max_seconds: if the search exceeds this, returns None (prevents the UI from
    hanging forever). On a real puzzle with correctly detected walls, the search
    usually takes milliseconds; hitting the time limit usually means a wall or
    checkpoint number was missed/misread.
    """
    deadline = time.time() + max_seconds
    time_check_counter = 0
    timed_out = False

    rows = len(grid)
    cols = len(grid[0])
    total_valid = sum(1 for r in range(rows) for c in range(cols) if grid[r][c] != -1)

    if not target_nums or 1 not in target_nums:
        return None

    max_num = max(target_nums.keys())

    # Verify every intermediate target from 1 to max_num exists
    for num in range(1, max_num + 1):
        if num not in target_nums:
            return None

    start_pos = target_nums[1]
    final_cell = target_nums[max_num]

    visited = [[False] * cols for _ in range(rows)]
    visited[start_pos[0]][start_pos[1]] = True
    path = [start_pos]

    def get_valid_neighbors(r: int, c: int) -> List[Tuple[int, int]]:
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if grid[nr][nc] != -1 and not visited[nr][nc] and not has_wall(walls, r, c, nr, nc):
                    neighbors.append((nr, nc))
        return neighbors

    def check_pruning(curr_r: int, curr_c: int) -> bool:
        # Degree / dead-end check
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] != -1 and not visited[r][c]:
                    deg = 0
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1 and not has_wall(walls, r, c, nr, nc):
                            if not visited[nr][nc] or (nr, nc) == (curr_r, curr_c):
                                deg += 1

                    if (r, c) == final_cell:
                        if deg < 1:
                            return False
                    else:
                        if deg < 2:
                            return False

        # BFS island / connectivity check
        unvisited_count = total_valid - len(path)
        if unvisited_count > 0:
            queue = [(curr_r, curr_c)]
            seen = {(curr_r, curr_c)}
            reached = 0

            while queue:
                cr, cc = queue.pop()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1 and not has_wall(walls, cr, cc, nr, nc):
                        if not visited[nr][nc] and (nr, nc) not in seen:
                            seen.add((nr, nc))
                            queue.append((nr, nc))
                            reached += 1

            if reached != unvisited_count:
                return False

        return True

    def backtrack(curr_r: int, curr_c: int, next_target: int, steps: int) -> bool:
        nonlocal time_check_counter, timed_out
        time_check_counter += 1
        if time_check_counter >= 500:  # calling time.time() every node is costly; check periodically
            time_check_counter = 0
            if time.time() > deadline:
                timed_out = True
                return True  # unwind as if "found" to stop the search

        if steps == total_valid:
            return next_target > max_num

        if not check_pruning(curr_r, curr_c):
            return False

        neighbors = get_valid_neighbors(curr_r, curr_c)
        valid_moves = []
        for nr, nc in neighbors:
            val = grid[nr][nc]
            if val > 0 and val != next_target:
                continue
            valid_moves.append((nr, nc))

        # Warnsdorff's heuristic
        def move_score(move: Tuple[int, int]) -> int:
            mr, mc = move
            return sum(
                1 for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                if 0 <= mr + dr < rows and 0 <= mc + dc < cols
                and grid[mr + dr][mc + dc] != -1 and not visited[mr + dr][mc + dc]
                and not has_wall(walls, mr, mc, mr + dr, mc + dc)
            )

        valid_moves.sort(key=move_score)

        for nr, nc in valid_moves:
            val = grid[nr][nc]
            visited[nr][nc] = True
            path.append((nr, nc))

            new_target = next_target + 1 if val == next_target else next_target
            if backtrack(nr, nc, new_target, steps + 1):
                return True

            visited[nr][nc] = False
            path.pop()

        return False

    if backtrack(start_pos[0], start_pos[1], 2, 1):
        if timed_out:
            return None
        return path
    return None


# =====================================================================
# 1b. GRID / WALL GEOMETRY DETECTION
# =====================================================================
def _smooth_1d(signal: np.ndarray, radius: int = 2) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    if radius <= 0 or signal.size < 3:
        return signal.copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float32)
    kernel /= kernel.sum()
    return np.convolve(signal, kernel, mode="same")


def _find_projection_peaks(signal: np.ndarray, min_distance: int, threshold_ratio: float = 0.20) -> List[int]:
    """Finds strong repeated grid-line peaks in a 1D edge projection."""
    if signal is None or signal.size < 5:
        return []

    s = _smooth_1d(signal, 2)
    baseline = float(np.percentile(s, 35))
    high = float(np.max(s))
    if high <= baseline + 1e-6:
        return []

    threshold = baseline + (high - baseline) * threshold_ratio
    candidates: List[int] = []
    for i in range(1, len(s) - 1):
        if s[i] >= threshold and s[i] >= s[i - 1] and s[i] >= s[i + 1]:
            candidates.append(i)

    # Non-maximum suppression: keep one peak per physical grid line.
    candidates.sort(key=lambda i: float(s[i]), reverse=True)
    selected: List[int] = []
    for i in candidates:
        if all(abs(i - j) >= min_distance for j in selected):
            selected.append(i)
    selected.sort()

    # NOTE: this used to unconditionally insert a fake peak at position 0 and
    # at the last pixel, on the theory that the outer boundary is often
    # clipped by the screenshot and its real peak can be weaker than internal
    # lines. That was fine back when the fitter assumed the crop's edges
    # *were* the board's edges - but now that the fitter (see
    # `_match_grid_lines`) searches the whole plausible margin instead of
    # assuming zero margin), an unconditional edge peak is often pure
    # background (no real line there), and it actively confuses the fit by
    # giving a wrong-N hypothesis a "free" extra line to latch onto right at
    # the crop border. Only add a boundary point if there's real signal
    # (above baseline) near that edge - otherwise leave it to the fitter to
    # extrapolate the boundary from the interior lines' spacing.
    edge_zone = max(2, min_distance // 2)
    if not selected or selected[0] > min_distance:
        if s[:edge_zone].max() > baseline + (high - baseline) * 0.35:
            selected.insert(0, 0)
    if not selected or selected[-1] < len(s) - 1 - min_distance:
        if s[-edge_zone:].max() > baseline + (high - baseline) * 0.35:
            selected.append(len(s) - 1)
    return selected


def _fit_grid_lines_for_step(
    p: np.ndarray, length: int, n: int, step: float, min_matched: int,
    best_score: float, best_lines: Optional[np.ndarray], best_matched: int,
) -> Tuple[float, Optional[np.ndarray], int]:
    """Phase-searches one step hypothesis against the peaks, updating the
    running best fit (across possibly multiple step hypotheses) in place."""
    if step <= 0:
        return best_score, best_lines, best_matched

    # Search every offset that could place all n+1 lines inside
    # [-0.3*step, length+0.3*step], not just offsets near zero. This covers
    # the case where the real board sits with a margin inside the crop.
    max_shift = max(0.0, float(length) - n * step)
    phase_lo = -0.3 * step
    phase_hi = max_shift + 0.3 * step
    num_candidates = int(np.clip((phase_hi - phase_lo) / max(1.0, step * 0.08), 5, 80))
    phase_candidates = np.linspace(phase_lo, phase_hi, num_candidates)

    for phase in phase_candidates:
        expected = np.arange(n + 1, dtype=np.float32) * step + phase
        if expected[0] < -0.3 * step or expected[-1] > length + 0.3 * step:
            continue

        # Real browser-rendered cells aren't pixel-perfect equal (subpixel
        # layout rounding spreads unevenly across cells) - on some boards the
        # actual peak-to-peak spacing swings +-15-20% around the median step
        # well within a real board and shouldn't be treated as noise on
        # purely a factor of 0.18 tolerance. Confirmed against a genuine
        # failing capture: 0.18 matched 0/9 lines, 0.22 matched 9/9 at their
        # exact real positions with a clean score.
        tolerance = max(3.0, step * 0.22)
        residuals = []
        matched = 0
        used = set()
        fitted = expected.copy()
        for k, x in enumerate(expected):
            distances = np.abs(p - x)
            order = np.argsort(distances)
            picked = None
            for idx in order[: min(5, len(order))]:
                if int(idx) in used:
                    continue
                if distances[idx] <= tolerance:
                    picked = int(idx)
                    break
            if picked is not None:
                used.add(picked)
                residuals.append(float(distances[picked]))
                fitted[k] = p[picked]
                matched += 1

        coverage = matched / float(n + 1)
        mean_residual = float(np.mean(residuals)) / step if residuals else 1.0

        # Penalize extra detected peaks. This is what prevents a 4x4 estimate
        # from winning on an 8x8 board simply because every other line matches.
        extra_penalty = abs(len(p) - (n + 1)) / float(max(1, n + 1))
        score = coverage * 3.0 - mean_residual * 1.5 - extra_penalty * 1.75

        if matched >= min_matched and score > best_score:
            best_score = score
            best_lines = np.clip(fitted, 0.0, float(length))
            best_matched = matched

    return best_score, best_lines, best_matched


def _match_grid_lines(
    peaks: List[int], length: int, n: int, min_matched: Optional[int] = None
) -> Tuple[float, Optional[np.ndarray], int]:
    """Fits n+1 grid boundaries to detected projection peaks.

    BUGFIX (v3.9): this used to assume `step = length / n` (i.e. that the
    crop's raw width/height was *exactly* n cells, edge to edge) and then
    force-pinned line 0 and line n to the crop's literal edges
    (`expected[0] = 0.0`, `expected[-1] = length`) no matter what the data
    said. Fast Solve's auto-detected crop almost never has pixel-perfect
    zero margin around the real board, so that forced assumption alone was
    enough to (a) make every n score badly -> "board not detected", (b) make
    some *other* n accidentally score better -> wrong grid size chosen, and
    (c) even when n came out correct, silently bake a wrong per-cell pitch
    into every downstream coordinate -> grid drawn increasingly off toward
    the far edge. All three reported symptoms trace back to this one
    assumption.

    Fix: estimate the cell pitch ("step") from the actual spacing between
    detected peaks instead of the crop's raw dimensions, and search the
    phase (offset of line 0) across the *whole* plausible margin instead of
    only +-12% of one cell. Endpoints are only ever set from a real matched
    peak - never force-clamped to the crop edge.
    """
    if min_matched is None:
        min_matched = n + 1
    if len(peaks) < min_matched:
        return -1.0, None, 0

    p = np.asarray(sorted(set(peaks)), dtype=np.float32)
    naive_step = float(length) / float(n)

    # Data-driven pitch estimate: look at consecutive peak spacings that are
    # plausibly "one cell wide" and take their median. This is what lets the
    # fit tolerate a crop that isn't flush with the true board edges.
    diffs = np.diff(p)
    plausible = diffs[(diffs >= naive_step * 0.5) & (diffs <= naive_step * 1.5)]
    data_step = float(np.median(plausible)) if plausible.size else naive_step
    if data_step <= 0:
        data_step = naive_step

    # When a real line is missing entirely (too faint to register as a
    # peak), the *data-driven* step above is quietly wrong: it's the median
    # of only the gaps that exist, which skews toward the true n-cell
    # pitch's neighbor (e.g. one line missing out of 9 makes the remaining
    # gaps average out closer to an 8-line spacing). That wrong step then
    # drifts every line after the gap out of tolerance one by one. Trying
    # the crop-width-implied step as a second hypothesis recovers this: it's
    # only reliable when this crop's edges truly are close to the board's
    # true edges, which is exactly the case once N itself is externally
    # confirmed (min_matched relaxed below n+1) rather than guessed.
    step_candidates = [data_step]
    if abs(naive_step - data_step) > 1e-3:
        step_candidates.append(naive_step)

    best_score = -1.0
    best_lines = None
    best_matched = 0

    for step in step_candidates:
        best_score, best_lines, best_matched = _fit_grid_lines_for_step(
            p, length, n, step, min_matched, best_score, best_lines, best_matched
        )

    if best_lines is not None and len(best_lines) >= 3:
        # A single real peak can end up snapped from a nearby false edge
        # (digit stroke, wall corner) instead of the true grid line, which
        # locally squeezes one cell and stretches its neighbor even though
        # every other line in the fit is fine. Refit step/phase by least
        # squares over the whole line and replace only the points whose
        # local gap is well outside the pattern with that smooth model
        # position, rather than rejecting the whole board over one line.
        idx = np.arange(len(best_lines), dtype=np.float32)
        A = np.vstack([idx, np.ones_like(idx)]).T
        refit_step, refit_phase = np.linalg.lstsq(A, best_lines, rcond=None)[0]
        if refit_step > 0:
            smooth = idx * refit_step + refit_phase
            gaps = np.diff(best_lines)
            med_gap = float(np.median(gaps)) if len(gaps) else refit_step
            if med_gap > 0:
                corrected = best_lines.copy()
                last_k = len(best_lines) - 1
                for k in range(len(best_lines)):
                    local_gaps = []
                    if k > 0:
                        local_gaps.append(gaps[k - 1])
                    if k < len(gaps):
                        local_gaps.append(gaps[k])
                    if local_gaps:
                        worst = max(abs(g - med_gap) for g in local_gaps) / med_gap
                        # The two boundary lines (first/last) only ever have
                        # ONE neighboring gap to be judged against, versus two
                        # for every interior line - so a genuinely-off
                        # endpoint (crop margin noise, a faint outer edge)
                        # is harder to catch at the interior points' 0.40
                        # bar. Hold endpoints to a tighter bar since there's
                        # nothing to cross-check them against.
                        threshold = 0.22 if k in (0, last_k) else 0.40
                        if worst > threshold:
                            corrected[k] = smooth[k]
                best_lines = np.clip(corrected, 0.0, float(length))

    return best_score, best_lines, best_matched


def detect_grid_geometry(
    board_bgr: np.ndarray, n: int, allow_one_missing: bool = False
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Detects actual grid boundaries for a known N x N board.

    allow_one_missing: when N is already confirmed from an external source
    (the page's own "Hard 8x8" label) rather than guessed from peak counts,
    a single real boundary line that's too faint to register in the pixel
    projection can be safely filled in from the fitted step/phase model
    instead of failing the whole board over it. This is NOT used when N
    itself is still being guessed (detect_grid_size) - relaxing there would
    make neighboring N guesses harder to tell apart, trading a
    "board not found" failure for a wrong-size false positive instead.
    """
    if board_bgr is None or board_bgr.size == 0 or n < 2:
        return None

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < n * 7 or w < n * 7:
        return None

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # Grid lines run through almost the full board. Restricting the projection
    # to the central 70% reduces influence from page borders and UI elements.
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    x_signal = np.mean(gx[y0:y1, :], axis=0)
    y_signal = np.mean(gy[:, x0:x1], axis=1)

    min_dist_x = max(4, int(round(w / n * 0.45)))
    min_dist_y = max(4, int(round(h / n * 0.45)))
    x_peaks = _find_projection_peaks(x_signal, min_dist_x, 0.16)
    y_peaks = _find_projection_peaks(y_signal, min_dist_y, 0.16)

    min_matched = n if allow_one_missing else n + 1
    sx, xs, mx = _match_grid_lines(x_peaks, w, n, min_matched=min_matched)
    sy, ys, my = _match_grid_lines(y_peaks, h, n, min_matched=min_matched)
    if xs is None or ys is None or mx < min_matched or my < min_matched:
        return None

    x_sizes = np.diff(xs)
    y_sizes = np.diff(ys)
    if np.min(x_sizes) <= 0 or np.min(y_sizes) <= 0:
        return None
    if np.max(x_sizes) / np.min(x_sizes) > 1.45:
        return None
    if np.max(y_sizes) / np.min(y_sizes) > 1.45:
        return None

    # A real grid should be strong on both axes, not just one.
    if sx < 1.0 or sy < 1.0:
        return None
    return xs, ys


def detect_grid_size(board_bgr: np.ndarray, min_n: int = 4, max_n: int = 12) -> Optional[int]:
    """Infers N by counting repeated grid lines and rejecting divisor aliases."""
    if board_bgr is None or board_bgr.size == 0:
        return None

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < 100 or w < 100:
        return None

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    y0, y1 = int(h * 0.15), int(h * 0.85)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    x_signal = np.mean(gx[y0:y1, :], axis=0)
    y_signal = np.mean(gy[:, x0:x1], axis=1)

    candidates = []
    for n in range(min_n, max_n + 1):
        x_peaks = _find_projection_peaks(x_signal, max(4, int(w / n * 0.45)), 0.16)
        y_peaks = _find_projection_peaks(y_signal, max(4, int(h / n * 0.45)), 0.16)
        sx, xs, mx = _match_grid_lines(x_peaks, w, n)
        sy, ys, my = _match_grid_lines(y_peaks, h, n)
        if xs is None or ys is None:
            continue
        if mx < n + 1 or my < n + 1:
            continue
        score = sx + sy
        candidates.append((score, n, len(x_peaks), len(y_peaks)))

    if not candidates:
        return None

    candidates.sort(reverse=True)
    best_score, best_n, xp, yp = candidates[0]
    second = candidates[1][0] if len(candidates) > 1 else -999.0

    # Require the winning N to explain nearly all detected grid lines. This
    # specifically blocks 6x6/4x4 aliases on larger boards.
    count_error = max(abs(xp - (best_n + 1)), abs(yp - (best_n + 1)))
    if count_error > 2:
        return None

    # NOTE: this margin was tuned for the old length/n-based fitter. The new
    # data-driven (peaks-based) fitter searches a much wider phase/step range,
    # which legitimately produces closer scores between neighboring N guesses
    # even for a clean image, so the old 0.55 margin rejected the correct N
    # too often (looked identical to "board not detected"). Loosened alongside
    # the fit fix; if size still comes out wrong on a real capture, check
    # zip_debug/last_scan_grid.png to see the actual candidate scores/peaks.
    if len(candidates) > 1 and best_score < second + 0.35:
        return None

    return int(best_n)


def read_size_from_label(
    screen_bgr: np.ndarray, board_box: Tuple[int, int, int, int], reader
) -> Optional[int]:
    """Reads the actual board size straight off the page's own "Hard 6x6" /
    "Medium 8x8" difficulty pill above the grid, instead of inferring it from
    grid-line pixel counting.

    Counting internal grid lines is fundamentally ambiguous when even one
    real line is too faint to register (a genuine 8x8 board with 8 of its 9
    boundary lines detectable is pixel-for-pixel indistinguishable from a
    real 7x7 board - there's no amount of tolerance tuning that resolves
    that from the peaks alone). The page already states the size in plain
    text; reading it directly sidesteps the ambiguity rather than guessing
    around it.
    """
    if reader is None or board_box is None:
        return None
    try:
        x, y, w, h = board_box
        screen_h, screen_w = screen_bgr.shape[:2]
        # The difficulty pill sits just above the board, roughly the same
        # width or narrower - a generous strip covers it regardless of the
        # exact vertical gap between it and the grid.
        ly0 = max(0, y - 145)
        ly1 = min(screen_h, y + 20)
        # Left-aligned to the page's content column, not the board's own
        # left edge (the board can be narrower than the content area and
        # sit centered under it) - scan from the page's left margin rather
        # than guess a fixed offset from the board that only holds at one
        # particular zoom/window size.
        lx0 = 0
        lx1 = min(screen_w, x + w + 40)
        if ly1 <= ly0 or lx1 <= lx0:
            return None
        label_crop = screen_bgr[ly0:ly1, lx0:lx1]

        results = reader.readtext(label_crop, detail=1, paragraph=False)
        pattern = re.compile(r"(\d{1,2})\s*[xX×]\s*(\d{1,2})")
        for _, text, conf in results:
            if conf < 0.35:
                continue
            m = pattern.search(str(text))
            if not m:
                continue
            a, b = int(m.group(1)), int(m.group(2))
            if a == b and 4 <= a <= 14:
                return a
    except Exception:
        pass
    return None


def _cell_bounds(
    board_bgr: np.ndarray, rows: int, cols: int, allow_one_missing: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns detected cell boundaries with an equal-grid fallback."""
    if rows == cols:
        geometry = detect_grid_geometry(board_bgr, rows, allow_one_missing=allow_one_missing)
        if geometry is not None:
            return geometry

    h, w = board_bgr.shape[:2]
    return (
        np.linspace(0, w, cols + 1, dtype=np.float32),
        np.linspace(0, h, rows + 1, dtype=np.float32),
    )


def _edge_strength_score(board_bgr: np.ndarray, n: int) -> float:
    """Compatibility score based on an actual matched grid geometry."""
    geometry = detect_grid_geometry(board_bgr, n)
    if geometry is None:
        return -1.0
    xs, ys = geometry
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    vals = []
    for x in xs:
        xi = int(round(x))
        vals.append(float(np.mean(gx[:, max(0, xi - 2):min(gray.shape[1], xi + 3)])))
    for y in ys:
        yi = int(round(y))
        vals.append(float(np.mean(gy[max(0, yi - 2):min(gray.shape[0], yi + 3), :])))
    return float(np.mean(vals)) if vals else -1.0

def detect_walls(
    board_bgr: np.ndarray,
    rows: int,
    cols: int,
    darkness_thresh: int = 105,
    min_run_ratio: float = 0.42,
) -> WallSet:
    """
    Detects thick wall segments while ignoring ordinary thin grid lines.

    The detector samples several pixels around each actual cell boundary and
    requires a broad, consistently dark segment. Percentiles are used instead
    of a single minimum pixel so isolated anti-aliased/dark pixels do not create
    false walls.
    """
    if board_bgr is None or board_bgr.size == 0:
        return set()

    geometry = detect_grid_geometry(board_bgr, max(rows, cols))
    if geometry is not None and rows == cols:
        xs, ys = geometry
    else:
        h, w = board_bgr.shape[:2]
        xs = np.linspace(0, w, cols + 1, dtype=np.float32)
        ys = np.linspace(0, h, rows + 1, dtype=np.float32)

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    walls: WallSet = set()
    h, w = gray.shape[:2]

    def dark_run_ratio(values: np.ndarray) -> float:
        if values.size == 0:
            return 0.0
        dark = values < darkness_thresh
        best = cur = 0
        for flag in dark:
            if flag:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best / float(len(values))

    for r in range(rows):
        ya = int(round(ys[r] + 0.18 * (ys[r + 1] - ys[r])))
        yb = int(round(ys[r] + 0.82 * (ys[r + 1] - ys[r])))
        ya = max(0, min(h - 1, ya))
        yb = max(ya + 1, min(h, yb))

        for c in range(cols - 1):
            x = int(round(xs[c + 1]))
            cell_w = max(1.0, xs[c + 1] - xs[c])
            band = max(2, min(7, int(round(cell_w * 0.08))))
            x0 = max(0, x - band)
            x1 = min(w, x + band + 1)
            if x1 <= x0:
                continue

            region = gray[ya:yb, x0:x1]
            # Percentile across the narrow band suppresses isolated dark pixels.
            profile = np.percentile(region, 30, axis=1)
            ratio = dark_run_ratio(profile)
            mean_dark = float(np.mean(profile < darkness_thresh))
            if ratio >= min_run_ratio and mean_dark >= 0.55:
                walls.add(make_edge(r, c, r, c + 1))

    for c in range(cols):
        xa = int(round(xs[c] + 0.18 * (xs[c + 1] - xs[c])))
        xb = int(round(xs[c] + 0.82 * (xs[c + 1] - xs[c])))
        xa = max(0, min(w - 1, xa))
        xb = max(xa + 1, min(w, xb))

        for r in range(rows - 1):
            y = int(round(ys[r + 1]))
            cell_h = max(1.0, ys[r + 1] - ys[r])
            band = max(2, min(7, int(round(cell_h * 0.08))))
            y0 = max(0, y - band)
            y1 = min(h, y + band + 1)
            if y1 <= y0:
                continue

            region = gray[y0:y1, xa:xb]
            profile = np.percentile(region, 30, axis=0)
            ratio = dark_run_ratio(profile)
            mean_dark = float(np.mean(profile < darkness_thresh))
            if ratio >= min_run_ratio and mean_dark >= 0.55:
                walls.add(make_edge(r, c, r + 1, c))

    return walls


def format_walls(walls: WallSet) -> str:
    lines = []
    for edge in walls:
        (r1, c1), (r2, c2) = sorted(edge)
        lines.append(f"{r1},{c1}-{r2},{c2}")
    lines.sort()
    return "\n".join(lines)


def parse_walls(text: str) -> WallSet:
    walls: WallSet = set()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            left, right = line.split("-")
            r1, c1 = (int(v) for v in left.split(","))
            r2, c2 = (int(v) for v in right.split(","))
            walls.add(make_edge(r1, c1, r2, c2))
        except Exception:
            continue
    return walls


# =====================================================================
# 2. AUTOMATIC BOARD LOCATOR & ENHANCED OCR
# =====================================================================
def _board_candidate_info(crop: np.ndarray, known_n: Optional[int] = None) -> Optional[dict]:
    """Scores a square crop by regular grid evidence, and - when it scores -
    also returns the fitted grid geometry, so the caller can re-crop to the
    grid's *actual* boundary instead of the loose contour box that produced
    this candidate. Returns None for anything that doesn't pass.

    known_n: when the page's own "Hard 8x8" label was already read, use that
    N directly (with a relaxed one-line-may-be-missing match) instead of
    guessing N from peak counts - guessing is where an 8x8 board with one
    too-faint boundary line gets silently misread as a 7x7 board (8 real
    peaks fit a complete 7x7 grid and an incomplete 8x8 grid about equally
    well from pixels alone; there's no resolving that ambiguity without
    outside information).
    """
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if min(h, w) < 120:
        return None

    aspect = min(w, h) / max(w, h)
    # Hard-rejecting anything below 0.94 threw out real boards whenever the
    # dilated contour fused in a sliver of neighboring UI (e.g. the "Hard
    # NxN" pill above the grid), which skews height vs width by more than
    # that. Only reject clearly non-square regions here; the aspect factor
    # in the final score below still penalizes imperfect squares.
    if aspect < 0.80:
        return None

    if known_n is not None:
        detected_n = known_n
        geometry = detect_grid_geometry(crop, detected_n, allow_one_missing=True)
    else:
        detected_n = detect_grid_size(crop, 4, 12)
        if detected_n is None:
            return None
        geometry = detect_grid_geometry(crop, detected_n)

    if geometry is None:
        return None

    xs, ys = geometry
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge_values = []
    for x in xs:
        xi = int(round(x))
        edge_values.append(float(np.mean(gx[:, max(0, xi - 2):min(w, xi + 3)])))
    for y in ys:
        yi = int(round(y))
        edge_values.append(float(np.mean(gy[max(0, yi - 2):min(h, yi + 3), :])))

    if not edge_values:
        return None

    # Penalize very small boards and reward square/aspect consistency.
    edge_score = float(np.mean(edge_values))
    size_score = min(1.0, (min(w, h) / 260.0))
    score = edge_score * (0.45 + 0.55 * aspect) * (0.70 + 0.30 * size_score)
    return {"score": score, "n": detected_n, "xs": xs, "ys": ys}


def auto_detect_board(screen_bgr: np.ndarray, collect_debug: bool = False, known_n: Optional[int] = None):
    """
    Finds the most grid-like square region instead of simply taking the largest
    square contour on screen. This avoids selecting unrelated cards, panels or
    other square UI elements on LinkedIn.

    BUGFIX (v3.9): a puzzle board made of adjacent colored regions (no single
    solid outer border) produces dozens of tiny, disconnected contours
    instead of one board-shaped contour - `findContours` alone then has
    nothing that passes the square/area filters, and "no board found" is the
    result almost every time regardless of thresholds. Before looking for
    contours, nearby edge fragments are now morphologically dilated together
    so the whole board's internal seams (cell borders, digit outlines, color
    region boundaries) fuse into one connected blob whose bounding box is the
    board. Tried at a few kernel sizes since the on-screen cell size (and
    therefore the right amount of "fusing") varies with board size/zoom.

    If collect_debug is True, returns (board_box_or_None, debug_candidates)
    where debug_candidates is every (x, y, w, h, score) considered, so a
    caller can visualize what almost matched even when nothing won.
    """
    try:
        gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 15, 3
        )

        screen_h, screen_w = gray.shape[:2]
        candidates: List[Tuple[int, int, int, int, float]] = []
        seen_boxes = set()

        for kernel_size in (1, 15, 25, 40):
            if kernel_size > 1:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
                merged = cv2.dilate(thresh, kernel, iterations=1)
            else:
                merged = thresh

            contours, _ = cv2.findContours(merged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if h < 100 or w < 100:
                    continue
                area = w * h
                if area < 10000 or area > screen_w * screen_h * 0.70:
                    continue
                aspect = w / float(h)
                if not (0.80 <= aspect <= 1.25):
                    continue

                # A dilated contour's box is inflated by roughly kernel_size/2
                # on each side beyond the real edges - shrink back so the
                # crop isn't needlessly oversized (the geometry fitter tolerates
                # a real margin fine, but there's no reason to hand it more
                # slack than necessary).
                shrink = kernel_size // 2
                x2, y2 = x + shrink, y + shrink
                w2, h2 = max(100, w - 2 * shrink), max(100, h - 2 * shrink)

                pad = max(4, int(min(w2, h2) * 0.03))
                x0 = max(0, x2 - pad)
                y0 = max(0, y2 - pad)
                x1 = min(screen_w, x2 + w2 + pad)
                y1 = min(screen_h, y2 + h2 + pad)

                key = (x0 // 8, y0 // 8, x1 // 8, y1 // 8)
                if key in seen_boxes:
                    continue
                seen_boxes.add(key)

                crop = screen_bgr[y0:y1, x0:x1]
                info = _board_candidate_info(crop, known_n=known_n)
                score = info["score"] if info else -1.0
                candidates.append((x0, y0, x1 - x0, y1 - y0, score, info))

        passing = [c for c in candidates if c[4] >= 0]

        if not passing:
            debug_out = [c[:5] for c in candidates]
            return (None, debug_out) if collect_debug else None

        # Prefer grid evidence first, area second. The previous version always
        # chose the largest square, which was the main source of false board picks.
        passing.sort(key=lambda item: (item[4], item[2] * item[3]), reverse=True)
        x, y, w, h, _, info = passing[0]

        # The contour box (even after the shrink/pad above) is still just a
        # rough guess - it can carry several extra pixels to tens of pixels
        # of slack on any side (rounded-corner padding, a fused label, the
        # dilation kernel's own footprint). That slack is exactly what made
        # Fast Solve's crop meaningfully looser than a hand-dragged Manual
        # Snip, which in turn threw off grid-size/geometry detection more
        # often. Since scoring this candidate already fit real grid lines
        # inside it (info["xs"]/["ys"]), snap the box to *that* boundary -
        # the same precision as a pixel-perfect manual selection.
        if info is not None:
            xs, ys = info["xs"], info["ys"]
            # A small margin here, not zero: cropping to the *exact* line
            # boundary put the outer grid lines right on the crop's edge
            # pixel, where Sobel has no neighboring pixels to compute a
            # gradient from - so the downstream re-detection (which the OCR
            # pipeline runs again on this final crop) would then fail to
            # re-find the very boundary this step just measured. A few
            # pixels of margin keeps the crop essentially as tight as a
            # hand-dragged manual snip while leaving edge detection room to
            # work.
            cell_w_est = (float(xs[-1]) - float(xs[0])) / max(1, len(xs) - 1)
            cell_h_est = (float(ys[-1]) - float(ys[0])) / max(1, len(ys) - 1)
            mgn_x = max(6.0, cell_w_est * 0.08)
            mgn_y = max(6.0, cell_h_est * 0.08)
            rx0, ry0 = float(xs[0]) - mgn_x, float(ys[0]) - mgn_y
            rx1, ry1 = float(xs[-1]) + mgn_x, float(ys[-1]) + mgn_y
            x = int(round(x + rx0))
            y = int(round(y + ry0))
            w = int(round(rx1 - rx0))
            h = int(round(ry1 - ry0))

        # Make the returned rectangle square around its center.
        side = min(w, h)
        cx = x + w / 2.0
        cy = y + h / 2.0
        x = int(round(cx - side / 2.0))
        y = int(round(cy - side / 2.0))
        x = max(0, min(screen_w - side, x))
        y = max(0, min(screen_h - side, y))
        result = (int(x), int(y), int(side), int(side))
        debug_out = [c[:5] for c in candidates]
        return (result, debug_out) if collect_debug else result
    except Exception:
        return (None, []) if collect_debug else None


def _wall_sides(
    walls: Optional[WallSet], r: int, c: int, rows: int, cols: int
) -> Tuple[bool, bool, bool, bool]:
    """Which of a cell's 4 sides (top, bottom, left, right) have a detected wall."""
    if not walls:
        return (False, False, False, False)
    top = r > 0 and has_wall(walls, r, c, r - 1, c)
    bottom = r < rows - 1 and has_wall(walls, r, c, r + 1, c)
    left = c > 0 and has_wall(walls, r, c, r, c - 1)
    right = c < cols - 1 and has_wall(walls, r, c, r, c + 1)
    return (top, bottom, left, right)


def find_nonblank_cells(
    board_bgr: np.ndarray,
    rows: int,
    cols: int,
    std_thresh: float = 12.0,
    walls: Optional[WallSet] = None,
) -> Set[Tuple[int, int]]:
    """Flags cells that contain enough interior visual activity to merit OCR.

    On a walled cell, a thin wall stroke (especially at an L-corner, where two
    segments meet and the corner blob is thicker/longer than a straight run)
    can intrude past the standard margin and get mistaken for digit content -
    the wall reads as high-variance "activity" just like a digit would. Cells
    with a wall on a given side get extra margin cut from that side before
    the variance check, so the wall itself is excluded from consideration.
    """
    if board_bgr is None or board_bgr.size == 0:
        return set()

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    xs, ys = _cell_bounds(board_bgr, rows, cols)
    result: Set[Tuple[int, int]] = set()

    for r in range(rows):
        y0, y1 = int(round(ys[r])), int(round(ys[r + 1]))
        for c in range(cols):
            x0, x1 = int(round(xs[c])), int(round(xs[c + 1]))
            top, bottom, left, right = _wall_sides(walls, r, c, rows, cols)
            mh = max(2, int((y1 - y0) * (0.34 if (top or bottom) else 0.22)))
            mw = max(2, int((x1 - x0) * (0.34 if (left or right) else 0.22)))
            iy0 = y0 + mh if top else y0 + min(mh, int((y1 - y0) * 0.22))
            iy1 = y1 - mh if bottom else y1 - min(mh, int((y1 - y0) * 0.22))
            ix0 = x0 + mw if left else x0 + min(mw, int((x1 - x0) * 0.22))
            ix1 = x1 - mw if right else x1 - min(mw, int((x1 - x0) * 0.22))
            if iy1 - iy0 < 4 or ix1 - ix0 < 4:
                continue
            inner = gray[min(iy1, iy0):max(iy0, iy1), min(ix1, ix0):max(ix0, ix1)]
            if inner.size == 0:
                continue
            if float(inner.std()) >= std_thresh:
                result.add((r, c))

    return result


def _nearest_cell_from_point(
    cx: float,
    cy: float,
    xs: np.ndarray,
    ys: np.ndarray,
) -> Optional[Tuple[int, int]]:
    rows = len(ys) - 1
    cols = len(xs) - 1
    c = int(np.searchsorted(xs, cx, side="right") - 1)
    r = int(np.searchsorted(ys, cy, side="right") - 1)

    # Usually the bbox center is inside a cell. Near a boundary, use the center
    # distance so a few pixels of OCR drift cannot move a digit arbitrarily far.
    c_candidates = range(max(0, c - 1), min(cols, c + 2))
    r_candidates = range(max(0, r - 1), min(rows, r + 2))
    best = None
    best_d = float("inf")
    for rr in r_candidates:
        cell_cy = (float(ys[rr]) + float(ys[rr + 1])) * 0.5
        for cc in c_candidates:
            cell_cx = (float(xs[cc]) + float(xs[cc + 1])) * 0.5
            dx = cx - cell_cx
            dy = cy - cell_cy
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best = (rr, cc)
    return best


def extract_all_digits(
    board_bgr: np.ndarray,
    rows: int,
    cols: int,
    reader,
) -> Dict[Tuple[int, int], int]:
    """
    Whole-board OCR with geometry-aware cell assignment.

    Digit centers are assigned to the nearest actual cell center, not by integer
    division with a theoretical equal cell width/height.
    """
    if board_bgr is None or board_bgr.size == 0:
        return {}

    h, w = board_bgr.shape[:2]
    xs, ys = _cell_bounds(board_bgr, rows, cols)
    cell_w = w / float(cols)
    cell_h = h / float(rows)

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    min_cell_dim = max(1.0, min(w / cols, h / rows))
    scale = float(np.clip(120.0 / min_cell_dim, 2.2, 5.0))
    big = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    try:
        results = reader.readtext(
            big,
            allowlist="0123456789",
            detail=1,
            paragraph=False,
            text_threshold=0.35,
            low_text=0.20,
            link_threshold=0.20,
            mag_ratio=1.0,
        )
    except Exception:
        return {}

    digits: Dict[Tuple[int, int], int] = {}
    best_conf: Dict[Tuple[int, int], float] = {}

    for bbox, text, conf in results:
        raw_text = "".join(filter(str.isdigit, str(text))).strip()
        if not raw_text:
            continue
        try:
            val = int(raw_text)
        except ValueError:
            continue
        if conf < 0.40 or not (1 <= val <= rows * cols):
            continue

        xs_box = [float(p[0]) for p in bbox]
        ys_box = [float(p[1]) for p in bbox]
        cx = sum(xs_box) / len(xs_box) / scale
        cy = sum(ys_box) / len(ys_box) / scale

        # A wall stroke (nothing to do with a digit) can get read as "1" by
        # a general text detector, since a lone straight line is visually
        # close enough to that glyph. Real printed digits sit comfortably
        # inside a cell with margin on all sides; a wall segment spans most
        # of one dimension of the cell while staying very thin on the other.
        # Reject detections shaped like a wall stroke rather than a digit.
        bbox_w = (max(xs_box) - min(xs_box)) / scale
        bbox_h = (max(ys_box) - min(ys_box)) / scale
        wall_like = (bbox_h > cell_h * 0.75 and bbox_w < cell_w * 0.35) or \
                    (bbox_w > cell_w * 0.75 and bbox_h < cell_h * 0.35)
        # "1" is the character most easily confused with a wall stroke, so
        # hold it to a stricter confidence bar than other digits.
        min_conf = 0.65 if val == 1 else 0.40
        if wall_like or conf < min_conf:
            continue

        cell = _nearest_cell_from_point(cx, cy, xs, ys)
        if cell is None:
            continue

        if cell not in best_conf or conf > best_conf[cell]:
            best_conf[cell] = float(conf)
            digits[cell] = val

    return digits


def extract_cell_digit(cell_bgr: np.ndarray, reader, max_val: int = 144) -> int:
    """Robust single-cell OCR fallback."""
    try:
        h, w = cell_bgr.shape[:2]
        margin_h = max(2, int(h * 0.20))
        margin_w = max(2, int(w * 0.20))
        if h - 2 * margin_h <= 2 or w - 2 * margin_w <= 2:
            return 0
        inner = cell_bgr[margin_h:h - margin_h, margin_w:w - margin_w]
        if inner.size == 0:
            return 0

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 10.0:
            return 0

        scaled = cv2.resize(inner, (0, 0), fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
        scaled_gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(scaled_gray)
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, otsu_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        variants = [enhanced, otsu, otsu_inv]
        best_val = 0
        best_conf = 0.0
        for var_img in variants:
            try:
                results = reader.readtext(
                    var_img,
                    allowlist="0123456789",
                    detail=1,
                    paragraph=False,
                )
            except Exception:
                continue
            for _, text, conf in results:
                raw = "".join(filter(str.isdigit, str(text))).strip()
                if not raw:
                    continue
                try:
                    val = int(raw)
                except ValueError:
                    continue
                # "1" is the character most easily confused with a lone wall
                # stroke by OCR - hold it to a stricter bar than other digits.
                min_conf = 0.72 if val == 1 else 0.55
                if 1 <= val <= max_val and conf >= min_conf and conf > best_conf:
                    best_val = val
                    best_conf = float(conf)
        return best_val
    except Exception:
        return 0


# =====================================================================
# 3. INTERACTIVE SNIPPER TOOL (FALLBACK)
# =====================================================================
class AreaSelector:
    def __init__(self, root: tk.Tk, callback):
        self.root = root
        self.callback = callback
        self.top = tk.Toplevel(root)
        self.top.attributes("-alpha", 0.3)
        self.top.attributes("-fullscreen", True)
        self.top.config(cursor="cross")

        self.canvas = tk.Canvas(self.top, cursor="cross", bg="grey")
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        self.start_x = self.start_y = 0
        self.rect = None

    def on_press(self, event):
        self.start_x = event.x
        self.start_y = event.y
        self.rect = self.canvas.create_rectangle(
            self.start_x, self.start_y, event.x, event.y, outline="red", width=2
        )

    def on_drag(self, event):
        if self.rect:
            self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_release(self, event):
        x1 = min(self.start_x, event.x)
        y1 = min(self.start_y, event.y)
        x2 = max(self.start_x, event.x)
        y2 = max(self.start_y, event.y)
        self.top.destroy()
        self.callback(x1, y1, x2, y2)


# =====================================================================
# 4. MAIN GUI APPLICATION
# =====================================================================
class ZipApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("LinkedIn Zip Auto-Solver v3.8")
        self.root.geometry("620x900")
        self.root.resizable(True, True)

        self.grid_size_var = tk.IntVar(value=6)
        self.auto_size_var = tk.BooleanVar(value=True)
        self.speed_var = tk.DoubleVar(value=0.10)
        self.solution_path: Optional[List[Tuple[int, int]]] = None
        self.screen_coords: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.reader = None
        self.device_info = "Not Loaded"

        # Canvas-based visual grid editor: numbers + walls
        self.grid_numbers: Dict[Tuple[int, int], int] = {}
        self.editor_cell_px = 40
        self.grid_canvas: Optional[tk.Canvas] = None

        # Wall detection state
        self.walls: WallSet = set()
        self.last_board_bgr: Optional[np.ndarray] = None

        self._build_ui()
        # Load the OCR engine right away in the background, so the first real
        # solve isn't slowed down by a one-time model load.
        self._preload_ocr_engine()

    def _build_ui(self):
        title = tk.Label(
            self.root, text="LinkedIn Zip Auto-Solver",
            font=("Helvetica", 15, "bold"), fg="#0a66c2"
        )
        title.pack(pady=4)

        # Settings panel
        settings_frame = tk.LabelFrame(self.root, text=" Settings ", padx=10, pady=3)
        settings_frame.pack(fill=tk.X, padx=20, pady=2)

        tk.Label(settings_frame, text="Grid Size (N x N):", font=("Helvetica", 9)).grid(row=0, column=0, sticky="w")
        size_btn_frame = tk.Frame(settings_frame)
        size_btn_frame.grid(row=0, column=1, padx=6, sticky="w")
        # Full 4x4-12x12 range as direct one-click presets (matches the
        # detect_grid_size(min_n=4, max_n=12) range used elsewhere), so any
        # board size the detector can recognize can also be picked manually.
        self.size_buttons: Dict[int, tk.Button] = {}
        for size in range(4, 13):
            b = tk.Button(
                size_btn_frame, text=f"{size}x{size}", width=4,
                font=("Helvetica", 8, "bold"),
                command=lambda s=size: self._set_manual_size(s)
            )
            b.pack(side=tk.LEFT, padx=1)
            self.size_buttons[size] = b
        self._refresh_size_buttons()

        chk_auto_size = tk.Checkbutton(
            settings_frame, text="Auto-detect size", variable=self.auto_size_var, font=("Helvetica", 8)
        )
        chk_auto_size.grid(row=1, column=0, columnspan=2, sticky="w")

        # Own row so it stays visible regardless of how many size-preset
        # buttons are on row 0 (the 4-12 range no longer leaves guaranteed
        # room to its right at every window width).
        tk.Label(settings_frame, text="Draw Speed (sec/step):", font=("Helvetica", 9)).grid(row=2, column=0, sticky="w", pady=(4, 0))
        spin_speed = tk.Spinbox(
            settings_frame, from_=0.02, to=0.15, increment=0.005, width=6,
            textvariable=self.speed_var, font=("Helvetica", 9)
        )
        spin_speed.grid(row=2, column=1, padx=6, pady=(4, 0), sticky="w")

        # Fast Solve button: scans, OCRs and solves immediately, no extra waiting
        btn_auto_all = tk.Button(
            self.root, text="⚡ FAST SOLVE — Scan Screen & Solve Now",
            command=self.start_auto_detect_pipeline, bg="#ff8c00", fg="white",
            font=("Helvetica", 11, "bold"), height=2
        )
        btn_auto_all.pack(fill=tk.X, padx=20, pady=4)
        self.btn_auto_all = btn_auto_all

        # Manual snip & recalculate buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill=tk.X, padx=20, pady=2)

        btn_snip = tk.Button(
            btn_frame, text="📸 Manual Snip (Recommended)",
            command=self.start_snip, bg="#0a66c2", fg="white",
            font=("Helvetica", 9, "bold"), height=1
        )
        btn_snip.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self.btn_snip = btn_snip

        btn_calc = tk.Button(
            btn_frame, text="🧩 Recalculate && Draw",
            # Manual edits (fixing an OCR mistake, toggling a wall) now go
            # straight into solving AND drawing on screen - there's no
            # separate "Auto-Play on Screen" step anymore. Every other
            # internal recalculate (single cell/wall edit callbacks) still
            # calls solve_from_editor() with auto_play_on_success left False,
            # so a valid path is not draw automatically on every keystroke -
            # only this explicit button commits to drawing.
            command=lambda: self.solve_from_editor(auto_play_on_success=True),
            bg="#0288d1", fg="white",
            font=("Helvetica", 9, "bold"), height=1
        )
        btn_calc.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))

        # Grid editor (visual: numbers + walls in the same preview)
        self.editor_frame = tk.LabelFrame(
            self.root, text=" Grid Preview (click a cell = edit number, click an edge = toggle wall) ", padx=5, pady=5
        )
        self.editor_frame.pack(padx=20, pady=3)
        self._rebuild_grid_editor()

        tk.Label(
            self.root,
            text="Thick line = wall (click an edge to toggle)   Blue circle = checkpoint (click to edit)",
            font=("Helvetica", 8), fg="#666"
        ).pack(pady=(0, 2))

        btn_rescan_walls = tk.Button(
            self.root, text="🧱 Re-scan Walls (last captured image)", command=self.rescan_walls,
            bg="#6b6b6b", fg="white", font=("Helvetica", 8, "bold")
        )
        btn_rescan_walls.pack(fill=tk.X, padx=20, pady=(0, 2))

        # Status label
        self.lbl_status = tk.Label(
            self.root, text="Status: Loading OCR engine...",
            fg="gray", font=("Helvetica", 9), wraplength=500
        )
        self.lbl_status.pack(pady=3)

        # Output / log box
        self.txt_result = tk.Text(self.root, height=5, width=62, font=("Consolas", 8))
        self.txt_result.pack(padx=20, pady=3)

    # -----------------------------------------------------------------
    # OCR engine lifecycle
    # -----------------------------------------------------------------
    def _ensure_reader_loaded(self):
        if self.reader is not None:
            return
        import io
        import contextlib
        import easyocr

        has_cuda = False
        try:
            import torch
            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            has_cuda = False

        # EasyOCR prints a raw "Using CPU. Note: ..." line straight to stdout
        # on init, which isn't a Python warning we can filter -- redirect it
        # away so it doesn't clutter the console/log the app is run from.
        _silence = io.StringIO()
        try:
            with contextlib.redirect_stdout(_silence), contextlib.redirect_stderr(_silence):
                try:
                    self.reader = easyocr.Reader(["en"], gpu=has_cuda)
                    self.device_info = "GPU (CUDA)" if has_cuda else "CPU"
                except Exception:
                    self.reader = easyocr.Reader(["en"], gpu=False)
                    self.device_info = "CPU (Fallback)"
        finally:
            pass

    def _preload_ocr_engine(self):
        """
        Loads EasyOCR right when the app starts (in the background) instead of
        on the first scan. EasyOCR's one-time model load is the main reason
        the very first solve used to feel slow -- by the time the user clicks
        Fast Solve, the engine is typically already warmed up and ready.

        The Fast Solve and Manual Snip buttons are disabled with a clear red
        warning while this is in progress, so the person can't accidentally
        start a scan before the engine is ready.
        """
        self.btn_auto_all.config(state=tk.DISABLED)
        self.btn_snip.config(state=tk.DISABLED)
        self.lbl_status.config(
            text="⚠ Loading OCR engine — please wait before starting Zip (do not click Fast Solve yet)...",
            fg="red"
        )

        def _worker():
            try:
                self._ensure_reader_loaded()

                def _on_ready():
                    self.btn_auto_all.config(state=tk.NORMAL)
                    self.btn_snip.config(state=tk.NORMAL)
                    self.lbl_status.config(
                        text=f"Status: Ready [{self.device_info}]. Click 'FAST SOLVE' or 'Manual Snip'.", fg="gray"
                    )

                self.root.after(0, _on_ready)
            except Exception as e:
                def _on_fail():
                    self.btn_auto_all.config(state=tk.NORMAL)
                    self.btn_snip.config(state=tk.NORMAL)
                    self.lbl_status.config(
                        text=f"Status: OCR engine failed to load ({e}). It will retry on first scan.", fg="red"
                    )
                self.root.after(0, _on_fail)

        threading.Thread(target=_worker, daemon=True).start()

    def _set_manual_size(self, size: int) -> None:
        """Wired to the 4x4-12x12 preset buttons. Picking one is an explicit
        override, so it also turns off Auto-detect size - otherwise the next
        scan would silently re-detect a different N and your click would look
        like it did nothing."""
        self.grid_size_var.set(size)
        self.auto_size_var.set(False)
        self._refresh_size_buttons()
        self._on_manual_size_change()

    def _refresh_size_buttons(self) -> None:
        current = self.grid_size_var.get()
        for size, btn in self.size_buttons.items():
            if size == current:
                btn.config(bg="#0a66c2", fg="white", relief=tk.SUNKEN)
            else:
                btn.config(bg="#e8e8e8", fg="black", relief=tk.RAISED)

    def _on_manual_size_change(self):
        self.grid_numbers = {}
        self.walls = set()
        self._rebuild_grid_editor()

    def _rebuild_grid_editor(self):
        for widget in self.editor_frame.winfo_children():
            widget.destroy()

        n = self.grid_size_var.get()
        # Smaller cells for bigger grids (12x12), larger cells for small grids;
        # total canvas width stays roughly constant (~380-460px).
        self.editor_cell_px = max(26, min(46, 440 // n))
        size_px = self.editor_cell_px * n

        self.grid_canvas = tk.Canvas(
            self.editor_frame, width=size_px, height=size_px, bg="white",
            highlightthickness=1, highlightbackground="#999999"
        )
        self.grid_canvas.pack()
        self.grid_canvas.bind("<Button-1>", self._on_grid_canvas_click)
        self._redraw_grid_canvas()

    def _redraw_grid_canvas(self):
        if self.grid_canvas is None:
            return
        c = self.grid_canvas
        c.delete("all")
        n = self.grid_size_var.get()
        px = self.editor_cell_px

        # Thin grid lines
        for i in range(n + 1):
            c.create_line(i * px, 0, i * px, n * px, fill="#e2e2e2")
            c.create_line(0, i * px, n * px, i * px, fill="#e2e2e2")

        # Walls (thick black line)
        for edge in self.walls:
            (r1, c1), (r2, c2) = sorted(edge)
            if r1 == r2:  # vertical wall
                x = max(c1, c2) * px
                c.create_line(x, r1 * px, x, (r1 + 1) * px, fill="#111111", width=5)
            else:  # horizontal wall
                y = max(r1, r2) * px
                c.create_line(c1 * px, y, (c1 + 1) * px, y, fill="#111111", width=5)

        # Checkpoint numbers (blue circle)
        font_size = max(8, px // 3)
        for (r, cc), val in self.grid_numbers.items():
            cx, cy = cc * px + px / 2, r * px + px / 2
            rad = px * 0.34
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill="#0a66c2", outline="")
            c.create_text(cx, cy, text=str(val), fill="white", font=("Helvetica", font_size, "bold"))

    def _on_grid_canvas_click(self, event):
        n = self.grid_size_var.get()
        px = self.editor_cell_px
        col = int(event.x // px)
        row = int(event.y // px)
        if not (0 <= row < n and 0 <= col < n):
            return

        # Click near a cell edge -> toggle wall; click near the center -> edit number
        gx, gy = event.x % px, event.y % px
        tol = px * 0.24
        near_left, near_right = gx < tol, (px - gx) < tol
        near_top, near_bottom = gy < tol, (px - gy) < tol

        if near_left and col > 0:
            self._toggle_wall(row, col - 1, row, col)
            return
        if near_right and col < n - 1:
            self._toggle_wall(row, col, row, col + 1)
            return
        if near_top and row > 0:
            self._toggle_wall(row - 1, col, row, col)
            return
        if near_bottom and row < n - 1:
            self._toggle_wall(row, col, row + 1, col)
            return

        self._edit_cell_number(row, col)

    def _toggle_wall(self, r1: int, c1: int, r2: int, c2: int):
        edge = make_edge(r1, c1, r2, c2)
        if edge in self.walls:
            self.walls.discard(edge)
        else:
            self.walls.add(edge)
        self._redraw_grid_canvas()
        self.solve_from_editor()

    def _edit_cell_number(self, r: int, c: int):
        current = self.grid_numbers.get((r, c))
        val = simpledialog.askstring(
            "Checkpoint Number",
            f"Number for cell ({r},{c}) (leave blank to clear):",
            initialvalue=str(current) if current is not None else "",
            parent=self.root,
        )
        if val is None:
            return
        val = val.strip()
        if val == "":
            self.grid_numbers.pop((r, c), None)
        elif val.isdigit():
            self.grid_numbers[(r, c)] = int(val)
        self._redraw_grid_canvas()
        self.solve_from_editor()

    # -----------------------------------------------------------------
    # Screen capture pipeline
    # -----------------------------------------------------------------
    def start_auto_detect_pipeline(self):
        self.lbl_status.config(text="Status: Scanning screen for game board...", fg="blue")
        # withdraw() removes the window instantly (no taskbar-minimize
        # animation like iconify() has on Windows). iconify() was still
        # partially visible when the screenshot fired, so its own panel
        # got captured and confused board/wall detection, especially on
        # denser grids (8x8+) where its UI lines look like extra cells.
        self.root.withdraw()
        self.root.update_idletasks()
        self.root.after(150, self._execute_screen_scan)

    def _execute_screen_scan(self):
        def _worker():
            try:
                screenshot = ImageGrab.grab()
                screen_bgr = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
                board_box, all_candidates = auto_detect_board(screen_bgr, collect_debug=True)

                # Read the size straight off the page's own "Hard 6x6" /
                # "Medium 8x8" label, then redo detection with that N
                # confirmed rather than guessed. Guessing N from grid-line
                # peak counts is fundamentally ambiguous whenever even one
                # real boundary line is too faint to register (an 8x8 board
                # missing one line's peak is pixel-for-pixel close to a real
                # 7x7 board) - and critically, the FIRST pass's board_box was
                # tightened to whatever (possibly wrong) N it guessed, so if
                # that guess was off, the crop itself is the wrong size and
                # needs to be redone, not just relabeled.
                size_hint = None
                if board_box and self.auto_size_var.get():
                    if self.reader is None:
                        self._ensure_reader_loaded()
                    size_hint = read_size_from_label(screen_bgr, board_box, self.reader)
                    if size_hint:
                        board_box2, all_candidates2 = auto_detect_board(
                            screen_bgr, collect_debug=True, known_n=size_hint
                        )
                        if board_box2:
                            board_box, all_candidates = board_box2, all_candidates2

                # Debug dump: full screen with EVERY considered candidate box
                # drawn (not just the winner), color-coded by why it did or
                # didn't pass, plus the winner (or "not found") marked clearly.
                # This is what actually tells us whether nothing was found at
                # all, or things were found and rejected, and why.
                debug_full = screen_bgr.copy()
                for (cx0, cy0, cw, ch, cscore) in all_candidates:
                    color = (0, 200, 255) if cscore >= 0 else (60, 60, 200)  # orange=passed grid check, dark red=failed
                    cv2.rectangle(debug_full, (cx0, cy0), (cx0 + cw, cy0 + ch), color, 1)
                    cv2.putText(debug_full, f"{cscore:.2f}", (cx0 + 3, cy0 + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                if board_box:
                    bx, by, bw, bh = board_box
                    cv2.rectangle(debug_full, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
                    if size_hint:
                        cv2.putText(debug_full, f"label says {size_hint}x{size_hint}", (bx, by - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.putText(debug_full, f"NO BOARD DETECTED ({len(all_candidates)} candidates tried)",
                                (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                _save_debug_image("last_scan_full.png", debug_full)

                def _on_scan_finished():
                    self.root.deiconify()
                    self.root.lift()
                    if board_box:
                        x, y, w, h = board_box
                        cropped = screenshot.crop((x, y, x + w, y + h))
                        self.lbl_status.config(
                            text=f"Status: Board auto-detected at ({x},{y}, {w}x{h}). Running OCR...", fg="green"
                        )
                        self.run_pipeline(
                            cropped, offset_x=x, offset_y=y,
                            auto_play_after=True, size_hint=size_hint
                        )
                    else:
                        # Fast Solve must never launch a second capture/snipping flow.
                        # Manual Snip remains available as a separate button.
                        self.lbl_status.config(
                            text="Status: Fast Solve could not locate the board in the captured screen. Use Manual Snip.",
                            fg="orange"
                        )

                self.root.after(0, _on_scan_finished)
            except Exception as e:
                def _on_error():
                    self.root.deiconify()
                    self.root.lift()
                    self.lbl_status.config(text=f"Status: Error during screen scan: {e}", fg="red")
                self.root.after(0, _on_error)

        threading.Thread(target=_worker, daemon=True).start()

    def start_snip(self):
        self.root.withdraw()
        self.root.update_idletasks()
        self.root.after(150, lambda: AreaSelector(self.root, self.process_selected_area))

    def process_selected_area(self, x1: int, y1: int, x2: int, y2: int):
        if x2 - x1 < 60 or y2 - y1 < 60:
            self.root.deiconify()
            self.root.lift()
            self.lbl_status.config(text="Status: Selection too small. Try again.", fg="red")
            return
        # The fullscreen selector overlay (AreaSelector) has already called
        # self.top.destroy(), but give the event loop one tick to actually
        # remove those pixels before grabbing, so no red selection-rectangle
        # residue ends up in the captured board image.
        self.root.update()
        screenshot = ImageGrab.grab(bbox=(x1, y1, x2, y2))
        self.root.deiconify()
        self.root.lift()
        self.lbl_status.config(text="Status: Processing OCR on selected area...", fg="blue")
        # Same one-shot behavior as Fast Solve now: OCR + solve + draw,
        # no separate "Auto-Play on Screen" click needed afterwards.
        self.run_pipeline(screenshot, offset_x=x1, offset_y=y1, auto_play_after=True)

    def run_pipeline(
        self, pil_img: Image.Image, offset_x: int, offset_y: int,
        auto_play_after: bool = False, size_hint: Optional[int] = None
    ):
        threading.Thread(
            target=self._async_ocr, args=(pil_img, offset_x, offset_y, auto_play_after, size_hint), daemon=True
        ).start()

    def _async_ocr(
        self, pil_img: Image.Image, offset_x: int, offset_y: int,
        auto_play_after: bool = False, size_hint: Optional[int] = None
    ):
        try:
            if self.reader is None:
                self.root.after(0, lambda: self.lbl_status.config(text="Status: Loading OCR engine...", fg="blue"))
                self._ensure_reader_loaded()

            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            h, w, _ = img.shape

            # size_hint comes from reading the page's own "Hard 8x8" label
            # (Fast Solve only) - it's ground truth, not a guess, so it wins
            # over grid-line counting outright. Counting is used only as a
            # fallback when no label was readable.
            #
            # allow_one_missing relaxes the geometry fit to tolerate one real
            # boundary line being too faint to register as a pixel peak
            # (filling it in from the fitted step/phase model instead of
            # failing the whole board over it) - safe only when N is truly
            # known rather than guessed. A user-picked size preset button is
            # just as authoritative as the label OCR for this purpose (more
            # so, actually - it's a direct human confirmation), so both
            # count; a live grid-line-count guess does not, since relaxing
            # there just trades a clean failure for a wrong-size false
            # positive (this is exactly how an 8x8 board with one faint line
            # was getting silently misread as 7x7).
            n = self.grid_size_var.get()
            allow_one_missing = False
            if size_hint:
                n = size_hint
                allow_one_missing = True
            elif not self.auto_size_var.get():
                allow_one_missing = True
            elif self.auto_size_var.get():
                detected_n = detect_grid_size(img, min_n=4, max_n=12)
                if detected_n:
                    n = detected_n

            # Use the actual detected grid geometry for both OCR assignment and
            # mouse coordinates. The previous equal-pixel assumption caused
            # cumulative drift on larger boards.
            xs, ys = _cell_bounds(img, n, n, allow_one_missing=allow_one_missing)

            self.last_board_bgr = img  # kept for the "Re-scan Walls" button
            # Unannotated crop, saved before any overlay is drawn on top of
            # it - last_scan_grid.png below already has the green/red/blue
            # debug drawing burned into its pixels, which makes it useless
            # for checking what OCR actually saw at a given spot (the label
            # itself is what you'd be looking at, not the underlying pixels).
            # This one is the ground truth for that kind of check.
            _save_debug_image("last_scan_board_raw.png", img)

            # Walls are now detected BEFORE digit OCR (previously computed
            # after), specifically so the digit-detection passes below can
            # exclude wall-adjacent margins - a wall corner intruding into a
            # cell's "inner" crop was being misread as a digit (most often a
            # thin wall stroke read as "1"), especially on denser 8x8+ boards
            # where the margin is only a few pixels wide.
            walls = detect_walls(img, n, n)

            extracted_coords = {}
            for r in range(n):
                for c in range(n):
                    cx = int(round(offset_x + (float(xs[c]) + float(xs[c + 1])) * 0.5))
                    cy = int(round(offset_y + (float(ys[r]) + float(ys[r + 1])) * 0.5))
                    extracted_coords[(r, c)] = (cx, cy)

            # PHASE 1 (speed): OCR the whole board in a single pass
            digits_map = extract_all_digits(img, n, n, self.reader)

            # PHASE 2 (accuracy): re-check, one by one with the more thorough
            # multi-variant method, only the cells that visually look "filled"
            # but were missed by Phase 1. This keeps the speed win (only a
            # handful of suspect cells get re-scanned) while recovering
            # accuracy that a single fast pass can lose.
            nonblank_cells = find_nonblank_cells(img, n, n, walls=walls)
            missing_cells = nonblank_cells - set(digits_map.keys())
            for (r, c) in missing_cells:
                x0, x1 = int(round(xs[c])), int(round(xs[c + 1]))
                y0, y1 = int(round(ys[r])), int(round(ys[r + 1]))
                # Same wall-margin exclusion as find_nonblank_cells: shrink
                # the crop further on any side that has a detected wall so
                # extract_cell_digit never sees the wall stroke itself.
                top, bottom, left, right = _wall_sides(walls, r, c, n, n)
                cw, ch = x1 - x0, y1 - y0
                cx0 = x0 + int(cw * 0.16) if left else x0
                cx1 = x1 - int(cw * 0.16) if right else x1
                cy0 = y0 + int(ch * 0.16) if top else y0
                cy1 = y1 - int(ch * 0.16) if bottom else y1
                if cx1 - cx0 < cw * 0.5:
                    cx0, cx1 = x0, x1
                if cy1 - cy0 < ch * 0.5:
                    cy0, cy1 = y0, y1
                crop = img[cy0:cy1, cx0:cx1]
                val = extract_cell_digit(crop, self.reader, max_val=n * n)
                if val > 0:
                    digits_map[(r, c)] = val

            # Debug dump: the exact grid lines / walls / digits the pipeline
            # decided on, drawn over the captured board. If the size or the
            # drawn grid looks wrong, zip_debug/last_scan_grid.png shows why
            # (misplaced lines, misread digits, missed walls) instead of
            # having to guess from symptoms alone.
            try:
                debug_grid = img.copy()
                for gx in xs:
                    xi = int(round(gx))
                    cv2.line(debug_grid, (xi, 0), (xi, img.shape[0]), (0, 255, 0), 1)
                for gy in ys:
                    yi = int(round(gy))
                    cv2.line(debug_grid, (0, yi), (img.shape[1], yi), (0, 255, 0), 1)
                for edge in walls:
                    (er1, ec1), (er2, ec2) = sorted(edge)
                    if er1 == er2:
                        wx = int(round(xs[max(ec1, ec2)]))
                        cv2.line(debug_grid, (wx, int(round(ys[er1]))), (wx, int(round(ys[er1 + 1]))), (0, 0, 255), 3)
                    else:
                        wy = int(round(ys[max(er1, er2)]))
                        cv2.line(debug_grid, (int(round(xs[ec1])), wy), (int(round(xs[ec1 + 1])), wy), (0, 0, 255), 3)
                for (dr, dc), dval in digits_map.items():
                    dcx = int(round((xs[dc] + xs[dc + 1]) / 2))
                    dcy = int(round((ys[dr] + ys[dr + 1]) / 2))
                    cv2.putText(debug_grid, str(dval), (dcx - 8, dcy + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                cv2.putText(debug_grid, f"n={n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                _save_debug_image("last_scan_grid.png", debug_grid)
            except Exception:
                pass

            def _update_ui_with_ocr():
                self.grid_size_var.set(n)
                self._refresh_size_buttons()
                self._rebuild_grid_editor()
                self.screen_coords = extracted_coords
                self.grid_numbers = dict(digits_map)
                self.walls = walls
                self._redraw_grid_canvas()
                self.solve_from_editor(auto_play_on_success=auto_play_after)

            self.root.after(0, _update_ui_with_ocr)
        except Exception as e:
            self.root.after(0, lambda: self.lbl_status.config(text=f"OCR Error: {e}", fg="red"))

    # -----------------------------------------------------------------
    # Solving
    # -----------------------------------------------------------------
    def solve_from_editor(self, auto_play_on_success: bool = False):
        n = self.grid_size_var.get()
        grid = [[0] * n for _ in range(n)]
        target_nums = {}

        # Safety net: silently drop any checkpoint number outside the valid
        # range for this grid size, rather than letting one bad value (e.g.
        # a garbled OCR read) cascade into a total validation failure.
        for (r, c), val in list(self.grid_numbers.items()):
            if not (0 <= r < n and 0 <= c < n):
                continue
            if not (1 <= val <= n * n):
                continue
            grid[r][c] = val
            target_nums[val] = (r, c)

        if 1 not in target_nums:
            self.lbl_status.config(
                text="Status: Node '1' missing. Click the start cell and type 1, then click Recalculate!", fg="red"
            )
            return

        max_num = max(target_nums.keys())
        missing_nums = [x for x in range(1, max_num + 1) if x not in target_nums]
        if missing_nums:
            self.lbl_status.config(
                text=f"Status: Missing target number(s): {missing_nums}. Check preview grid!", fg="red"
            )
            return

        walls = set(self.walls)

        # AVOID FREEZING ON LARGE GRIDS (10x10-12x12): solve_zip can potentially
        # take a few seconds (especially with missing/incorrect walls or
        # numbers). So the search runs on its own thread; the UI stays responsive.
        self.lbl_status.config(text="Status: Solving...", fg="blue")

        def _worker():
            t_start = time.time()
            path = solve_zip(grid, target_nums, walls)
            solve_time = (time.time() - t_start) * 1000
            self.root.after(0, lambda: self._on_solve_finished(path, target_nums, solve_time, auto_play_on_success))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_solve_finished(self, path, target_nums, solve_time, auto_play_on_success: bool = False):
        if path:
            self.solution_path = path
            self.lbl_status.config(
                text=f"Status: Solved ({len(path)} steps in {solve_time:.1f} ms) [{self.device_info}]. Ready to Draw!", fg="green"
            )

            self.txt_result.delete("1.0", tk.END)
            self.txt_result.insert(tk.END, f"Target Checkpoints: {dict(sorted(target_nums.items()))}\n")
            self.txt_result.insert(tk.END, f"Solution Path ({len(path)} steps):\n{path}")

            if auto_play_on_success:
                # Fast Solve = scan + solve + draw in one action, no extra click and no extra wait needed.
                self.start_auto_play(skip_countdown=True)
        elif solve_time >= 14500:  # close to the max_seconds limit: likely timed out
            self.lbl_status.config(
                text="Status: Timed out. Likely a missing/incorrect wall or checkpoint number — check the grid & walls.",
                fg="red",
            )
        else:
            self.lbl_status.config(text="Status: No valid path found. Check/correct numbers in preview.", fg="red")

    def rescan_walls(self):
        """Re-runs wall detection on the last captured screenshot."""
        if self.last_board_bgr is None:
            self.lbl_status.config(
                text="Status: No captured board yet. Run Auto-Detect or Manual Snip first.", fg="red"
            )
            return
        n = self.grid_size_var.get()
        walls = detect_walls(self.last_board_bgr, n, n)
        self.walls = walls
        self._redraw_grid_canvas()
        self.lbl_status.config(text=f"Status: Re-scanned walls ({len(walls)} found).", fg="blue")
        self.solve_from_editor()

    # -----------------------------------------------------------------
    # Auto-Play (drawing the solution on screen)
    # -----------------------------------------------------------------
    def start_auto_play(self, skip_countdown: bool = False):
        if not self.solution_path:
            return
        if skip_countdown:
            self.lbl_status.config(text="Status: Drawing now...", fg="orange")
        else:
            self.lbl_status.config(text="Status: Drawing starts in 2 seconds... Release mouse!", fg="orange")
        threading.Thread(target=self._play_steps, args=(skip_countdown,), daemon=True).start()

    def _play_steps(self, skip_countdown: bool = False):
        if not skip_countdown:
            time.sleep(2)
        # Enforce a minimum step duration so the page reliably registers each
        # cell; very small values (e.g. 0.005s) let the browser miss mouse
        # events, which made Auto-Play look "broken".
        speed = max(self.speed_var.get(), 0.02)
        start_r, start_c = self.solution_path[0]
        start_x, start_y = self.screen_coords.get((start_r, start_c), (0, 0))

        if start_x == 0 and start_y == 0:
            self.root.after(0, lambda: self.lbl_status.config(
                text="Status: Coordinates missing. Please run Auto-Detect or Snip!", fg="red"
            ))
            return

        pyautogui.moveTo(start_x, start_y)
        pyautogui.mouseDown()
        time.sleep(0.08)  # short pause so the page registers the drag start

        for r, c in self.solution_path[1:]:
            nx, ny = self.screen_coords[(r, c)]
            pyautogui.moveTo(nx, ny, duration=speed)

        time.sleep(0.08)  # short pause so the page registers the final cell
        pyautogui.mouseUp()
        self.root.after(0, lambda: self.lbl_status.config(
            text="Status: Auto-draw completed successfully!", fg="green"
        ))


if __name__ == "__main__":
    root = tk.Tk()
    app = ZipApp(root)
    root.mainloop()