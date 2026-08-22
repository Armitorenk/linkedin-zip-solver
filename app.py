"""
LinkedIn Zip Auto-Solver (v3.7)
"""

import sys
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
# 1b. WALL DETECTION
# =====================================================================
def detect_walls(
    board_bgr: np.ndarray,
    rows: int,
    cols: int,
    darkness_thresh: int = 95,
    min_run_ratio: float = 0.35,
) -> WallSet:
    """
    Detects THICK black wall lines between cells. To avoid confusing them with
    normal thin grid lines, a narrow strip is scanned along each edge and we
    check whether that strip contains a long, unbroken dark band (a few stray
    dark pixels -> grid line/shadow; a long dark band -> a wall).

    The sampling strip width scales with cell size so this stays reliable for
    both large (4x4-8x8) and small (9x9-12x12) cells, where a fixed pixel
    width would be relatively too wide or too narrow.

    NOTE: this is a visual heuristic; darkness_thresh / min_run_ratio may need
    light calibration for LinkedIn's exact theme/contrast. Detected walls are
    shown directly on the grid preview and can be toggled by clicking an edge
    before solving.
    """
    h, w = board_bgr.shape[:2]
    if h == 0 or w == 0:
        return set()

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    cell_h = h / rows
    cell_w = w / cols
    walls: WallSet = set()

    # Scale the sampling band with cell size instead of a fixed pixel width,
    # so small cells (10x10-12x12) get a proportionally narrower/appropriate band.
    band = max(2, min(6, int(round(min(cell_w, cell_h) * 0.07))))

    def longest_dark_run_ratio(strip: np.ndarray) -> float:
        if strip.size == 0:
            return 0.0
        dark = strip < darkness_thresh
        best = cur = 0
        for v in dark:
            if v:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best / len(strip)

    # Vertical walls: between cell (r,c) and (r,c+1)
    for r in range(rows):
        y0 = int((r + 0.2) * cell_h)
        y1 = int((r + 0.8) * cell_h)
        if y1 <= y0:
            continue
        for c in range(cols - 1):
            x = int((c + 1) * cell_w)
            x_lo, x_hi = max(0, x - band), min(w, x + band + 1)
            if x_hi <= x_lo:
                continue
            strip = gray[y0:y1, x_lo:x_hi].min(axis=1)
            if longest_dark_run_ratio(strip) >= min_run_ratio:
                walls.add(make_edge(r, c, r, c + 1))

    # Horizontal walls: between cell (r,c) and (r+1,c)
    for c in range(cols):
        x0 = int((c + 0.2) * cell_w)
        x1 = int((c + 0.8) * cell_w)
        if x1 <= x0:
            continue
        for r in range(rows - 1):
            y = int((r + 1) * cell_h)
            y_lo, y_hi = max(0, y - band), min(h, y + band + 1)
            if y_hi <= y_lo:
                continue
            strip = gray[y_lo:y_hi, x0:x1].min(axis=0)
            if longest_dark_run_ratio(strip) >= min_run_ratio:
                walls.add(make_edge(r, c, r + 1, c))

    return walls


def format_walls(walls: WallSet) -> str:
    """Formats a wall set as 'r1,c1-r2,c2' lines (useful for exporting/debugging)."""
    lines = []
    for edge in walls:
        (r1, c1), (r2, c2) = sorted(edge)
        lines.append(f"{r1},{c1}-{r2},{c2}")
    lines.sort()
    return "\n".join(lines)


def parse_walls(text: str) -> WallSet:
    """Parses 'r1,c1-r2,c2' formatted lines back into a wall set. Skips malformed lines."""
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
def auto_detect_board(screen_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Detects the square game board contour on screen."""
    try:
        gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            aspect_ratio = w / float(h)
            area = w * h

            if 0.85 <= aspect_ratio <= 1.15 and 20000 <= area <= 1500000:
                candidates.append((x, y, w, h, area))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[4], reverse=True)
        best = candidates[0]
        return int(best[0]), int(best[1]), int(best[2]), int(best[3])
    except Exception:
        return None


def _dominant_period(profile: np.ndarray) -> Optional[float]:
    """Finds the dominant periodicity (in pixels) of a 1D signal (row/col edge profile) via autocorrelation."""
    profile = profile.astype(np.float64)
    profile = profile - profile.mean()
    if profile.size < 10 or np.allclose(profile, 0):
        return None
    corr = np.correlate(profile, profile, mode="full")
    corr = corr[len(corr) // 2:]
    min_lag = max(4, len(profile) // 50)
    if len(corr) <= min_lag + 2:
        return None
    segment = corr[min_lag:]
    if segment.size == 0:
        return None
    peak_idx = int(np.argmax(segment)) + min_lag
    return float(peak_idx) if peak_idx > 0 else None


def detect_grid_size(board_bgr: np.ndarray, min_n: int = 4, max_n: int = 12) -> Optional[int]:
    """
    Estimates the N x N board size from the pixel period of the regular grid
    lines (row and column profiles are estimated independently, since Zip
    boards are square).

    IMPORTANT (v3.7): row and column estimates must agree (within 1) before
    we trust the result. Earlier versions used either estimate independently,
    which worked fine up to about 8x8 but became unreliable for 9x9-12x12
    (thinner grid lines -> the autocorrelation peak is easier to confuse with
    noise/digit strokes on ONE axis). Requiring agreement between both axes
    means a bad single-axis read no longer silently overrides the correct
    manual/current grid size -- it now falls back to None (keep current size)
    instead of guessing wrong.
    """
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    if h < 40 or w < 40:
        return None

    col_profile = np.abs(np.diff(gray, axis=1)).sum(axis=0)
    row_profile = np.abs(np.diff(gray, axis=0)).sum(axis=1)

    period_x = _dominant_period(col_profile)
    period_y = _dominant_period(row_profile)

    n_x = round(w / period_x) if period_x and period_x > 3 else None
    n_y = round(h / period_y) if period_y and period_y > 3 else None

    n_x = n_x if (n_x and min_n <= n_x <= max_n) else None
    n_y = n_y if (n_y and min_n <= n_y <= max_n) else None

    if n_x and n_y:
        if abs(n_x - n_y) <= 1:
            return n_x if n_x == n_y else round((n_x + n_y) / 2)
        return None  # axes disagree -> don't guess, keep the current/manual size
    if n_x and not n_y:
        return n_x
    if n_y and not n_x:
        return n_y
    return None


def find_nonblank_cells(board_bgr: np.ndarray, rows: int, cols: int, std_thresh: float = 14.0) -> Set[Tuple[int, int]]:
    """
    Flags a cell as 'non-blank' if its inner region has enough contrast/variance
    (likely containing a digit/circle). Does not run OCR -- this is a cheap
    pre-filter used to decide which cells deserve a targeted second-pass OCR
    (extract_cell_digit) after the fast single-pass whole-board OCR.
    """
    h, w = board_bgr.shape[:2]
    if h == 0 or w == 0:
        return set()
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    cell_h = h / rows
    cell_w = w / cols
    result: Set[Tuple[int, int]] = set()

    for r in range(rows):
        y0, y1 = int(r * cell_h), int((r + 1) * cell_h)
        for c in range(cols):
            x0, x1 = int(c * cell_w), int((c + 1) * cell_w)
            mh, mw = max(1, int((y1 - y0) * 0.18)), max(1, int((x1 - x0) * 0.18))
            inner = gray[y0 + mh:y1 - mh, x0 + mw:x1 - mw]
            if inner.size == 0:
                continue
            if inner.std() >= std_thresh:
                result.add((r, c))

    return result


def extract_all_digits(board_bgr: np.ndarray, rows: int, cols: int, reader) -> Dict[Tuple[int, int], int]:
    """
    SPEED FIX: previously every cell was OCR'd separately with 3 variants each
    (e.g. 9x9 = 81 cells x 3 = 243 calls). Instead, the whole board is passed
    through OCR in ONE call; each detected digit is assigned to the nearest
    cell by its center coordinate. This cuts OCR time by an order of magnitude.

    The upscale factor is adaptive: smaller cells (10x10-12x12 boards squeeze
    more, smaller cells into the same physical area) get a higher zoom factor
    so digit strokes stay legible to the OCR engine -- this is part of what
    was going wrong above 8x8.
    """
    h, w = board_bgr.shape[:2]
    if h == 0 or w == 0:
        return {}
    cell_h = h / rows
    cell_w = w / cols

    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive zoom: aim for an effective cell render size of ~110px so digits
    # stay legible regardless of how small the actual on-screen cells are.
    min_cell_dim = max(1.0, min(cell_w, cell_h))
    scale = float(np.clip(110.0 / min_cell_dim, 2.0, 4.5))
    big = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    try:
        results = reader.readtext(big, allowlist="0123456789", detail=1, paragraph=False)
    except Exception:
        return {}

    digits: Dict[Tuple[int, int], int] = {}
    best_conf: Dict[Tuple[int, int], float] = {}

    for bbox, text, conf in results:
        raw_text = "".join(filter(str.isdigit, str(text))).strip()
        if not raw_text or conf < 0.35:
            continue
        val = int(raw_text)
        if not (1 <= val <= rows * cols):
            continue

        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        cx = (sum(xs) / len(xs)) / scale
        cy = (sum(ys) / len(ys)) / scale
        c = min(cols - 1, max(0, int(cx // cell_w)))
        r = min(rows - 1, max(0, int(cy // cell_h)))

        # If multiple detections land in the same cell, keep the most confident one
        if (r, c) not in best_conf or conf > best_conf[(r, c)]:
            best_conf[(r, c)] = conf
            digits[(r, c)] = val

    return digits


def extract_cell_digit(cell_bgr: np.ndarray, reader) -> int:
    """Contrast- and confidence-filtered single-cell digit extraction (used as a targeted fallback)."""
    try:
        h, w = cell_bgr.shape[:2]
        # Margin to exclude cell borders
        margin_h = max(2, int(h * 0.18))
        margin_w = max(2, int(w * 0.18))
        inner = cell_bgr[margin_h:h - margin_h, margin_w:w - margin_w]

        if inner.size == 0:
            return 0

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

        # Flat color / blank cell check
        if gray.std() < 14.0:
            return 0

        scaled = cv2.resize(inner, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        scaled_gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)

        _, otsu = cv2.threshold(scaled_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, otsu_inv = cv2.threshold(scaled_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        variants = [scaled_gray, otsu, otsu_inv]

        for var_img in variants:
            try:
                results = reader.readtext(var_img, allowlist="0123456789", detail=1)
                for bbox, text, conf in results:
                    raw_text = "".join(filter(str.isdigit, str(text))).strip()
                    if raw_text and conf >= 0.40:
                        val = int(raw_text)
                        if 1 <= val <= 144:
                            return val
            except Exception:
                continue
    except Exception:
        pass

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
        self.root.title("LinkedIn Zip Auto-Solver v3.7")
        self.root.geometry("620x900")
        self.root.resizable(True, True)

        self.grid_size_var = tk.IntVar(value=6)
        self.auto_size_var = tk.BooleanVar(value=True)
        self.speed_var = tk.DoubleVar(value=0.03)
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
        spin_grid = tk.Spinbox(
            settings_frame, from_=4, to=12, width=5,
            textvariable=self.grid_size_var, font=("Helvetica", 9, "bold"),
            command=self._on_manual_size_change
        )
        spin_grid.grid(row=0, column=1, padx=6)

        chk_auto_size = tk.Checkbutton(
            settings_frame, text="Auto-detect size", variable=self.auto_size_var, font=("Helvetica", 8)
        )
        chk_auto_size.grid(row=1, column=0, columnspan=2, sticky="w")

        tk.Label(settings_frame, text="Draw Speed (sec/step):", font=("Helvetica", 9)).grid(row=0, column=2, sticky="w", padx=(10, 0))
        spin_speed = tk.Spinbox(
            settings_frame, from_=0.02, to=0.15, increment=0.005, width=6,
            textvariable=self.speed_var, font=("Helvetica", 9)
        )
        spin_speed.grid(row=0, column=3, padx=6)

        # Fast Solve button: scans, OCRs and solves immediately, no extra waiting
        btn_auto_all = tk.Button(
            self.root, text="⚡ FAST SOLVE — Scan Screen & Solve Now",
            command=self.start_auto_detect_pipeline, bg="#ff8c00", fg="white",
            font=("Helvetica", 11, "bold"), height=2
        )
        btn_auto_all.pack(fill=tk.X, padx=20, pady=4)

        # Manual snip & recalculate buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(fill=tk.X, padx=20, pady=2)

        btn_snip = tk.Button(
            btn_frame, text="📸 Manual Snip (Recommended)",
            command=self.start_snip, bg="#0a66c2", fg="white",
            font=("Helvetica", 9, "bold"), height=1
        )
        btn_snip.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        btn_calc = tk.Button(
            btn_frame, text="🧩 Recalculate Solution",
            command=self.solve_from_editor, bg="#0288d1", fg="white",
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

        # Draw button
        self.btn_auto_play = tk.Button(
            self.root, text="🚀 Auto-Play on Screen",
            command=self.start_auto_play, bg="#057642", fg="white",
            font=("Helvetica", 11, "bold"), height=2, state=tk.DISABLED
        )
        self.btn_auto_play.pack(fill=tk.X, padx=20, pady=4)

        # Output / log box
        self.txt_result = tk.Text(self.root, height=5, width=62, font=("Consolas", 8))
        self.txt_result.pack(padx=20, pady=3)

    # -----------------------------------------------------------------
    # OCR engine lifecycle
    # -----------------------------------------------------------------
    def _ensure_reader_loaded(self):
        if self.reader is not None:
            return
        import easyocr

        has_cuda = False
        try:
            import torch
            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            has_cuda = False

        try:
            self.reader = easyocr.Reader(["en"], gpu=has_cuda)
            self.device_info = "GPU (CUDA)" if has_cuda else "CPU"
        except Exception:
            self.reader = easyocr.Reader(["en"], gpu=False)
            self.device_info = "CPU (Fallback)"

    def _preload_ocr_engine(self):
        """
        Loads EasyOCR right when the app starts (in the background) instead of
        on the first scan. EasyOCR's one-time model load is the main reason
        the very first solve used to feel slow -- by the time the user clicks
        Fast Solve, the engine is typically already warmed up and ready.
        """
        def _worker():
            try:
                self._ensure_reader_loaded()
                self.root.after(0, lambda: self.lbl_status.config(
                    text=f"Status: Ready [{self.device_info}]. Click 'FAST SOLVE' or 'Manual Snip'.", fg="gray"
                ))
            except Exception as e:
                self.root.after(0, lambda: self.lbl_status.config(
                    text=f"Status: OCR engine failed to load ({e}). It will retry on first scan.", fg="red"
                ))

        threading.Thread(target=_worker, daemon=True).start()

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
        self.root.iconify()
        # Shortened from 400ms: just enough for the window to actually minimize
        # before the screenshot is taken, without adding a noticeable delay.
        self.root.after(150, self._execute_screen_scan)

    def _execute_screen_scan(self):
        def _worker():
            try:
                screenshot = ImageGrab.grab()
                screen_bgr = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
                board_box = auto_detect_board(screen_bgr)

                def _on_scan_finished():
                    self.root.deiconify()
                    if board_box:
                        x, y, w, h = board_box
                        cropped = screenshot.crop((x, y, x + w, y + h))
                        self.lbl_status.config(
                            text=f"Status: Board auto-detected at ({x},{y}, {w}x{h}). Running OCR...", fg="green"
                        )
                        self.run_pipeline(cropped, offset_x=x, offset_y=y)
                    else:
                        self.lbl_status.config(
                            text="Status: Auto-detect couldn't isolate board. Opening manual snip...", fg="orange"
                        )
                        self.root.after(300, self.start_snip)

                self.root.after(0, _on_scan_finished)
            except Exception as e:
                def _on_error():
                    self.root.deiconify()
                    self.lbl_status.config(text=f"Status: Error during screen scan: {e}", fg="red")
                self.root.after(0, _on_error)

        threading.Thread(target=_worker, daemon=True).start()

    def start_snip(self):
        self.root.iconify()
        self.root.after(150, lambda: AreaSelector(self.root, self.process_selected_area))

    def process_selected_area(self, x1: int, y1: int, x2: int, y2: int):
        self.root.deiconify()
        if x2 - x1 < 60 or y2 - y1 < 60:
            self.lbl_status.config(text="Status: Selection too small. Try again.", fg="red")
            return
        screenshot = ImageGrab.grab(bbox=(x1, y1, x2, y2))
        self.lbl_status.config(text="Status: Processing OCR on selected area...", fg="blue")
        self.run_pipeline(screenshot, offset_x=x1, offset_y=y1)

    def run_pipeline(self, pil_img: Image.Image, offset_x: int, offset_y: int):
        threading.Thread(target=self._async_ocr, args=(pil_img, offset_x, offset_y), daemon=True).start()

    def _async_ocr(self, pil_img: Image.Image, offset_x: int, offset_y: int):
        try:
            if self.reader is None:
                self.root.after(0, lambda: self.lbl_status.config(text="Status: Loading OCR engine...", fg="blue"))
                self._ensure_reader_loaded()

            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            h, w, _ = img.shape

            n = self.grid_size_var.get()
            if self.auto_size_var.get():
                detected_n = detect_grid_size(img, min_n=4, max_n=12)
                if detected_n:
                    n = detected_n

            # Precise float cell sizes (avoids pixel drift)
            cell_w = float(w) / n
            cell_h = float(h) / n

            self.last_board_bgr = img  # kept for the "Re-scan Walls" button

            extracted_coords = {}
            for r in range(n):
                for c in range(n):
                    cx = int(offset_x + (c + 0.5) * cell_w)
                    cy = int(offset_y + (r + 0.5) * cell_h)
                    extracted_coords[(r, c)] = (cx, cy)

            # PHASE 1 (speed): OCR the whole board in a single pass
            digits_map = extract_all_digits(img, n, n, self.reader)

            # PHASE 2 (accuracy): re-check, one by one with the more thorough
            # multi-variant method, only the cells that visually look "filled"
            # but were missed by Phase 1. This keeps the speed win (only a
            # handful of suspect cells get re-scanned) while recovering
            # accuracy that a single fast pass can lose.
            nonblank_cells = find_nonblank_cells(img, n, n)
            missing_cells = nonblank_cells - set(digits_map.keys())
            for (r, c) in missing_cells:
                x0, x1 = int(c * cell_w), int((c + 1) * cell_w)
                y0, y1 = int(r * cell_h), int((r + 1) * cell_h)
                crop = img[y0:y1, x0:x1]
                val = extract_cell_digit(crop, self.reader)
                if val > 0:
                    digits_map[(r, c)] = val

            # Auto-detect walls
            walls = detect_walls(img, n, n)

            def _update_ui_with_ocr():
                self.grid_size_var.set(n)
                self._rebuild_grid_editor()
                self.screen_coords = extracted_coords
                self.grid_numbers = dict(digits_map)
                self.walls = walls
                self._redraw_grid_canvas()
                self.solve_from_editor()

            self.root.after(0, _update_ui_with_ocr)
        except Exception as e:
            self.root.after(0, lambda: self.lbl_status.config(text=f"OCR Error: {e}", fg="red"))

    # -----------------------------------------------------------------
    # Solving
    # -----------------------------------------------------------------
    def solve_from_editor(self):
        n = self.grid_size_var.get()
        grid = [[0] * n for _ in range(n)]
        target_nums = {}

        for (r, c), val in self.grid_numbers.items():
            if 0 <= r < n and 0 <= c < n:
                grid[r][c] = val
                target_nums[val] = (r, c)

        if 1 not in target_nums:
            self.lbl_status.config(
                text="Status: Node '1' missing. Click the start cell and type 1, then click Recalculate!", fg="red"
            )
            self.btn_auto_play.config(state=tk.DISABLED)
            return

        max_num = max(target_nums.keys())
        missing_nums = [x for x in range(1, max_num + 1) if x not in target_nums]
        if missing_nums:
            self.lbl_status.config(
                text=f"Status: Missing target number(s): {missing_nums}. Check preview grid!", fg="red"
            )
            self.btn_auto_play.config(state=tk.DISABLED)
            return

        walls = set(self.walls)

        # AVOID FREEZING ON LARGE GRIDS (10x10-12x12): solve_zip can potentially
        # take a few seconds (especially with missing/incorrect walls or
        # numbers). So the search runs on its own thread; the UI stays responsive.
        self.btn_auto_play.config(state=tk.DISABLED)
        self.lbl_status.config(text="Status: Solving...", fg="blue")

        def _worker():
            t_start = time.time()
            path = solve_zip(grid, target_nums, walls)
            solve_time = (time.time() - t_start) * 1000
            self.root.after(0, lambda: self._on_solve_finished(path, target_nums, solve_time))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_solve_finished(self, path, target_nums, solve_time):
        if path:
            self.solution_path = path
            self.lbl_status.config(
                text=f"Status: Solved ({len(path)} steps in {solve_time:.1f} ms) [{self.device_info}]. Ready to Draw!", fg="green"
            )
            self.btn_auto_play.config(state=tk.NORMAL)

            self.txt_result.delete("1.0", tk.END)
            self.txt_result.insert(tk.END, f"Target Checkpoints: {dict(sorted(target_nums.items()))}\n")
            self.txt_result.insert(tk.END, f"Solution Path ({len(path)} steps):\n{path}")
        elif solve_time >= 14500:  # close to the max_seconds limit: likely timed out
            self.lbl_status.config(
                text="Status: Timed out. Likely a missing/incorrect wall or checkpoint number — check the grid & walls.",
                fg="red",
            )
            self.btn_auto_play.config(state=tk.DISABLED)
        else:
            self.lbl_status.config(text="Status: No valid path found. Check/correct numbers in preview.", fg="red")
            self.btn_auto_play.config(state=tk.DISABLED)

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
    def start_auto_play(self):
        if not self.solution_path:
            return
        self.lbl_status.config(text="Status: Drawing starts in 2 seconds... Release mouse!", fg="orange")
        threading.Thread(target=self._play_steps, daemon=True).start()

    def _play_steps(self):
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