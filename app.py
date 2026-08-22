"""
LinkedIn Zip Auto-Solver (v3.4 - DPI Aware & Pixel-Perfect Calibration)
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
import threading
import tkinter as tk
from tkinter import messagebox
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import pyautogui
from PIL import Image, ImageGrab

# Windows DPI Ölçeklendirme Uyumluluğu (Koordinat Kaymasını Önler)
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


# =====================================================================
# 1. CORE ALGORITHM: HAMILTONIAN PATH BACKTRACKING SOLVER
# =====================================================================
def solve_zip(
    grid: List[List[int]], 
    target_nums: Dict[int, Tuple[int, int]]
) -> Optional[List[Tuple[int, int]]]:
    rows = len(grid)
    cols = len(grid[0])
    total_valid = sum(1 for r in range(rows) for c in range(cols) if grid[r][c] != -1)
    
    if not target_nums or 1 not in target_nums:
        return None

    max_num = max(target_nums.keys())
    
    # 1'den max_num'a kadar tüm ara hedeflerin varlığını doğrula
    for num in range(1, max_num + 1):
        if num not in target_nums:
            return None

    # DÜZELTİLDİ: target_nums (1 numaralı başlangıç hücresinin koordinatı)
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
                if grid[nr][nc] != -1 and not visited[nr][nc]:
                    neighbors.append((nr, nc))
        return neighbors

    def check_pruning(curr_r: int, curr_c: int) -> bool:
        # Degree / Dead-end Kontrolü
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] != -1 and not visited[r][c]:
                    deg = 0
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1:
                            if not visited[nr][nc] or (nr, nc) == (curr_r, curr_c):
                                deg += 1

                    if (r, c) == final_cell:
                        if deg < 1:
                            return False
                    else:
                        if deg < 2:
                            return False

        # BFS ile Ada / Bağlantı Kontrolü
        unvisited_count = total_valid - len(path)
        if unvisited_count > 0:
            queue = [(curr_r, curr_c)]
            seen = {(curr_r, curr_c)}
            reached = 0

            while queue:
                cr, cc = queue.pop()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != -1:
                        if not visited[nr][nc] and (nr, nc) not in seen:
                            seen.add((nr, nc))
                            queue.append((nr, nc))
                            reached += 1

            if reached != unvisited_count:
                return False

        return True

    def backtrack(curr_r: int, curr_c: int, next_target: int, steps: int) -> bool:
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

        # Warnsdorff Sezgiseli
        def move_score(move: Tuple[int, int]) -> int:
            mr, mc = move
            return sum(
                1 for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                if 0 <= mr + dr < rows and 0 <= mc + dc < cols
                and grid[mr + dr][mc + dc] != -1 and not visited[mr + dr][mc + dc]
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
        return path
    return None


# =====================================================================
# 2. AUTOMATIC BOARD LOCATOR & ENHANCED OCR
# =====================================================================
def auto_detect_board(screen_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Ekrandaki kare oyun tahtası konturunu tespit eder."""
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
        # DÜZELTİLDİ: Tek tek int koordinatlar dönülüyor
        return int(best[0]), int(best[1]), int(best[2]), int(best[3])
    except Exception:
        return None


def extract_cell_digit(cell_bgr: np.ndarray, reader) -> int:
    """Kontrast ve güvenilirlik filtreli hücre rakam çıkarımı."""
    try:
        h, w = cell_bgr.shape[:2]
        # Hücre kenarlıklarını dışarıda bırakmak için marj
        margin_h = max(2, int(h * 0.18))
        margin_w = max(2, int(w * 0.18))
        inner = cell_bgr[margin_h:h - margin_h, margin_w:w - margin_w]

        if inner.size == 0:
            return 0

        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        
        # Düz renk / boş hücre kontrolü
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
                        if 1 <= val <= 81:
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
        self.root.title("LinkedIn Zip Auto-Solver v3.4")
        self.root.geometry("560x700")
        self.root.resizable(False, False)

        self.grid_size_var = tk.IntVar(value=6)
        self.speed_var = tk.DoubleVar(value=0.015)
        self.solution_path: Optional[List[Tuple[int, int]]] = None
        self.screen_coords: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.grid_entries: Dict[Tuple[int, int], tk.Entry] = {}
        self.reader = None
        self.device_info = "Not Loaded"

        self._build_ui()

    def _build_ui(self):
        title = tk.Label(
            self.root, text="LinkedIn Zip Auto-Solver", 
            font=("Helvetica", 15, "bold"), fg="#0a66c2"
        )
        title.pack(pady=4)

        # Ayarlar Paneli
        settings_frame = tk.LabelFrame(self.root, text=" Settings ", padx=10, pady=3)
        settings_frame.pack(fill=tk.X, padx=20, pady=2)

        tk.Label(settings_frame, text="Grid Size (N x N):", font=("Helvetica", 9)).grid(row=0, column=0, sticky="w")
        spin_grid = tk.Spinbox(
            settings_frame, from_=4, to=9, width=5, 
            textvariable=self.grid_size_var, font=("Helvetica", 9, "bold"),
            command=self._rebuild_grid_editor
        )
        spin_grid.grid(row=0, column=1, padx=6)

        tk.Label(settings_frame, text="Draw Speed (sec/step):", font=("Helvetica", 9)).grid(row=0, column=2, sticky="w", padx=(10, 0))
        spin_speed = tk.Spinbox(
            settings_frame, from_=0.005, to=0.1, increment=0.005, width=6, 
            textvariable=self.speed_var, font=("Helvetica", 9)
        )
        spin_speed.grid(row=0, column=3, padx=6)

        # 1-Click Otomatik Algılama Butonu
        btn_auto_all = tk.Button(
            self.root, text="⚡ 1-Click Auto-Detect & Solve Full Screen", 
            command=self.start_auto_detect_pipeline, bg="#ff8c00", fg="white", 
            font=("Helvetica", 11, "bold"), height=2
        )
        btn_auto_all.pack(fill=tk.X, padx=20, pady=4)

        # Manuel Kırpma & Yeniden Hesaplama Butonları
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

        # Grid Editörü
        self.editor_frame = tk.LabelFrame(
            self.root, text=" Grid Preview (Edit/Correct Numbers Below) ", padx=5, pady=5
        )
        self.editor_frame.pack(fill=tk.BOTH, padx=20, pady=3)
        self._rebuild_grid_editor()

        # Durum Etiketi
        self.lbl_status = tk.Label(
            self.root, text="Status: Ready. Click 'Manual Snip' or '1-Click Auto-Detect'.", 
            fg="gray", font=("Helvetica", 9), wraplength=500
        )
        self.lbl_status.pack(pady=3)

        # Çizim Butonu
        self.btn_auto_play = tk.Button(
            self.root, text="🚀 Auto-Play on Screen", 
            command=self.start_auto_play, bg="#057642", fg="white", 
            font=("Helvetica", 11, "bold"), height=2, state=tk.DISABLED
        )
        self.btn_auto_play.pack(fill=tk.X, padx=20, pady=4)

        # Çıktı / Log Kutusu
        self.txt_result = tk.Text(self.root, height=5, width=62, font=("Consolas", 8))
        self.txt_result.pack(padx=20, pady=3)

    def _rebuild_grid_editor(self):
        for widget in self.editor_frame.winfo_children():
            widget.destroy()

        self.grid_entries.clear()
        n = self.grid_size_var.get()

        for r in range(n):
            for c in range(n):
                e = tk.Entry(self.editor_frame, width=3, font=("Helvetica", 11, "bold"), justify="center")
                e.grid(row=r, column=c, padx=2, pady=2)
                self.grid_entries[(r, c)] = e

    def start_auto_detect_pipeline(self):
        self.lbl_status.config(text="Status: Scanning screen for game board...", fg="blue")
        self.root.iconify()
        self.root.after(400, self._execute_screen_scan)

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
                        self.root.after(500, self.start_snip)

                self.root.after(0, _on_scan_finished)
            except Exception as e:
                def _on_error():
                    self.root.deiconify()
                    self.lbl_status.config(text=f"Status: Error during screen scan: {e}", fg="red")
                self.root.after(0, _on_error)

        threading.Thread(target=_worker, daemon=True).start()

    def start_snip(self):
        self.root.iconify()
        self.root.after(300, lambda: AreaSelector(self.root, self.process_selected_area))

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
                self.root.after(0, lambda: self.lbl_status.config(text="Status: Loading EasyOCR engine...", fg="blue"))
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

            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            h, w, _ = img.shape
            n = self.grid_size_var.get()
            
            # Hassas float hücre boyutları (Piksel kaymasını sıfırlar)
            cell_w = float(w) / n
            cell_h = float(h) / n

            extracted_coords = {}
            extracted_digits = {}

            for r in range(n):
                for c in range(n):
                    # Hücrenin tam merkez pikseli
                    cx = int(offset_x + (c + 0.5) * cell_w)
                    cy = int(offset_y + (r + 0.5) * cell_h)
                    extracted_coords[(r, c)] = (cx, cy)

                    x_start = int(c * cell_w)
                    x_end = int((c + 1) * cell_w)
                    y_start = int(r * cell_h)
                    y_end = int((r + 1) * cell_h)

                    cell_crop = img[y_start:y_end, x_start:x_end]
                    digit = extract_cell_digit(cell_crop, self.reader)
                    extracted_digits[(r, c)] = digit

            def _update_ui_with_ocr():
                self.screen_coords = extracted_coords
                for (r, c), digit in extracted_digits.items():
                    entry = self.grid_entries.get((r, c))
                    if entry:
                        entry.delete(0, tk.END)
                        if digit > 0:
                            entry.insert(0, str(digit))
                self.solve_from_editor()

            self.root.after(0, _update_ui_with_ocr)
        except Exception as e:
            self.root.after(0, lambda: self.lbl_status.config(text=f"OCR Error: {e}", fg="red"))

    def solve_from_editor(self):
        n = self.grid_size_var.get()
        grid = [[0] * n for _ in range(n)]
        target_nums = {}

        for (r, c), entry in self.grid_entries.items():
            val_str = entry.get().strip()
            if val_str.isdigit():
                val = int(val_str)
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

        t_start = time.time()
        path = solve_zip(grid, target_nums)
        solve_time = (time.time() - t_start) * 1000

        if path:
            self.solution_path = path
            self.lbl_status.config(
                text=f"Status: Solved ({len(path)} steps in {solve_time:.1f} ms) [{self.device_info}]. Ready to Draw!", fg="green"
            )
            self.btn_auto_play.config(state=tk.NORMAL)

            self.txt_result.delete("1.0", tk.END)
            self.txt_result.insert(tk.END, f"Target Checkpoints: {dict(sorted(target_nums.items()))}\n")
            self.txt_result.insert(tk.END, f"Solution Path ({len(path)} steps):\n{path}")
        else:
            self.lbl_status.config(text="Status: No valid path found. Check/correct numbers in preview.", fg="red")
            self.btn_auto_play.config(state=tk.DISABLED)

    def start_auto_play(self):
        if not self.solution_path:
            return
        self.lbl_status.config(text="Status: Drawing starts in 2 seconds... Release mouse!", fg="orange")
        threading.Thread(target=self._play_steps, daemon=True).start()

    def _play_steps(self):
        time.sleep(2)
        speed = self.speed_var.get()
        start_r, start_c = self.solution_path[0]
        start_x, start_y = self.screen_coords.get((start_r, start_c), (0, 0))

        if start_x == 0 and start_y == 0:
            self.root.after(0, lambda: self.lbl_status.config(
                text="Status: Coordinates missing. Please run Auto-Detect or Snip!", fg="red"
            ))
            return

        pyautogui.moveTo(start_x, start_y)
        pyautogui.mouseDown()

        for r, c in self.solution_path[1:]:
            nx, ny = self.screen_coords[(r, c)]
            pyautogui.moveTo(nx, ny, duration=speed)

        pyautogui.mouseUp()
        self.root.after(0, lambda: self.lbl_status.config(
            text="Status: Auto-draw completed successfully!", fg="green"
        ))


if __name__ == "__main__":
    root = tk.Tk()
    app = ZipApp(root)
    root.mainloop()