# LinkedIn Zip Auto-Solver

An automated computer vision solver and desktop bot for LinkedIn's daily logic puzzle game Zip.

This project was developed with the assistance of AI to provide an end-to-end automation tool that scans the screen, extracts checkpoints via OCR, calculates the complete Hamiltonian path in milliseconds, and automatically draws the solution.

> **Disclaimer:** This tool interacts with LinkedIn's website through screen automation. Using bots/automation may violate LinkedIn's Terms of Service. Use at your own risk, for educational purposes.

---

## Features

- **AI-Assisted Architecture**: Built and optimized with modern AI-driven computer vision and pathfinding algorithms.
- **1-Click Full Automation**: Automatically detects the game board on your screen, crops the grid, performs OCR, and solves the puzzle in one click.
- **Manual Snip Tool**: Built-in semi-transparent screen snipper to manually select the puzzle grid with pixel-perfect precision.
- **Interactive Grid Preview & Manual Node Correction**:
  - Directly edit, add, or correct any cell numbers on the visual grid preview in case of OCR misreads.
  - Recalculate solutions instantly with the Recalculate Solution button without re-scanning.
  - Real-time validation checks for missing checkpoints (ensuring contiguous numbers from 1 to K).
- **High-Performance Solver**:
  - Solves grids from 4x4 up to 9x9 (up to 81 cells) in milliseconds.
  - Employs Warnsdorff's heuristic, dead-end degree pruning, and BFS island connectivity checks to eliminate invalid paths instantly.
- **Dynamic GPU / CPU Acceleration**:
  - Automatically utilizes NVIDIA GPU (CUDA) for instant OCR processing, if a CUDA-enabled PyTorch is installed.
  - Seamlessly falls back to CPU on computers without dedicated GPUs.
- **Pixel-Perfect Windows DPI Calibration**: Native DPI awareness eliminating click misalignment and coordinate shifts.
- **Automated Mouse Trajectory**: Automatically executes smooth drag-and-drop actions on screen via PyAutoGUI.
- **Fail-Safe Mechanism**: Move your mouse cursor to any corner of the screen to abort drawing immediately.

---

## Requirements

- Python 3.9+
- Windows, macOS, or Linux (DPI calibration is Windows-specific; other features work cross-platform)
- On Linux, install Tkinter separately if it's not already present:
  ```bash
  sudo apt-get install python3-tk
  ```

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/Armitorenk/linkedin-zip-solver.git
cd linkedin-zip-solver
```

### 2. (Recommended) Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note on GPU acceleration:** `pip install` gives you a CPU-only build of PyTorch by default. If you have an NVIDIA GPU and want CUDA-accelerated OCR, install a CUDA-enabled PyTorch build first by following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/), *before* running `pip install -r requirements.txt`.

---

## Usage

### Windows
Double-click `run.bat`, or from a terminal:
```bash
run.bat
```

### macOS / Linux
```bash
chmod +x run.sh
./run.sh
```

Or run directly with Python:
```bash
python app.py
```

### Steps
1. Open the LinkedIn Zip puzzle in your browser.
2. Launch the app.
3. Click **⚡ 1-Click Auto-Detect & Solve Full Screen**, or use **📸 Manual Snip** to select the grid yourself.
4. Correct any misread numbers directly in the grid preview, then click **🧩 Recalculate Solution** if needed.
5. Click **🚀 Auto-Play on Screen** to let the bot draw the solution automatically.
6. Move your mouse to any screen corner at any time to abort drawing (fail-safe).

---

## License

This project is provided as-is for educational purposes.