#!/bin/bash
echo "========================================================"
echo "  LinkedIn Zip Auto-Solver - Initializing Environment"
echo "========================================================"
echo "[1/2] Checking and installing dependencies..."
pip3 install -r requirements.txt
echo ""
echo "[2/2] Launching application..."
python3 app.py