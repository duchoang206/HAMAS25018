#!/bin/bash
echo "Starting System..."

cleanup() {
    echo "Stopping all processes..."
    kill $(jobs -p) 2>/dev/null
    exit 0
}
trap cleanup SIGINT SIGTERM

echo "Starting 6 direct camera streams..."
python3 tools/multi_cam_viewer.py

wait
