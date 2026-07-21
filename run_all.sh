#!/bin/bash

# Di chuyển thư mục làm việc về nơi chứa script này
cd "$(dirname "$0")"

echo "==========================================="
echo "Khởi động RTC Vision System"
echo "==========================================="

echo "1. Đang khởi động C++ Vision Server (WebSocket: 2112)..."
./Yolo-Detector-CPP/build/main_vision_server &
VISION_PID=$!

echo "2. Đang khởi động Python Web Dashboard (Web: 5000)..."
python3 tools/web_dashboard.py &
WEB_PID=$!

echo ""
echo "Tất cả Server đã được khởi động ngầm!"
echo "👉 Giao diện Web: http://192.168.53.32:5000"
echo "👉 WebSocket (API): ws://192.168.53.32:2112"
echo ""
echo "LƯU Ý: Không tắt cửa sổ này. Để dừng toàn bộ hệ thống, hãy nhấn Ctrl+C tại đây."

# Đợi tín hiệu tắt (Ctrl+C) để kill cả 2 tiến trình
trap "echo 'Đang tắt toàn bộ server...'; kill $VISION_PID $WEB_PID; exit" SIGINT SIGTERM

wait
