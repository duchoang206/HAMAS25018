import cv2
import os

url = "rtsp://admin:rtctech!@192.168.53.66:554/Streaming/Channels/101"
os.makedirs("dataTest/imageTest/Cam1", exist_ok=True)
print("Connecting to RTSP...")
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
ret, frame = cap.read()
if ret:
    cv2.imwrite("dataTest/imageTest/Cam1/img.png", frame)
    print("Saved img.png successfully!")
else:
    print("Failed to grab frame.")
cap.release()
