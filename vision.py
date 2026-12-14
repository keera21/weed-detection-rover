import cv2
import os
import time
from ultralytics import YOLO

# 1. Setup Folder for Images
if not os.path.exists('collected_weeds'):
    os.makedirs('collected_weeds')

print("Loading AI model...")
model = YOLO('best.pt')

# 2. Setup Camera Connection
phone_ip = "10.21.132.21:8080"
video_url = f"http://{phone_ip}/video"

print(f"Connecting to phone camera at {video_url}...")
cap = cv2.VideoCapture(video_url)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not connect to the phone. Check IP and Wi-Fi.")
    exit()

print("===========================")
print("ROVER VISION ACTIVE (MANUAL DRIVING MODE)")
print(" - Press 'c' to CAPTURE picture WITH AI boxes.")
print(" - Press 'q' to QUIT.")
print("===========================")

frame_counter = 0

while True:
    success, frame = cap.read()
    if not success:
        print("Stream lost.")
        break

    frame_counter += 1
    # Skip frames to prevent lag on your CPU
    if frame_counter % 3 != 0:
        continue 

    # Shrink the video slightly for performance
    frame = cv2.resize(frame, (640, 480))
    
    # Run the AI
    results = model(frame, verbose=False)
    
    # Generate the image with the AI boxes drawn on it
    annotated_frame = results[0].plot()

    # Show it on the laptop screen
    cv2.imshow("Rover Vision", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        break
    elif key == ord('c'):
        # Save the picture WITH the boxes
        timestamp = int(time.time())
        img_name = f"collected_weeds/weed_boxed_{timestamp}.jpg"
        
        cv2.imwrite(img_name, annotated_frame)
        print(f"SNAP! Saved picture {img_name}")

cap.release()
cv2.destroyAllWindows()
