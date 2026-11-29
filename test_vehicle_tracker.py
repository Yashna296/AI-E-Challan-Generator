
import cv2
from vision.vehicle_tracker import VehicleTracker

tracker = VehicleTracker()

video_path = input("Enter traffic video path: ")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Unable to open video.")
    exit()

while True:

    success, frame = cap.read()

    if not success:
        break

    output, vehicles = tracker.track_vehicles(frame)

    print("\nVehicles detected:")

    for vehicle in vehicles:
        print(
            "ID:", vehicle["id"],
            "| Type:", vehicle["type"],
            "| Confidence:", round(vehicle["confidence"], 2)
        )

    cv2.imshow("Vehicle Tracking", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
