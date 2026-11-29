
import cv2
from vision.vehicle_tracker import VehicleTracker

video_path = input("Enter CCTV video path: ")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Unable to open video.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    print("Unable to read video FPS.")
    cap.release()
    exit()

success, first_frame = cap.read()

if not success:
    print("Unable to read video.")
    cap.release()
    exit()

# Select two points across one lane's width
points = []

def select_points(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
        points.append((x, y))
        print("Selected point:", (x, y))


cv2.namedWindow("Road Calibration")
cv2.setMouseCallback("Road Calibration", select_points)

print("\nCALIBRATION")
print("Click two points across the same lane width.")
print("Choose points on the lane boundaries.")
print("Press ENTER after selecting both points.")

while True:

    calibration_frame = first_frame.copy()

    for point in points:
        cv2.circle(
            calibration_frame,
            point,
            7,
            (0, 0, 255),
            -1
        )

    if len(points) == 2:
        cv2.line(
            calibration_frame,
            points[0],
            points[1],
            (0, 255, 0),
            2
        )

    cv2.imshow("Road Calibration", calibration_frame)

    key = cv2.waitKey(20) & 0xFF

    if key == 13 and len(points) == 2:
        break

    if key == ord("q"):
        cap.release()
        cv2.destroyAllWindows()
        exit()

cv2.destroyWindow("Road Calibration")

pixel_width = (
    (points[1][0] - points[0][0]) ** 2 +
    (points[1][1] - points[0][1]) ** 2
) ** 0.5

print("Measured lane width:", round(pixel_width, 2), "pixels")

# Assumes the measured lane is actually 3.5 metres wide
tracker = VehicleTracker(lane_width_pixels=pixel_width)

frame_number = 1

while True:

    success, frame = cap.read()

    if not success:
        break

    # Use video time, not computer processing time
    video_timestamp = frame_number / fps

    output, vehicles = tracker.track_vehicles(
        frame,
        timestamp=video_timestamp
    )

    print("\nVehicles detected:")

    for vehicle in vehicles:

        print(
            "ID:", vehicle["id"],
            "| Type:", vehicle["type"],
            "| Speed:", vehicle["speed"], "km/h"
        )

    cv2.imshow("Vehicle Speed Detection", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_number += 1

cap.release()
cv2.destroyAllWindows()
