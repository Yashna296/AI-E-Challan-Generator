
import cv2
import math

points = []
original_frame = None


def mouse_callback(event, x, y, flags, param):

    global points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 2:
            points.append((x, y))
            print("Point selected:", x, y)


def calculate_distance(point1, point2):

    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


video_path = input("Enter CCTV video path: ")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

success, frame = cap.read()
cap.release()

if not success:
    print("Error: Cannot read video frame.")
    exit()

original_frame = frame.copy()

cv2.namedWindow("Road Width Measurement")
cv2.setMouseCallback(
    "Road Width Measurement",
    mouse_callback
)

print("\nROAD WIDTH MEASUREMENT")
print("1. Click the left boundary of one lane.")
print("2. Click the right boundary of the same lane.")
print("3. Press ENTER to calculate.")
print("4. Press R to reset points.")
print("5. Press Q to quit.")

while True:

    display = original_frame.copy()

    for point in points:
        cv2.circle(
            display,
            point,
            7,
            (0, 0, 255),
            -1
        )

    if len(points) == 2:

        cv2.line(
            display,
            points[0],
            points[1],
            (0, 255, 0),
            3
        )

    cv2.imshow("Road Width Measurement", display)

    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()
        print("Points reset.")

    elif key == 13:

        if len(points) == 2:

            width_pixels = calculate_distance(
                points[0],
                points[1]
            )

            print("\nRESULT")
            print("----------------------")
            print(
                "Road lane width:",
                round(width_pixels, 2),
                "pixels"
            )

            print(
                "Selected points:",
                points
            )

            break

        else:
            print("Please select two points first.")

    elif key == ord("q"):
        break

cv2.destroyAllWindows()
