
import cv2
import time
import math
from ultralytics import YOLO


class VehicleTracker:

    def __init__(self, lane_width_pixels=None):

        print("Loading vehicle tracking model...")

        self.model = YOLO("yolov8n.pt")

        self.vehicle_classes = {
            2: "Car",
            3: "Motorcycle",
            5: "Bus",
            7: "Truck"
        }

        self.lane_width_meters = 3.5
        self.lane_width_pixels = lane_width_pixels

        self.vehicle_positions = {}
        self.vehicle_speeds = {}

        self.stable_tracks = {}
        self.next_stable_id = 1
        self.max_track_age = 40
        self.frame_number = 0
        self.matched_this_frame = set()

        print("Vehicle tracking model loaded!")

    def reset(self):

        self.vehicle_positions.clear()
        self.vehicle_speeds.clear()
        self.stable_tracks.clear()

        self.next_stable_id = 1
        self.frame_number = 0
        self.matched_this_frame.clear()

        if hasattr(self.model, "predictor"):
            self.model.predictor = None

        print("Vehicle tracker reset!")

    def get_vehicle_center(self, box):

        x1, y1, x2, y2 = box

        return (
            (x1 + x2) // 2,
            (y1 + y2) // 2
        )

    def calculate_distance(self, p1, p2):

        return math.sqrt(
            (p2[0] - p1[0]) ** 2 +
            (p2[1] - p1[1]) ** 2
        )

    def calculate_iou(self, box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        area1 = (
            max(0, box1[2] - box1[0]) *
            max(0, box1[3] - box1[1])
        )

        area2 = (
            max(0, box2[2] - box2[0]) *
            max(0, box2[3] - box2[1])
        )

        union = area1 + area2 - intersection

        if union <= 0:
            return 0

        return intersection / union

    def calculate_vehicle_speed(
        self, track_id, current_position, current_time
    ):

        if track_id is None:
            return None

        previous = self.vehicle_positions.get(track_id)

        self.vehicle_positions[track_id] = (
            current_position,
            current_time
        )

        if previous is None:
            return None

        previous_position, previous_time = previous

        elapsed_time = current_time - previous_time

        if elapsed_time <= 0:
            return None

        pixel_distance = self.calculate_distance(
            previous_position,
            current_position
        )

        if not self.lane_width_pixels:
            return None

        meters_per_pixel = (
            self.lane_width_meters / self.lane_width_pixels
        )

        distance_meters = pixel_distance * meters_per_pixel

        speed = (distance_meters / elapsed_time) * 3.6

        old_speed = self.vehicle_speeds.get(track_id)

        if old_speed is not None:
            speed = 0.7 * old_speed + 0.3 * speed

        self.vehicle_speeds[track_id] = speed

        return round(speed, 2)

    def get_stable_id(
        self, box, vehicle_type, tracker_id, frame_number
    ):

        center = self.get_vehicle_center(box)

        best_match = None
        best_score = -float("inf")

        # First try the original ByteTrack ID
        if tracker_id is not None:

            for stable_id, track in self.stable_tracks.items():

                age = frame_number - track["last_frame"]

                if (
                    track["tracker_id"] == tracker_id
                    and track["type"] == vehicle_type
                    and 0 <= age <= self.max_track_age
                    and stable_id not in self.matched_this_frame
                ):
                    best_match = stable_id
                    break

        # If tracker ID changed, compare position and overlap
        if best_match is None:

            for stable_id, track in self.stable_tracks.items():

                if stable_id in self.matched_this_frame:
                    continue

                age = frame_number - track["last_frame"]

                if age < 0 or age > self.max_track_age:
                    continue

                if track["type"] != vehicle_type:
                    continue

                old_box = track["box"]
                old_center = track["center"]

                distance = self.calculate_distance(
                    center, old_center
                )

                iou = self.calculate_iou(box, old_box)

                old_width = max(1, old_box[2] - old_box[0])
                old_height = max(1, old_box[3] - old_box[1])

                diagonal = math.sqrt(
                    old_width ** 2 + old_height ** 2
                )

                distance_limit = max(40, diagonal * 0.8)

                if iou > 0.10 or distance < distance_limit:

                    score = (
                        iou * 2
                        - distance / distance_limit
                        - age * 0.002
                    )

                    if score > best_score:
                        best_score = score
                        best_match = stable_id

        # Create a new ID if no match was found
        if best_match is None:

            best_match = self.next_stable_id
            self.next_stable_id += 1

            self.stable_tracks[best_match] = {
                "tracker_id": tracker_id,
                "type": vehicle_type,
                "box": box,
                "center": center,
                "last_frame": frame_number
            }

        else:

            track = self.stable_tracks[best_match]

            track["tracker_id"] = tracker_id
            track["type"] = vehicle_type
            track["box"] = box
            track["center"] = center
            track["last_frame"] = frame_number

        self.matched_this_frame.add(best_match)

        return best_match

    def track_vehicles(self, frame, timestamp=None):

        if timestamp is None:
            timestamp = time.time()

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.20,
            iou=0.50,
            imgsz=960,
            max_det=150,
            classes=[2, 3, 5, 7],
            device="cpu",
            verbose=False
        )

        output = frame.copy()
        tracked_vehicles = []

        self.frame_number += 1
        frame_number = self.frame_number

        self.matched_this_frame.clear()

        for result in results:

            if result.boxes is None:
                continue

            for detection in result.boxes:

                class_id = int(detection.cls[0].item())

                if class_id not in self.vehicle_classes:
                    continue

                x1, y1, x2, y2 = map(
                    int, detection.xyxy[0].tolist()
                )

                confidence = float(detection.conf[0].item())

                tracker_id = None

                if detection.id is not None:
                    tracker_id = int(detection.id[0].item())

                vehicle_type = self.vehicle_classes[class_id]

                vehicle_box = (x1, y1, x2, y2)

                stable_id = self.get_stable_id(
                    vehicle_box,
                    vehicle_type,
                    tracker_id,
                    frame_number
                )

                position = self.get_vehicle_center(vehicle_box)

                speed = self.calculate_vehicle_speed(
                    stable_id,
                    position,
                    timestamp
                )

                tracked_vehicles.append({
                    "id": stable_id,
                    "tracker_id": tracker_id,
                    "type": vehicle_type,
                    "confidence": confidence,
                    "box": vehicle_box,
                    "position": position,
                    "speed": speed
                })

                label = f"{vehicle_type} ID:{stable_id}"

                if speed is not None:
                    label += f" {speed} km/h"

                # Green by default; violation colouring is applied later
                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    output,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

        # Remove expired tracks
        expired_ids = []

        for stable_id, track in self.stable_tracks.items():

            if frame_number - track["last_frame"] > self.max_track_age:
                expired_ids.append(stable_id)

        for stable_id in expired_ids:

            del self.stable_tracks[stable_id]
            self.vehicle_positions.pop(stable_id, None)
            self.vehicle_speeds.pop(stable_id, None)

        return output, tracked_vehicles

    def draw_violation_boxes(
        self, frame, vehicles, rider_results
    ):

        """
        Re-draw motorcycle boxes based on rider helmet results.
        Green = no detected violation.
        Red = without helmet.
        Orange = uncertain result.
        """

        for vehicle in vehicles:

            if vehicle["type"] != "Motorcycle":
                continue

            x1, y1, x2, y2 = vehicle["box"]

            color = (0, 255, 0)
            status_label = "OK"

            for rider in rider_results:

                rx1, ry1, rx2, ry2 = rider["box"]

                rider_center_x = (rx1 + rx2) // 2
                rider_center_y = (ry1 + ry2) // 2

                # Associate rider with bike if its centre is
                # inside the bike box or close to its upper area.
                inside = (
                    x1 <= rider_center_x <= x2
                    and y1 - (y2 - y1) * 0.6
                    <= rider_center_y <= y2
                )

                if not inside:
                    continue

                if rider["status"] == "Without Helmet":
                    color = (0, 0, 255)
                    status_label = "NO HELMET"

                elif rider["status"] == "Uncertain":
                    if color != (0, 0, 255):
                        color = (0, 165, 255)
                        status_label = "CHECK"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            label = (
                f"Bike ID:{vehicle['id']} - {status_label}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        return frame
