import os
import re
import cv2
from collections import defaultdict

from vision.vehicle_tracker import VehicleTracker


class VideoProcessor:

    def __init__(
        self,
        detector=None,
        ocr=None,
        rider_helmet_detector=None,
        speed_limit=60
    ):
        self.detector = detector
        self.ocr = ocr
        self.rider_helmet_detector = rider_helmet_detector

        # km/h; vehicles faster than this are flagged as overspeeding
        self.speed_limit = speed_limit

        self.vehicle_tracker = VehicleTracker()

        self.output_dir = "output"
        os.makedirs(self.output_dir, exist_ok=True)

        self.output_path = os.path.join(
            self.output_dir,
            "processed_video.mp4"
        )

        self.plate_pattern = re.compile(
            r"[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}"
        )

        self.last_summary = {}
        self.last_violation_summary = {}

    def read_plates(self, frame):

        plates = []

        if self.detector is None or self.ocr is None:
            return plates

        for candidate in self.detector.detect_plate(frame):

            plate_text, confidence = self.ocr.read_plate(
                frame,
                candidate
            )

            plate_text = plate_text.strip().upper()

            # Only keep text that looks like a real Indian plate
            if (
                confidence >= 0.30
                and self.plate_pattern.fullmatch(plate_text)
            ):
                plates.append(plate_text)

        return plates

    def process_video(self, video_path, frame_callback=None):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Unable to open video.")

        self.vehicle_tracker.reset()

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            fps = 25

        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Invalid video dimensions.")

        writer = cv2.VideoWriter(
            self.output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise ValueError("Unable to create output video.")

        unique_vehicles = {}
        plate_counts = defaultdict(int)

        # Number of analysed frames each violation was seen in.
        # A violation must appear in at least 2 frames to count,
        # which filters out single-frame false detections.
        no_helmet_frames = 0
        triple_riding_frames = 0
        max_without_helmet = 0

        frame_number = 0
        analysed_frames = 0

        # Run detection ~10 times per second, plates ~2 times per second
        frame_stride = max(1, round(fps / 10))
        plate_every = 5

        categories = [
            "Car",
            "Motorcycle",
            "Bus",
            "Truck"
        ]

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1
                timestamp = frame_number / fps

                if frame_number % frame_stride == 0:

                    analysed_frames += 1

                    # Read plates from the clean frame, before drawing
                    if analysed_frames % plate_every == 0:

                        try:
                            for plate in self.read_plates(frame):
                                plate_counts[plate] += 1

                        except Exception as error:
                            print("Plate detection warning:", error)

                    processed_frame, tracked_vehicles = (
                        self.vehicle_tracker.track_vehicles(
                            frame,
                            timestamp=timestamp
                        )
                    )

                    if processed_frame is not None:
                        frame = processed_frame

                    # Run rider/helmet detection
                    if self.rider_helmet_detector is not None:

                        try:
                            rider_output, motorcycles, rider_results = (
                                self.rider_helmet_detector.detect_rider_helmets(
                                    frame
                                )
                            )

                            if rider_output is not None:
                                frame = rider_output

                            without_helmet = sum(
                                1 for rider in rider_results
                                if rider["status"] == "Without Helmet"
                            )

                            if without_helmet > 0:
                                no_helmet_frames += 1
                                max_without_helmet = max(
                                    max_without_helmet,
                                    without_helmet
                                )

                            if any(
                                bike.get("triple_riding", False)
                                for bike in motorcycles
                            ):
                                triple_riding_frames += 1

                            # Re-draw complete motorcycle boxes
                            # according to helmet detection results
                            frame = (
                                self.vehicle_tracker.draw_violation_boxes(
                                    frame,
                                    tracked_vehicles,
                                    rider_results
                                )
                            )

                        except Exception as error:
                            print(
                                "Helmet detection warning:",
                                error
                            )

                    # Store each unique tracked vehicle
                    for vehicle in tracked_vehicles:

                        track_id = vehicle.get("id")

                        if track_id is None:
                            continue

                        speed = vehicle.get("speed")
                        previous = unique_vehicles.get(track_id, {})
                        max_speed = previous.get("max_speed")

                        if speed is not None:
                            max_speed = max(max_speed or 0, speed)

                        unique_vehicles[track_id] = {
                            "id": track_id,
                            "type": vehicle.get(
                                "type", "Unknown"
                            ),
                            "speed": speed,
                            "max_speed": max_speed
                        }

                # Calculate accumulated unique counts
                counts = defaultdict(int)

                for vehicle in unique_vehicles.values():
                    counts[vehicle["type"]] += 1

                total_count = len(unique_vehicles)

                # Display vehicle count
                cv2.putText(
                    frame,
                    f"Total Vehicles: {total_count}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                y = 70

                for category in categories:

                    cv2.putText(
                        frame,
                        f"{category}: {counts[category]}",
                        (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 0),
                        2
                    )

                    y += 30

                writer.write(frame)

                if frame_callback is not None:
                    frame_callback(
                        frame,
                        frame_number,
                        total_frames
                    )

        finally:
            cap.release()
            writer.release()

        # Final category-wise summary
        final_counts = defaultdict(int)

        for vehicle in unique_vehicles.values():
            final_counts[vehicle["type"]] += 1

        speeds = [
            vehicle["max_speed"]
            for vehicle in unique_vehicles.values()
            if vehicle["max_speed"] is not None
        ]

        top_speed = max(speeds) if speeds else None

        overspeeding_vehicles = [
            vehicle for vehicle in unique_vehicles.values()
            if vehicle["max_speed"] is not None
            and vehicle["max_speed"] > self.speed_limit
        ]

        self.last_summary = {
            "total_vehicles": len(unique_vehicles),
            "cars": final_counts["Car"],
            "motorcycles": final_counts["Motorcycle"],
            "buses": final_counts["Bus"],
            "trucks": final_counts["Truck"],
            "vehicles": list(unique_vehicles.values()),
            "output_video": self.output_path
        }

        self.last_violation_summary = {
            "without_helmet": (
                max_without_helmet if no_helmet_frames >= 2 else 0
            ),
            "triple_riding": triple_riding_frames >= 2,
            "overspeeding": len(overspeeding_vehicles) > 0,
            "overspeeding_count": len(overspeeding_vehicles),
            "top_speed": top_speed,
            "speed_limit": self.speed_limit
        }

        # Plates read only once are often OCR mistakes, so prefer
        # plates seen at least twice when there are any.
        detected_plates = [
            plate for plate, count in plate_counts.items()
            if count >= 2
        ] or list(plate_counts)

        print("\n========== VIDEO SUMMARY ==========")
        print("Total Vehicles:", self.last_summary["total_vehicles"])
        print("Cars:", self.last_summary["cars"])
        print("Motorcycles:", self.last_summary["motorcycles"])
        print("Buses:", self.last_summary["buses"])
        print("Trucks:", self.last_summary["trucks"])
        print("Top Speed:", top_speed, "km/h")
        print("Plates:", sorted(detected_plates))
        print("Output:", self.output_path)
        print("===================================")

        return self.output_path, sorted(detected_plates)
