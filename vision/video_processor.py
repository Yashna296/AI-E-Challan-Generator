
import os
import cv2
from collections import defaultdict

from vision.vehicle_tracker import VehicleTracker


class VideoProcessor:

    def __init__(
        self,
        detector=None,
        ocr=None,
        rider_helmet_detector=None
    ):
        self.detector = detector
        self.ocr = ocr
        self.rider_helmet_detector = rider_helmet_detector

        self.vehicle_tracker = VehicleTracker()

        self.output_dir = "output"
        os.makedirs(self.output_dir, exist_ok=True)

        self.output_path = os.path.join(
            self.output_dir,
            "processed_video.mp4"
        )

        self.last_summary = {}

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
        detected_plates = set()

        frame_number = 0
        frame_stride = max(1, round(fps / 10))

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

                    processed_frame, tracked_vehicles = (
                        self.vehicle_tracker.track_vehicles(
                            frame,
                            timestamp=timestamp
                        )
                    )

                    if processed_frame is not None:
                        frame = processed_frame

                    # Run rider/helmet detection
                    rider_results = []

                    if self.rider_helmet_detector is not None:

                        try:
                            rider_output, motorcycles, rider_results = (
                                self.rider_helmet_detector.detect_rider_helmets(
                                    frame
                                )
                            )

                            if rider_output is not None:
                                frame = rider_output

                            # Re-draw complete motorcycle boxes
                            # according to helmet detection results
                            if hasattr(
                                self.vehicle_tracker,
                                "draw_violation_boxes"
                            ):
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

                        unique_vehicles[track_id] = {
                            "id": track_id,
                            "type": vehicle.get(
                                "type", "Unknown"
                            ),
                            "speed": vehicle.get("speed")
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

        self.last_summary = {
            "total_vehicles": len(unique_vehicles),
            "cars": final_counts["Car"],
            "motorcycles": final_counts["Motorcycle"],
            "buses": final_counts["Bus"],
            "trucks": final_counts["Truck"],
            "vehicles": list(unique_vehicles.values()),
            "output_video": self.output_path
        }

        print("\n========== VIDEO SUMMARY ==========")
        print("Total Vehicles:", self.last_summary["total_vehicles"])
        print("Cars:", self.last_summary["cars"])
        print("Motorcycles:", self.last_summary["motorcycles"])
        print("Buses:", self.last_summary["buses"])
        print("Trucks:", self.last_summary["trucks"])
        print("Output:", self.output_path)
        print("===================================")

        # Keep main.py compatible
        return self.output_path, sorted(detected_plates)
