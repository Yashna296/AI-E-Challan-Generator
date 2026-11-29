
import cv2

from vision.person_detector import PersonDetector
from vision.helmet_detector import HelmetDetector


class RiderHelmetDetector:

    def __init__(self):

        print("Initializing rider helmet detection...")

        self.person_detector = PersonDetector()
        self.helmet_detector = HelmetDetector()

        print("Combined detector ready!")

    def detect_rider_helmets(self, image):

        output, riders, motorcycle_results = (
            self.person_detector.detect_riders(image)
        )

        results = []

        height, width = image.shape[:2]

        for index, rider in enumerate(riders):

            x1, y1, x2, y2 = rider["box"]

            person_height = y2 - y1

            # Extract upper 40% of person as head region
            head_y2 = min(
                height,
                y1 + max(1, int(person_height * 0.40))
            )

            head_x1 = max(0, x1)
            head_x2 = min(width, x2)

            head_crop = image[
                max(0, y1):head_y2,
                head_x1:head_x2
            ]

            status = "Uncertain"
            confidence = 0.0

            if head_crop.size > 0:

                _, detections = (
                    self.helmet_detector.detect_helmet(
                        head_crop
                    )
                )

                if detections:

                    best_detection = max(
                        detections,
                        key=lambda item: item["confidence"]
                    )

                    label = best_detection["label"].lower()
                    confidence = best_detection["confidence"]

                    if "without" in label:
                        status = "Without Helmet"

                    elif "with" in label:
                        status = "With Helmet"

            motorcycle_id = rider.get("motorcycle")

            result = {
                "rider": index + 1,
                "motorcycle": motorcycle_id,
                "status": status,
                "confidence": confidence,
                "box": rider["box"]
            }

            results.append(result)

            color = (
                (0, 0, 255)
                if status == "Without Helmet"
                else (0, 255, 0)
                if status == "With Helmet"
                else (0, 165, 255)
            )

            cv2.putText(
                output,
                f"Rider {index + 1}: {status}",
                (x1, max(y1 - 25, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        # Calculate helmet violations per motorcycle
        for motorcycle in motorcycle_results:

            bike_id = motorcycle["motorcycle"]

            bike_riders = [
                rider for rider in results
                if rider["motorcycle"] == bike_id
            ]

            motorcycle["no_helmet_count"] = sum(
                1 for rider in bike_riders
                if rider["status"] == "Without Helmet"
            )

            motorcycle["triple_riding"] = (
                motorcycle["rider_count"] >= 3
            )

        return output, motorcycle_results, results
