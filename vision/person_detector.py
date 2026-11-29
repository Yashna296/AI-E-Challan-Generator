
import cv2
from ultralytics import YOLO


class PersonDetector:

    def __init__(self):

        print("Loading person detection model...")

        self.model = YOLO("yolov8n.pt")

        print("Person detection model loaded!")

    def calculate_overlap(self, person_box, motorcycle_box):

        px1, py1, px2, py2 = person_box
        mx1, my1, mx2, my2 = motorcycle_box

        ix1 = max(px1, mx1)
        iy1 = max(py1, my1)
        ix2 = min(px2, mx2)
        iy2 = min(py2, my2)

        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        person_area = (px2 - px1) * (py2 - py1)

        if person_area <= 0:
            return 0

        return intersection / person_area

    def detect_riders(self, image):

        results = self.model.predict(
            source=image,
            conf=0.35,
            iou=0.50,
            imgsz=640,
            device="cpu",
            classes=[0, 3],
            verbose=False
        )

        output = image.copy()
        persons = []
        motorcycles = []

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                detection = {
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence
                }

                if class_id == 0:
                    persons.append(detection)

                elif class_id == 3:
                    motorcycles.append(detection)

        # Assign each detected person to the motorcycle
        # with the highest qualifying overlap.
        riders_by_bike = [[] for _ in motorcycles]
        used_people = set()

        for person_index, person in enumerate(persons):

            best_bike_index = None
            best_overlap = 0

            for bike_index, motorcycle in enumerate(motorcycles):

                overlap = self.calculate_overlap(
                    person["box"],
                    motorcycle["box"]
                )

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_bike_index = bike_index

            if best_bike_index is not None and best_overlap >= 0.20:

                if person_index not in used_people:

                    riders_by_bike[best_bike_index].append(person)
                    used_people.add(person_index)

        # Prepare individual motorcycle results
        motorcycle_results = []
        final_riders = []

        for bike_index, motorcycle in enumerate(motorcycles):

            bike_riders = riders_by_bike[bike_index]

            motorcycle_results.append({
                "motorcycle": bike_index + 1,
                "box": motorcycle["box"],
                "rider_count": len(bike_riders),
                "triple_riding": len(bike_riders) >= 3,
                "riders": bike_riders
            })

            x1, y1, x2, y2 = motorcycle["box"]

            label = (
                f"Bike {bike_index + 1}: "
                f"{len(bike_riders)} riders"
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            for rider in bike_riders:

                rider["motorcycle"] = bike_index + 1
                final_riders.append(rider)

        # Draw each rider
        for index, rider in enumerate(final_riders):

            x1, y1, x2, y2 = rider["box"]

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"Rider {index + 1}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return output, final_riders, motorcycle_results
