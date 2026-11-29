
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download


class PlateDetector:

    def __init__(self):

        print("Loading number plate detection model...")

        model_path = hf_hub_download(
            repo_id="Babblu2821/alpr-plate-detector",
            filename="best.pt"
        )

        self.model = YOLO(model_path)

        self.confidence = 0.35

        print("YOLO model loaded successfully!")

    def detect_plate(self, image):

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        candidates = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                candidates.append(
                    (x1, y1, x2, y2, confidence)
                )

        return candidates

    def draw_plates(self, image, candidates):

        output = image.copy()

        for candidate in candidates:

            x1, y1, x2, y2, confidence = candidate

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            label = f"Number Plate: {confidence:.2f}"

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return output
