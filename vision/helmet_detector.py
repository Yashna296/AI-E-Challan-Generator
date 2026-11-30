
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download


class HelmetDetector:

    def __init__(self):

        print("Loading helmet detection model...")

        model_path = hf_hub_download(
            repo_id="iam-tsr/yolov8n-helmet-detection",
            filename="best.pt"
        )

        self.model = YOLO(model_path)

        self.class_names = self.model.names
        print("Helmet model classes:", self.class_names)
        print("Helmet detection model loaded successfully!")

    def detect_helmet(self, image):

        results = self.model.predict(
            source=image,
            conf=0.20,
            device="cpu",
            verbose=False
        )

        output = image.copy()

        detections = []

        for result in results:

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])

                confidence = float(box.conf[0])

                label = self.class_names[class_id]

                detections.append({
                    "label": label,
                    "confidence": confidence,
                    "box": (x1, y1, x2, y2)
                })

                color = (
                    (0, 255, 0)
                    if "helmet" in label.lower()
                    and "no" not in label.lower()
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    output,
                    f"{label} {confidence:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        return output, detections
