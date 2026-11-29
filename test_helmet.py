
import cv2

from vision.helmet_detector import HelmetDetector


detector = HelmetDetector()

image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:

    print("Unable to read image.")

else:

    output, detections = detector.detect_helmet(image)

    for detection in detections:

        print(
            detection["label"],
            detection["confidence"]
        )

    cv2.imshow(
        "Helmet Detection",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
