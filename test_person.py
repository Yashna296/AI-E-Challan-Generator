
import cv2

from vision.person_detector import PersonDetector


detector = PersonDetector()

image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:

    print("Unable to read image.")

else:

    output, riders, motorcycles = detector.detect_riders(image)

    print("Motorcycles detected:", len(motorcycles))

    print("Riders detected:", len(riders))

    if len(riders) > 2:
        print("Triple riding detected!")

    else:
        print("Triple riding not detected.")

    cv2.imshow(
        "Motorcycle Rider Detection",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

