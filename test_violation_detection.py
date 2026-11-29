
from vision.rider_helmet_detector import RiderHelmetDetector


detector = RiderHelmetDetector()

image_path = input("Enter traffic image path: ")

import cv2

image = cv2.imread(image_path)

if image is None:

    print("Unable to read image.")

else:

    output, motorcycles, results = (
        detector.detect_rider_helmets(image)
    )

    rider_count = len(results)

    no_helmet_count = sum(
        1 for result in results
        if result["status"] == "Without Helmet"
    )

    uncertain_count = sum(
        1 for result in results
        if result["status"] == "Uncertain"
    )

    print("\n===== TRAFFIC VIOLATION REPORT =====")

    print("Motorcycles detected:", len(motorcycles))
    print("Riders detected:", rider_count)

    print(
        "Triple riding:",
        "YES" if rider_count > 2 else "NO"
    )

    print("Riders without helmet:", no_helmet_count)
    print("Uncertain helmet results:", uncertain_count)

    print("\nIndividual Rider Results:")

    for result in results:

        print(
            "Rider",
            result["rider"],
            ":",
            result["status"]
        )

    print("====================================")

    cv2.imshow(
        "Automatic Violation Detection",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
