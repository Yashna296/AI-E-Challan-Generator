
import cv2

from vision.rider_helmet_detector import RiderHelmetDetector


detector = RiderHelmetDetector()

image_path = input("Enter image path: ")

image = cv2.imread(image_path)

if image is None:

    print("Unable to read image.")

else:

    output, motorcycles, results = (
        detector.detect_rider_helmets(image)
    )

    without_helmet = sum(
        1 for result in results
        if result["status"] == "Without Helmet"
    )

    with_helmet = sum(
        1 for result in results
        if result["status"] == "With Helmet"
    )

    uncertain = sum(
        1 for result in results
        if result["status"] == "Uncertain"
    )

    print("\n----- HELMET DETECTION REPORT -----")

    print("Motorcycles:", len(motorcycles))
    print("Riders:", len(results))
    print("With Helmet:", with_helmet)
    print("Without Helmet:", without_helmet)
    print("Uncertain:", uncertain)

    for result in results:

        print(
            f"Rider {result['rider']}: "
            f"{result['status']} "
            f"({result['confidence']:.2f})"
        )

    print("----------------------------------")

    cv2.imshow(
        "Rider Helmet Detection",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()