
import cv2
import easyocr
import re


class OCRReader:

    def __init__(self):

        print("Loading OCR model...")

        self.reader = easyocr.Reader(
            ['en'],
            gpu=False
        )

        print("OCR model loaded successfully!")

    def read_plate(self, image, box):

        x1, y1, x2, y2, detection_confidence = box

        height, width = image.shape[:2]

        padding = 8

        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)

        plate = image[y1:y2, x1:x2]

        if plate.size == 0:
            return "", 0.0

        gray = cv2.cvtColor(
            plate,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.bilateralFilter(
            gray,
            11,
            17,
            17
        )

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        enlarged = cv2.resize(
            enhanced,
            None,
            fx=3,
            fy=3,
            interpolation=cv2.INTER_CUBIC
        )

        results = self.reader.readtext(
            enlarged,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        if not results:
            return "", 0.0

        results.sort(
            key=lambda item: sum(
                point[0] for point in item[0]
            ) / 4
        )

        plate_text = "".join(
            result[1] for result in results
        )

        plate_text = re.sub(
            r'[^A-Z0-9]',
            '',
            plate_text.upper()
        )

        if not plate_text:
            return "", 0.0

        pattern = r'[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}'

        match = re.search(pattern, plate_text)

        if match:
            plate_text = match.group()

        confidence = sum(
            result[2] for result in results
        ) / len(results)

        return plate_text, confidence
