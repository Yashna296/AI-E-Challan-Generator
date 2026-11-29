
from vision.ocr_reader import OCRReader
from vision.platedetect import PlateDetector


class EChallanApp:

    def __init__(self, root):

        self.root = root

        self.root.title("E-Challan Ticket Generator")
        self.root.geometry("1000x750")
        self.root.configure(bg="#101827")

        self.detector = PlateDetector()
        self.ocr = OCRReader()

        self.image_path = None
        self.photo = None

        self.create_interface()
