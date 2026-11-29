
from vision.vehicle import Bike
from vision.violation import Violation
from vision.fine_calculator import FineCalculator
from vision.challan import Challan


bike = Bike("MP04ZF9619")

violation1 = Violation(
    "MP04ZF9619",
    "no_helmet",
    "10:30 AM",
    "output/processed_video.mp4"
)

violation2 = Violation(
    "MP04ZF9619",
    "triple_riding",
    "10:30 AM",
    "output/processed_video.mp4"
)

violations = [
    violation1,
    violation2
]

calculator = FineCalculator()

challan = Challan(
    bike,
    violations,
    calculator,
    "output/processed_video.mp4"
)

print(challan.get_challan_details())

challan.generate_pdf()
