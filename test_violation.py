
from vision.violation import Violation
from vision.fine_calculator import FineCalculator


violation1 = Violation(
    "MP04ZF9619",
    "no_helmet",
    "10:30 AM"
)

violation2 = Violation(
    "MP04ZF9619",
    "triple_riding",
    "10:30 AM"
)


violations = [
    violation1,
    violation2
]


calculator = FineCalculator()

total, breakdown = calculator.calculate_fine(
    violations
)

print("E-CHALLAN FINE DETAILS")
print("----------------------")

for violation, fine in breakdown.items():

    print(violation, ":", fine)

print("----------------------")
print("TOTAL FINE: Rs.", total)
