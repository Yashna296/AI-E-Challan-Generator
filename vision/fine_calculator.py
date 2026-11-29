
class FineCalculator:

    def __init__(self):

        self.fine_rates = {
            "no_helmet": 500,
            "triple_riding": 1000,
            "overspeeding": 1000
        }

    def calculate_fine(self, violations):

        total_fine = 0

        fine_breakdown = {}

        for violation in violations:

            violation_type = violation.violation_type

            fine = self.fine_rates.get(
                violation_type,
                0
            )

            fine_breakdown[violation_type] = (
                fine_breakdown.get(violation_type, 0) + fine
            )

            total_fine += fine

        return total_fine, fine_breakdown
