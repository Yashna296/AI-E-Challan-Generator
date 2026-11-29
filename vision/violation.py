
class Violation:

    def __init__(
        self,
        registration_number,
        violation_type,
        detection_time,
        evidence=None
    ):

        self.registration_number = registration_number
        self.violation_type = violation_type
        self.detection_time = detection_time
        self.evidence = evidence

    def get_violation_details(self):

        return {
            "registration_number": self.registration_number,
            "violation_type": self.violation_type,
            "detection_time": self.detection_time,
            "evidence": self.evidence
        }

    def display_violation(self):

        return (
            f"Registration Number: {self.registration_number}\n"
            f"Violation: {self.violation_type}\n"
            f"Detection Time: {self.detection_time}"
        )
