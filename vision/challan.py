
from datetime import datetime
import os

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet


class Challan:

    def __init__(
        self,
        vehicle,
        violations,
        fine_calculator,
        evidence_path=None
    ):

        self.vehicle = vehicle
        self.violations = violations
        self.fine_calculator = fine_calculator
        self.evidence_path = evidence_path

        self.challan_id = (
            "ECH" + datetime.now().strftime("%Y%m%d%H%M%S")
        )

        self.date_time = datetime.now()

        self.total_fine, self.breakdown = (
            self.fine_calculator.calculate_fine(
                self.violations
            )
        )

    def get_challan_details(self):

        return {
            "challan_id": self.challan_id,
            "registration_number": self.vehicle.get_registration_number(),
            "vehicle_type": self.vehicle.get_vehicle_type(),
            "date_time": self.date_time.strftime("%d-%m-%Y %H:%M:%S"),
            "violations": self.breakdown,
            "total_fine": self.total_fine,
            "evidence": self.evidence_path
        }

    def generate_pdf(self):

        os.makedirs("challans", exist_ok=True)

        filename = (
            f"challans/{self.challan_id}.pdf"
        )

        document = SimpleDocTemplate(
            filename,
            pagesize=A4
        )

        styles = getSampleStyleSheet()

        content = []

        content.append(
            Paragraph(
                "E-CHALLAN RECEIPT - DEMONSTRATION",
                styles["Title"]
            )
        )

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                f"Challan ID: {self.challan_id}",
                styles["Normal"]
            )
        )

        content.append(
            Paragraph(
                f"Date: {self.date_time.strftime('%d-%m-%Y %H:%M:%S')}",
                styles["Normal"]
            )
        )

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                "VEHICLE DETAILS",
                styles["Heading2"]
            )
        )

        vehicle_data = [
            ["Registration Number",
             self.vehicle.get_registration_number()],

            ["Vehicle Type",
             self.vehicle.get_vehicle_type()]
        ]

        vehicle_table = Table(vehicle_data)

        vehicle_table.setStyle(
            TableStyle([
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("PADDING", (0, 0), (-1, -1), 8)
            ])
        )

        content.append(vehicle_table)

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                "VIOLATION DETAILS",
                styles["Heading2"]
            )
        )

        violation_data = [
            ["Violation", "Fine (INR)"]
        ]

        for violation, fine in self.breakdown.items():

            violation_data.append([
                violation.replace("_", " ").title(),
                f"Rs. {fine}"
            ])

        violation_table = Table(
            violation_data
        )

        violation_table.setStyle(
            TableStyle([
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("PADDING", (0, 0), (-1, -1), 8)
            ])
        )

        content.append(violation_table)

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                f"TOTAL FINE: Rs. {self.total_fine}",
                styles["Heading2"]
            )
        )

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                f"Evidence file: {self.evidence_path or 'Not attached'}",
                styles["Normal"]
            )
        )

        content.append(Spacer(1, 20))

        content.append(
            Paragraph(
                "Educational prototype only. "
                "This is not an official government challan.",
                styles["Italic"]
            )
        )

        document.build(content)

        print("Challan generated:", filename)

        return filename
