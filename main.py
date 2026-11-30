
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import threading
import queue
from datetime import datetime
import warnings

# EasyOCR triggers a harmless torch deprecation warning on load
warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")

from PIL import Image, ImageTk

from vision.platedetect import PlateDetector
from vision.ocr_reader import OCRReader
from vision.video_processor import VideoProcessor

from vision.vehicle import Car, Bike
from vision.violation import Violation
from vision.fine_calculator import FineCalculator
from vision.challan import Challan
from vision.rider_helmet_detector import RiderHelmetDetector


class EChallanApp:

    def __init__(self, root):

        self.root = root
        self.rider_helmet_detector = RiderHelmetDetector()

        self.root.title("E-Challan Ticket Generator")
        self.root.geometry("1100x950")
        self.root.minsize(1000, 850)
        self.root.configure(bg="#101827")

        self.detector = PlateDetector()
        self.ocr = OCRReader()

        self.video_processor = VideoProcessor(
            self.detector,
            self.ocr,
            self.rider_helmet_detector
        )

        self.fine_calculator = FineCalculator()

        self.image_path = None
        self.current_video_path = None
        self.detected_plates = []
        self.photo = None

        # Live video processing
        self.video_queue = queue.Queue(maxsize=2)
        self.video_processing = False

        self.create_interface()

        self.root.protocol("WM_DELETE_WINDOW", self.close_app)

    def create_interface(self):

        title = tk.Label(
            self.root,
            text="E-CHALLAN TICKET GENERATOR",
            font=("Arial", 25, "bold"),
            bg="#101827",
            fg="white"
        )
        title.pack(pady=15)

        subtitle = tk.Label(
            self.root,
            text="AI-Based Smart Traffic Violation Detection System",
            font=("Arial", 13),
            bg="#101827",
            fg="#94a3b8"
        )
        subtitle.pack()

        self.image_frame = tk.Frame(
            self.root,
            bg="#1e293b",
            width=750,
            height=350
        )
        self.image_frame.pack(pady=15)
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(
            self.image_frame,
            text="Upload a vehicle image or traffic video",
            font=("Arial", 16),
            bg="#1e293b",
            fg="white"
        )
        self.image_label.pack(expand=True)

        button_frame = tk.Frame(
            self.root,
            bg="#101827"
        )
        button_frame.pack(pady=5)

        tk.Button(
            button_frame,
            text="UPLOAD VEHICLE IMAGE",
            command=self.upload_image,
            font=("Arial", 11, "bold"),
            bg="#2563eb",
            fg="white",
            padx=15,
            pady=10,
            relief="flat"
        ).pack(side="left", padx=8)

        tk.Button(
            button_frame,
            text="UPLOAD TRAFFIC VIDEO",
            command=self.upload_video,
            font=("Arial", 11, "bold"),
            bg="#7c3aed",
            fg="white",
            padx=15,
            pady=10,
            relief="flat"
        ).pack(side="left", padx=8)

        self.status_label = tk.Label(
            self.root,
            text="System Ready",
            font=("Arial", 12),
            bg="#101827",
            fg="#22c55e"
        )
        self.status_label.pack(pady=8)

        self.plate_result_label = tk.Label(
            self.root,
            text="Registration Number: Not detected",
            font=("Arial", 14, "bold"),
            bg="#101827",
            fg="#38bdf8",
            wraplength=900
        )
        self.plate_result_label.pack(pady=8)

        details_frame = tk.Frame(
            self.root,
            bg="#1e293b",
            padx=20,
            pady=12
        )
        details_frame.pack(pady=10)

        tk.Label(
            details_frame,
            text="VEHICLE TYPE",
            font=("Arial", 11, "bold"),
            bg="#1e293b",
            fg="white"
        ).grid(row=0, column=0, padx=15, pady=8)

        self.vehicle_type = tk.StringVar(value="Bike")

        tk.OptionMenu(
            details_frame,
            self.vehicle_type,
            "Bike",
            "Car"
        ).grid(row=0, column=1, padx=15)

        tk.Label(
            details_frame,
            text="VIOLATION TYPE",
            font=("Arial", 11, "bold"),
            bg="#1e293b",
            fg="white"
        ).grid(row=1, column=0, padx=15, pady=8)

        self.no_helmet = tk.BooleanVar()
        self.triple_riding = tk.BooleanVar()
        self.overspeeding = tk.BooleanVar()

        tk.Checkbutton(
            details_frame,
            text="No Helmet",
            variable=self.no_helmet,
            bg="#1e293b",
            fg="white",
            selectcolor="#334155"
        ).grid(row=1, column=1, sticky="w")

        tk.Checkbutton(
            details_frame,
            text="Triple Riding",
            variable=self.triple_riding,
            bg="#1e293b",
            fg="white",
            selectcolor="#334155"
        ).grid(row=2, column=1, sticky="w")

        tk.Checkbutton(
            details_frame,
            text="Overspeeding",
            variable=self.overspeeding,
            bg="#1e293b",
            fg="white",
            selectcolor="#334155"
        ).grid(row=3, column=1, sticky="w")

        self.fine_label = tk.Label(
            self.root,
            text="Total Fine: Rs. 0",
            font=("Arial", 16, "bold"),
            bg="#101827",
            fg="#fbbf24"
        )
        self.fine_label.pack(pady=8)

        tk.Button(
            self.root,
            text="GENERATE E-CHALLAN PDF",
            command=self.generate_challan,
            font=("Arial", 13, "bold"),
            bg="#16a34a",
            fg="white",
            padx=25,
            pady=12,
            relief="flat"
        ).pack(pady=12)

    def display_image(self, image):

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(image)
        pil_image.thumbnail((720, 330))

        self.photo = ImageTk.PhotoImage(pil_image)

        self.image_label.configure(
            image=self.photo,
            text=""
        )

    def upload_image(self):

        if self.video_processing:
            messagebox.showwarning(
                "Video Processing",
                "Please wait until video processing finishes."
            )
            return

        path = filedialog.askopenfilename(
            title="Select Vehicle Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png")
            ]
        )

        if not path:
            return

        image = cv2.imread(path)

        if image is None:
            messagebox.showerror(
                "Error",
                "Unable to read selected image."
            )
            return

        self.status_label.configure(
            text="Detecting number plate and traffic violations...",
            fg="#f59e0b"
        )

        self.root.update_idletasks()

        try:

            candidates = self.detector.detect_plate(image)

            output = self.detector.draw_plates(
                image,
                candidates
            )

            self.detected_plates = []

            for candidate in candidates:

                plate_text, confidence = self.ocr.read_plate(
                    image,
                    candidate
                )

                if plate_text:

                    plate_text = plate_text.strip().upper()

                    if plate_text not in self.detected_plates:
                        self.detected_plates.append(plate_text)

                    x1, y1, x2, y2, detection_confidence = candidate

                    cv2.putText(
                        output,
                        plate_text,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

            _, motorcycles, rider_results = (
                self.rider_helmet_detector.detect_rider_helmets(image)
            )

            rider_count = len(rider_results)

            no_helmet_count = sum(
                1 for result in rider_results
                if result["status"] == "Without Helmet"
            )

            uncertain_count = sum(
                1 for result in rider_results
                if result["status"] == "Uncertain"
            )

            for result in rider_results:

                x1, y1, x2, y2 = result["box"]
                status = result["status"]

                if status == "Without Helmet":
                    color = (0, 0, 255)
                elif status == "With Helmet":
                    color = (0, 255, 0)
                else:
                    color = (0, 165, 255)

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    output,
                    f"Rider {result['rider']}: {status}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            self.no_helmet.set(no_helmet_count > 0)

            self.triple_riding.set(
                any(
                    bike.get("triple_riding", False)
                    for bike in motorcycles
                )
            )

            self.image_path = path
            self.current_video_path = None

            self.display_image(output)
            self.show_plate_results()

            messagebox.showinfo(
                "Automatic Violation Detection",
                f"Motorcycles detected: {len(motorcycles)}\n"
                f"Riders detected: {rider_count}\n"
                f"Without helmet: {no_helmet_count}\n"
                f"Uncertain helmet results: {uncertain_count}\n"
                f"Triple riding: "
                f"{'YES' if self.triple_riding.get() else 'NO'}"
            )

        except Exception as error:

            messagebox.showerror(
                "Image Detection Error",
                str(error)
            )

            self.status_label.configure(
                text="Image processing failed",
                fg="#ef4444"
            )

    # ---------------------------------------
    # LIVE VIDEO PROCESSING
    # ---------------------------------------

    def upload_video(self):

        if self.video_processing:
            messagebox.showwarning(
                "Processing",
                "A video is already being processed."
            )
            return

        video_path = filedialog.askopenfilename(
            title="Select Traffic Video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv")
            ]
        )

        if not video_path:
            return

        self.detected_plates = []
        self.current_video_path = None
        self.image_path = None

        self.no_helmet.set(False)
        self.triple_riding.set(False)
        self.overspeeding.set(False)

        # Clear old queued frames/events
        while not self.video_queue.empty():
            try:
                self.video_queue.get_nowait()
            except queue.Empty:
                break

        self.status_label.configure(
            text="Video playing — AI detection in progress...",
            fg="#f59e0b"
        )

        self.plate_result_label.configure(
            text="Detecting vehicles and number plates..."
        )

        self.video_processing = True

        worker = threading.Thread(
            target=self.video_worker,
            args=(video_path,),
            daemon=True
        )

        worker.start()

        self.root.after(
            20,
            self.update_video_display
        )

    def video_worker(self, video_path):

        try:

            output_path, detected_plates = (
                self.video_processor.process_video(
                    video_path,
                    frame_callback=self.send_video_frame
                )
            )

            self.video_queue.put(
                ("done", (output_path, detected_plates))
            )

        except Exception as error:

            self.video_queue.put(
                ("error", str(error))
            )

    def send_video_frame(self, frame, frame_number=None, total_frames=None):

        try:

            self.video_queue.put_nowait(
                ("frame", frame)
            )

        except queue.Full:

            try:
                self.video_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.video_queue.put_nowait(
                    ("frame", frame)
                )
            except queue.Full:
                pass

    def update_video_display(self):

        try:

            while True:

                event, data = self.video_queue.get_nowait()

                if event == "frame":

                    self.display_image(data)

                elif event == "done":

                    output_path, detected_plates = data

                    self.video_processing = False
                    self.current_video_path = output_path
                    self.detected_plates = sorted(detected_plates)

                    summary = (
                        self.video_processor.last_violation_summary
                    )

                    self.no_helmet.set(
                        summary.get("without_helmet", 0) > 0
                    )

                    self.triple_riding.set(
                        summary.get("triple_riding", False)
                    )

                    self.overspeeding.set(
                        summary.get("overspeeding", False)
                    )

                    self.show_plate_results()

                    top_speed = summary.get("top_speed")

                    speed_text = (
                        f"{top_speed:.0f} km/h"
                        if top_speed is not None
                        else "Not measured"
                    )

                    messagebox.showinfo(
                        "Video Completed",
                        f"AI video processing completed!\n\n"
                        f"Plates detected: {len(self.detected_plates)}\n"
                        f"Without helmet: "
                        f"{summary.get('without_helmet', 0)}\n"
                        f"Triple riding: "
                        f"{'YES' if self.triple_riding.get() else 'NO'}\n"
                        f"Top speed (approx.): {speed_text}\n"
                        f"Overspeeding (> {summary.get('speed_limit')} km/h): "
                        f"{summary.get('overspeeding_count', 0)} vehicle(s)\n\n"
                        f"Please review the checkboxes before "
                        f"generating the challan.\n\n"
                        f"Processed video saved at:\n{output_path}"
                    )

                    return

                elif event == "error":

                    self.video_processing = False

                    self.status_label.configure(
                        text="Video processing failed",
                        fg="#ef4444"
                    )

                    messagebox.showerror(
                        "Video Processing Error",
                        data
                    )

                    return

        except queue.Empty:
            pass

        if self.video_processing:
            self.root.after(
                20,
                self.update_video_display
            )

    # ---------------------------------------
    # NUMBER PLATE RESULTS
    # ---------------------------------------

    def show_plate_results(self):

        if self.detected_plates:

            self.plate_result_label.configure(
                text="Detected Registration Numbers:\n"
                + "\n".join(self.detected_plates),
                fg="#22c55e"
            )

            self.status_label.configure(
                text="Number plate detection completed",
                fg="#22c55e"
            )

        else:

            self.plate_result_label.configure(
                text="Registration Number: Not detected",
                fg="#f59e0b"
            )

            self.status_label.configure(
                text="No readable number plate found",
                fg="#f59e0b"
            )

    # ---------------------------------------
    # GENERATE E-CHALLAN PDF
    # ---------------------------------------

    def generate_challan(self):

        if self.video_processing:
            messagebox.showwarning(
                "Please Wait",
                "Video processing is still running."
            )
            return

        if not self.detected_plates:

            messagebox.showwarning(
                "Missing Registration Number",
                "Please upload an image or video first."
            )
            return

        selected_violations = []

        if self.no_helmet.get():
            selected_violations.append("no_helmet")

        if self.triple_riding.get():
            selected_violations.append("triple_riding")

        if self.overspeeding.get():
            selected_violations.append("overspeeding")

        if not selected_violations:

            messagebox.showwarning(
                "Missing Violation",
                "Please select at least one violation."
            )
            return

        if len(self.detected_plates) > 1:

            selection_window = tk.Toplevel(self.root)
            selection_window.title("Select Vehicle")
            selection_window.geometry("400x300")
            selection_window.configure(bg="#1e293b")
            selection_window.transient(self.root)
            selection_window.grab_set()

            tk.Label(
                selection_window,
                text="Multiple Vehicles Detected",
                font=("Arial", 15, "bold"),
                bg="#1e293b",
                fg="white"
            ).pack(pady=15)

            tk.Label(
                selection_window,
                text="Select the vehicle involved in the violation:",
                font=("Arial", 11),
                bg="#1e293b",
                fg="white"
            ).pack(pady=5)

            selected_plate = tk.StringVar(
                value=self.detected_plates[0]
            )

            for plate in self.detected_plates:

                tk.Radiobutton(
                    selection_window,
                    text=plate,
                    variable=selected_plate,
                    value=plate,
                    font=("Arial", 12),
                    bg="#1e293b",
                    fg="white",
                    selectcolor="#334155"
                ).pack(anchor="w", padx=70, pady=4)

            selection_result = {"plate": None}

            def confirm_selection():

                selection_result["plate"] = selected_plate.get()
                selection_window.destroy()

            tk.Button(
                selection_window,
                text="CONFIRM VEHICLE",
                command=confirm_selection,
                bg="#16a34a",
                fg="white",
                font=("Arial", 11, "bold"),
                padx=15,
                pady=8
            ).pack(pady=15)

            self.root.wait_window(selection_window)

            registration_number = selection_result["plate"]

            if not registration_number:
                return

        else:

            registration_number = self.detected_plates[0]

        if self.vehicle_type.get() == "Bike":
            vehicle = Bike(registration_number)
        else:
            vehicle = Car(registration_number)

        evidence_path = (
            self.current_video_path
            if self.current_video_path
            else self.image_path
        )

        violations = []

        detection_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

        for violation_type in selected_violations:

            violation = Violation(
                registration_number,
                violation_type,
                detection_time,
                evidence_path
            )

            violations.append(violation)

        challan = Challan(
            vehicle,
            violations,
            self.fine_calculator,
            evidence_path
        )

        total_fine, breakdown = (
            self.fine_calculator.calculate_fine(
                violations
            )
        )

        self.fine_label.configure(
            text=f"Total Fine: Rs. {total_fine}"
        )

        try:

            pdf_path = challan.generate_pdf()

            messagebox.showinfo(
                "Challan Generated Successfully",
                f"PDF created successfully!\n\n"
                f"Registration Number: {registration_number}\n"
                f"Total Fine: Rs. {total_fine}\n\n"
                f"Saved at:\n{pdf_path}"
            )

        except Exception as error:

            messagebox.showerror(
                "PDF Generation Error",
                str(error)
            )

    def close_app(self):

        self.root.destroy()


if __name__ == "__main__":

    root = tk.Tk()

    app = EChallanApp(root)

    root.mainloop()
