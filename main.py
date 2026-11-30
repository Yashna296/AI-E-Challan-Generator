import os
import sys
import subprocess

# Always run with the project's virtual environment when it exists,
# so `python main.py` works from any Python installation.
VENV_PYTHON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    ".venv",
    "Scripts" if sys.platform.startswith("win") else "bin",
    "python.exe" if sys.platform.startswith("win") else "python"
)

if (
    os.path.exists(VENV_PYTHON)
    and os.path.normcase(sys.prefix) != os.path.normcase(
        os.path.dirname(os.path.dirname(VENV_PYTHON))
    )
):
    sys.exit(subprocess.call([VENV_PYTHON] + sys.argv))

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk, filedialog, messagebox
import cv2
import threading
import queue
from datetime import datetime

from PIL import Image, ImageTk

from vision.platedetect import PlateDetector
from vision.ocr_reader import OCRReader
from vision.video_processor import VideoProcessor

from vision.vehicle import Car, Bike
from vision.violation import Violation
from vision.fine_calculator import FineCalculator
from vision.challan import Challan
from vision.rider_helmet_detector import RiderHelmetDetector


# Colours taken from Indian road signage
WORKSPACE = "#E6EAF0"   # concrete grey background
PANEL = "#FFFFFF"
INK = "#1B2230"
MUTED = "#5B6575"
LINE = "#C9D0DA"
SIGN_BLUE = "#1D4F91"   # informatory sign blue
SIGN_BLUE_DARK = "#163D72"
VIOLATION = "#C62828"
OK = "#2E7D32"
WAITING = "#B26A00"
ASPHALT = "#2A2E35"     # evidence viewer

VIOLATIONS = [
    ("no_helmet", "No helmet"),
    ("triple_riding", "Triple riding"),
    ("overspeeding", "Overspeeding")
]


def pick_font(*names):

    available = set(tkfont.families())

    for name in names:
        if name in available:
            return name

    return "TkDefaultFont"


def format_rupees(amount):

    return f"Rs. {amount:,}"


class EChallanApp:

    def __init__(self, root):

        self.root = root

        self.root.title("E-Challan Generator")
        self.root.geometry("1200x720")
        self.root.minsize(1020, 640)
        self.root.configure(bg=WORKSPACE)

        self.display_font = pick_font(
            "Bahnschrift SemiBold", "Bahnschrift",
            "DIN Alternate", "Helvetica Neue", "Arial"
        )
        self.plate_font = pick_font(
            "Bahnschrift SemiBold Condensed", "Bahnschrift",
            "DIN Condensed", "Arial Narrow", "Arial"
        )
        self.body_font = pick_font(
            "Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial"
        )

        self.rider_helmet_detector = RiderHelmetDetector()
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

    # ---------------------------------------
    # INTERFACE
    # ---------------------------------------

    def font(self, size, family=None, weight="normal"):

        return (family or self.body_font, size, weight)

    def make_button(self, parent, text, command, primary=True):

        background = SIGN_BLUE if primary else PANEL
        foreground = "white" if primary else SIGN_BLUE

        return tk.Button(
            parent,
            text=text,
            command=command,
            font=self.font(11, weight="bold"),
            bg=background,
            fg=foreground,
            activebackground=SIGN_BLUE_DARK if primary else WORKSPACE,
            activeforeground="white" if primary else SIGN_BLUE,
            disabledforeground="#EEF1F5" if primary else "#9AA3B0",
            relief="flat",
            highlightthickness=0 if primary else 1,
            highlightbackground=SIGN_BLUE,
            bd=0 if primary else 1,
            padx=18,
            pady=9,
            cursor="hand2"
        )

    def create_interface(self):

        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Signal.Horizontal.TProgressbar",
            troughcolor=LINE,
            background=SIGN_BLUE,
            bordercolor=WORKSPACE,
            lightcolor=SIGN_BLUE,
            darkcolor=SIGN_BLUE,
            thickness=6
        )

        # Header
        header = tk.Frame(self.root, bg=WORKSPACE)
        header.pack(fill="x", padx=24, pady=(18, 10))

        tk.Label(
            header,
            text="E-Challan Generator",
            font=self.font(22, self.display_font),
            bg=WORKSPACE,
            fg=INK
        ).pack(side="left")

        self.status_label = tk.Label(
            header,
            text="Ready. Open an image or a traffic video to begin.",
            font=self.font(11),
            bg=WORKSPACE,
            fg=OK
        )
        self.status_label.pack(side="right")

        body = tk.Frame(self.root, bg=WORKSPACE)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self.create_evidence_panel(body)
        self.create_challan_panel(body)

    def create_evidence_panel(self, parent):

        evidence = tk.Frame(parent, bg=WORKSPACE)
        evidence.grid(row=0, column=0, sticky="nsew", padx=(0, 20))

        evidence.rowconfigure(0, weight=1)
        evidence.columnconfigure(0, weight=1)

        self.image_frame = tk.Frame(evidence, bg=ASPHALT)
        self.image_frame.grid(row=0, column=0, sticky="nsew")
        self.image_frame.pack_propagate(False)

        self.image_label = tk.Label(
            self.image_frame,
            text="No evidence loaded\n\n"
                 "Photos and videos you open appear here "
                 "with detections marked.",
            font=self.font(13),
            bg=ASPHALT,
            fg="#AEB6C2",
            justify="center"
        )
        self.image_label.pack(expand=True, fill="both")

        controls = tk.Frame(evidence, bg=WORKSPACE)
        controls.grid(row=1, column=0, sticky="ew", pady=(14, 0))

        self.image_button = self.make_button(
            controls, "Open image", self.upload_image
        )
        self.image_button.pack(side="left")

        self.video_button = self.make_button(
            controls, "Open video", self.upload_video, primary=False
        )
        self.video_button.pack(side="left", padx=10)

        self.progress = ttk.Progressbar(
            controls,
            style="Signal.Horizontal.TProgressbar",
            mode="determinate",
            maximum=100
        )

        self.progress_label = tk.Label(
            controls,
            text="",
            font=self.font(10),
            bg=WORKSPACE,
            fg=MUTED
        )

        self.summary_label = tk.Label(
            evidence,
            text="",
            font=self.font(10),
            bg=WORKSPACE,
            fg=MUTED,
            justify="left",
            anchor="w"
        )
        self.summary_label.grid(row=2, column=0, sticky="ew", pady=(10, 0))

    def create_challan_panel(self, parent):

        panel = tk.Frame(
            parent,
            bg=PANEL,
            highlightthickness=1,
            highlightbackground=LINE,
            width=340
        )
        panel.grid(row=0, column=1, sticky="ns")
        panel.pack_propagate(False)

        inner = tk.Frame(panel, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=22, pady=20)

        tk.Label(
            inner,
            text="Challan",
            font=self.font(16, self.display_font),
            bg=PANEL,
            fg=INK
        ).pack(anchor="w")

        # Registration number, styled as an Indian HSRP plate
        tk.Label(
            inner,
            text="Registration number",
            font=self.font(10),
            bg=PANEL,
            fg=MUTED
        ).pack(anchor="w", pady=(14, 4))

        plate = tk.Frame(inner, bg=INK, padx=2, pady=2)
        plate.pack(fill="x")

        tk.Label(
            plate,
            text="IND",
            font=self.font(9, self.display_font, "bold"),
            bg=SIGN_BLUE,
            fg="white",
            padx=6
        ).pack(side="left", fill="y")

        self.plate_text = tk.StringVar()

        self.plate_entry = tk.Entry(
            plate,
            textvariable=self.plate_text,
            font=(self.plate_font, 24),
            justify="center",
            bg="white",
            fg=INK,
            insertbackground=INK,
            relief="flat",
            width=11
        )
        self.plate_entry.pack(side="left", fill="both", expand=True, ipady=4)

        self.plate_result_label = tk.Label(
            inner,
            text="Read automatically, or type it in.",
            font=self.font(9),
            bg=PANEL,
            fg=MUTED,
            anchor="w",
            justify="left",
            wraplength=290
        )
        self.plate_result_label.pack(anchor="w", pady=(5, 0))

        # Other plates found in the same evidence
        self.plates_frame = tk.Frame(inner, bg=PANEL)
        self.plates_frame.pack(fill="x", pady=(6, 0))

        # Vehicle type
        tk.Label(
            inner,
            text="Vehicle",
            font=self.font(10),
            bg=PANEL,
            fg=MUTED
        ).pack(anchor="w", pady=(16, 2))

        self.vehicle_type = tk.StringVar(value="Bike")

        vehicle_row = tk.Frame(inner, bg=PANEL)
        vehicle_row.pack(anchor="w")

        for label in ("Bike", "Car"):

            tk.Radiobutton(
                vehicle_row,
                text=label,
                variable=self.vehicle_type,
                value=label,
                font=self.font(11),
                bg=PANEL,
                fg=INK,
                activebackground=PANEL,
                selectcolor=PANEL,
                highlightthickness=0
            ).pack(side="left", padx=(0, 16))

        # Violations with their fines
        tk.Label(
            inner,
            text="Violations",
            font=self.font(10),
            bg=PANEL,
            fg=MUTED
        ).pack(anchor="w", pady=(16, 2))

        self.no_helmet = tk.BooleanVar()
        self.triple_riding = tk.BooleanVar()
        self.overspeeding = tk.BooleanVar()

        violation_vars = {
            "no_helmet": self.no_helmet,
            "triple_riding": self.triple_riding,
            "overspeeding": self.overspeeding
        }

        for key, label in VIOLATIONS:

            row = tk.Frame(inner, bg=PANEL)
            row.pack(fill="x", pady=1)

            tk.Checkbutton(
                row,
                text=label,
                variable=violation_vars[key],
                font=self.font(11),
                bg=PANEL,
                fg=INK,
                activebackground=PANEL,
                selectcolor=PANEL,
                highlightthickness=0
            ).pack(side="left")

            tk.Label(
                row,
                text=format_rupees(self.fine_calculator.fine_rates[key]),
                font=self.font(11),
                bg=PANEL,
                fg=MUTED
            ).pack(side="right")

            violation_vars[key].trace_add(
                "write",
                lambda *args: self.update_fine_preview()
            )

        tk.Frame(inner, bg=LINE, height=1).pack(fill="x", pady=(14, 10))

        total_row = tk.Frame(inner, bg=PANEL)
        total_row.pack(fill="x")

        tk.Label(
            total_row,
            text="Total fine",
            font=self.font(12, weight="bold"),
            bg=PANEL,
            fg=INK
        ).pack(side="left")

        self.fine_label = tk.Label(
            total_row,
            text=format_rupees(0),
            font=self.font(20, self.display_font),
            bg=PANEL,
            fg=INK
        )
        self.fine_label.pack(side="right")

        self.generate_button = tk.Button(
            inner,
            text="Issue challan",
            command=self.generate_challan,
            font=self.font(12, weight="bold"),
            bg=VIOLATION,
            fg="white",
            activebackground="#A31F1F",
            activeforeground="white",
            disabledforeground="#FBEAEA",
            relief="flat",
            bd=0,
            pady=11,
            cursor="hand2"
        )
        self.generate_button.pack(fill="x", side="bottom")

    def update_fine_preview(self):

        total = sum(
            self.fine_calculator.fine_rates[key]
            for key, variable in (
                ("no_helmet", self.no_helmet),
                ("triple_riding", self.triple_riding),
                ("overspeeding", self.overspeeding)
            )
            if variable.get()
        )

        self.fine_label.configure(
            text=format_rupees(total),
            fg=VIOLATION if total else INK
        )

    def set_status(self, text, color=MUTED):

        self.status_label.configure(text=text, fg=color)

    def set_busy(self, busy):

        state = "disabled" if busy else "normal"

        # Faded colours make disabled buttons look unavailable
        for button, active_bg, faded_bg in (
            (self.image_button, SIGN_BLUE, "#8FA3C2"),
            (self.video_button, PANEL, PANEL),
            (self.generate_button, VIOLATION, "#D99A9A")
        ):
            button.configure(
                state=state,
                bg=faded_bg if busy else active_bg
            )

        if busy:
            self.progress["value"] = 0
            self.progress.pack(side="left", fill="x", expand=True, padx=(10, 8))
            self.progress_label.pack(side="left")
        else:
            self.progress.pack_forget()
            self.progress_label.pack_forget()

    def display_image(self, image):

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        pil_image = Image.fromarray(image)

        # Fit the evidence viewer, whatever the window size
        self.image_frame.update_idletasks()

        max_width = max(320, self.image_frame.winfo_width() - 16)
        max_height = max(240, self.image_frame.winfo_height() - 16)

        pil_image.thumbnail((max_width, max_height))

        self.photo = ImageTk.PhotoImage(pil_image)

        self.image_label.configure(
            image=self.photo,
            text=""
        )

    def upload_image(self):

        if self.video_processing:
            messagebox.showwarning(
                "Video still processing",
                "Wait for the current video to finish, "
                "then open the image."
            )
            return

        path = filedialog.askopenfilename(
            title="Open vehicle image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png")
            ]
        )

        if not path:
            return

        image = cv2.imread(path)

        if image is None:
            messagebox.showerror(
                "Image could not be opened",
                "The file is not a readable JPG or PNG image. "
                "Choose a different file."
            )
            return

        self.set_status(
            "Reading number plates and checking riders...",
            WAITING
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

            self.overspeeding.set(False)

            if motorcycles:
                self.vehicle_type.set("Bike")

            self.image_path = path
            self.current_video_path = None

            self.display_image(output)
            self.show_plate_results()

            self.summary_label.configure(
                text=(
                    f"{os.path.basename(path)}:  "
                    f"{len(motorcycles)} motorcycle(s), "
                    f"{rider_count} rider(s), "
                    f"{no_helmet_count} without helmet"
                    + (
                        f", {uncertain_count} unclear"
                        if uncertain_count else ""
                    )
                    + (
                        ", triple riding"
                        if self.triple_riding.get() else ""
                    )
                    + ". Check the violations before issuing."
                )
            )

        except Exception as error:

            messagebox.showerror(
                "Image detection failed",
                str(error)
            )

            self.set_status("Image detection failed.", VIOLATION)

    # ---------------------------------------
    # LIVE VIDEO PROCESSING
    # ---------------------------------------

    def upload_video(self):

        if self.video_processing:
            messagebox.showwarning(
                "Video still processing",
                "A video is already being processed."
            )
            return

        video_path = filedialog.askopenfilename(
            title="Open traffic video",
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

        self.set_status("Analysing video...", WAITING)

        self.summary_label.configure(
            text=f"{os.path.basename(video_path)}:  "
                 f"tracking vehicles, reading plates and "
                 f"estimating speed."
        )

        self.plate_text.set("")

        self.plate_result_label.configure(
            text="Plates will appear when the video finishes."
        )

        self.video_processing = True
        self.set_busy(True)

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

        event = ("frame", (frame, frame_number, total_frames))

        try:

            self.video_queue.put_nowait(event)

        except queue.Full:

            try:
                self.video_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.video_queue.put_nowait(event)
            except queue.Full:
                pass

    def update_video_display(self):

        try:

            while True:

                event, data = self.video_queue.get_nowait()

                if event == "frame":

                    frame, frame_number, total_frames = data

                    self.display_image(frame)

                    if frame_number and total_frames:

                        percent = min(
                            100,
                            frame_number * 100 / total_frames
                        )

                        self.progress["value"] = percent
                        self.progress_label.configure(
                            text=f"{percent:.0f}%"
                        )

                elif event == "done":

                    output_path, detected_plates = data

                    self.video_processing = False
                    self.set_busy(False)

                    self.current_video_path = output_path
                    self.detected_plates = sorted(detected_plates)

                    summary = (
                        self.video_processor.last_violation_summary
                    )
                    counts = self.video_processor.last_summary

                    self.no_helmet.set(
                        summary.get("without_helmet", 0) > 0
                    )

                    self.triple_riding.set(
                        summary.get("triple_riding", False)
                    )

                    self.overspeeding.set(
                        summary.get("overspeeding", False)
                    )

                    if counts.get("motorcycles") and not counts.get("cars"):
                        self.vehicle_type.set("Bike")
                    elif counts.get("cars") and not counts.get("motorcycles"):
                        self.vehicle_type.set("Car")

                    self.show_plate_results()

                    top_speed = summary.get("top_speed")

                    speed_text = (
                        f"top speed about {top_speed:.0f} km/h"
                        if top_speed is not None
                        else "speed not measured"
                    )

                    self.summary_label.configure(
                        text=(
                            f"{counts.get('total_vehicles', 0)} vehicle(s), "
                            f"{summary.get('without_helmet', 0)} rider(s) "
                            f"without helmet, {speed_text} "
                            f"(limit {summary.get('speed_limit')} km/h, "
                            f"{summary.get('overspeeding_count', 0)} over). "
                            f"Saved to {output_path}"
                        )
                    )

                    return

                elif event == "error":

                    self.video_processing = False
                    self.set_busy(False)

                    self.set_status("Video processing failed.", VIOLATION)

                    messagebox.showerror(
                        "Video processing failed",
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

    def use_plate(self, plate):

        self.plate_text.set(plate)

    def show_plate_results(self):

        for widget in self.plates_frame.winfo_children():
            widget.destroy()

        if self.detected_plates:

            self.plate_text.set(self.detected_plates[0])

            if len(self.detected_plates) > 1:

                self.plate_result_label.configure(
                    text=f"{len(self.detected_plates)} plates found. "
                         f"Pick the vehicle that broke the rule:"
                )

                for plate in self.detected_plates:

                    tk.Button(
                        self.plates_frame,
                        text=plate,
                        command=lambda p=plate: self.use_plate(p),
                        font=self.font(10, weight="bold"),
                        bg=WORKSPACE,
                        fg=INK,
                        activebackground=LINE,
                        relief="flat",
                        bd=0,
                        padx=8,
                        pady=3,
                        cursor="hand2"
                    ).pack(side="left", padx=(0, 6), pady=2)

            else:

                self.plate_result_label.configure(
                    text="Read automatically. Correct it if needed."
                )

            self.set_status("Detection complete.", OK)

        else:

            self.plate_text.set("")

            self.plate_result_label.configure(
                text="No readable plate found. Type the number "
                     "from the evidence."
            )

            self.set_status("Detection complete, no plate read.", WAITING)

    # ---------------------------------------
    # GENERATE E-CHALLAN PDF
    # ---------------------------------------

    def generate_challan(self):

        if self.video_processing:
            messagebox.showwarning(
                "Video still processing",
                "Wait for the video to finish before issuing a challan."
            )
            return

        registration_number = "".join(
            self.plate_text.get().upper().split()
        )

        if not registration_number:

            messagebox.showwarning(
                "Registration number missing",
                "Open an image or video, or type the registration "
                "number into the plate field."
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
                "No violation selected",
                "Tick at least one violation to issue a challan."
            )
            return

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

        try:

            pdf_path = challan.generate_pdf()

        except Exception as error:

            messagebox.showerror(
                "Challan could not be issued",
                str(error)
            )
            return

        self.set_status(
            f"Challan issued for {registration_number}.",
            OK
        )

        if messagebox.askyesno(
            "Challan issued",
            f"Challan for {registration_number}, "
            f"total fine {format_rupees(challan.total_fine)}.\n\n"
            f"Saved to {pdf_path}\n\n"
            f"Open the PDF now?"
        ):
            self.open_file(pdf_path)

    def open_file(self, path):

        path = os.path.abspath(path)

        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def close_app(self):

        self.root.destroy()


if __name__ == "__main__":

    root = tk.Tk()

    app = EChallanApp(root)

    root.mainloop()
