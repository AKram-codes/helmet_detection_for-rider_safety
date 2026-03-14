import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import cv2
import numpy as np
from ultralytics import YOLO
import pytesseract
from paddleocr import PaddleOCR
import torch
import time
import customtkinter as ctk

from backend.database import DatabaseManager


# ---------------- SET TESSERACT PATH ----------------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_TESS_PATH = os.path.join(_BASE_DIR, "tesseract.exe")
pytesseract.pytesseract.tesseract_cmd = _TESS_PATH if os.path.exists(_TESS_PATH) else r"tesseract.exe"
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")
RESAMPLE_LANCZOS = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS


class DetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Rider Detection System")
        self.root.geometry("1200x760")
        try:
            self.root.configure(fg_color="#0f172a")
        except Exception:
            pass

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # ---------------- LOAD MODELS ----------------
        try:
            self.rider_model = YOLO(os.path.join(BASE_DIR, 'yolov5models', 'rider.pt'))
            self.helmet_model = YOLO(os.path.join(BASE_DIR, 'yolov5models', 'HelmetOrNo.pt'))
            self.plate_model = YOLO(os.path.join(BASE_DIR, 'yolov5models', 'NumberPlate.pt'))
        except Exception as e:
            messagebox.showerror("Model Error", f"Error loading models:\n{e}")
            exit()

        # ---------------- VARIABLES ----------------
        self.image_path = None
        self.video_path = None
        self.current_image = None
        self.is_processing = False
        self.detected_plates = []
        self._plate_images = []

        # ---------------- OCR ----------------
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False)

        self.create_widgets()

    # ---------------- GUI ----------------
    def create_widgets(self):
        self.main_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        self.main_frame.pack(fill="both", expand=True, padx=16, pady=16)

        self.sidebar = ctk.CTkFrame(self.main_frame, width=240, corner_radius=18, fg_color="#1f2937")
        self.sidebar.pack(side="left", fill="y", padx=(0, 12))
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(
            self.sidebar,
            text="Rider Detection",
            font=ctk.CTkFont(size=20, weight="bold")
        ).pack(padx=16, pady=(20, 8), anchor="w")

        ctk.CTkLabel(
            self.sidebar,
            text="Control Panel",
            font=ctk.CTkFont(size=13),
            text_color="#9ca3af"
        ).pack(padx=16, pady=(0, 16), anchor="w")

        ctk.CTkButton(
            self.sidebar, text="Upload Image", command=self.upload_image, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)
        ctk.CTkButton(
            self.sidebar, text="Upload Video", command=self.upload_video, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)
        ctk.CTkButton(
            self.sidebar, text="Detect Rider", command=self.detect_rider, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)
        ctk.CTkButton(
            self.sidebar, text="Detect Number Plate", command=self.detect_number_plate, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)
        ctk.CTkButton(
            self.sidebar, text="Process Video", command=self.process_video, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)
        ctk.CTkButton(
            self.sidebar, text="Live Detection", command=self.use_webcam, corner_radius=12, height=40
        ).pack(fill="x", padx=14, pady=6)

        self.stop_btn = ctk.CTkButton(
            self.sidebar, text="Stop", command=self.stop_processing, state=tk.DISABLED,
            corner_radius=12, height=40, fg_color="#991b1b", hover_color="#b91c1c"
        )
        self.stop_btn.pack(fill="x", padx=14, pady=6)

        self.right_panel = ctk.CTkFrame(self.main_frame, corner_radius=18, fg_color="#111827")
        self.right_panel.pack(side="left", fill="both", expand=True)

        self.image_panel = ctk.CTkFrame(self.right_panel, corner_radius=14, fg_color="#1f2937")
        self.image_panel.pack(fill="both", expand=True, padx=12, pady=(12, 8))

        self.display_label = ctk.CTkLabel(self.image_panel, text="")
        self.display_label.pack(fill="both", expand=True, padx=12, pady=12)

        self.result_panel = ctk.CTkFrame(self.right_panel, corner_radius=14, fg_color="#1f2937")
        self.result_panel.pack(fill="x", padx=12, pady=8)

        ctk.CTkLabel(
            self.result_panel,
            text="Detection Results",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=12, pady=(10, 6))

        self.result_text = ctk.CTkTextbox(self.result_panel, height=110, corner_radius=10)
        self.result_text.configure(text_color="#e5e7eb")
        self.result_text.pack(fill="x", padx=12, pady=(0, 10))

        self.plates_section = ctk.CTkFrame(self.right_panel, corner_radius=14, fg_color="#1f2937")
        self.plates_section.pack(fill="x", padx=12, pady=(0, 12))

        ctk.CTkLabel(
            self.plates_section,
            text="Detected Number Plates",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self.plate_host = ctk.CTkFrame(self.plates_section, fg_color="transparent")
        self.plate_host.pack(fill="x", padx=10, pady=(0, 10))

    def append_result(self, text):
        self.result_text.insert("end", text)
        self.result_text.see("end")
        self.result_text.update_idletasks()

    # ---------------- IMAGE UPLOAD ----------------
    def upload_image(self):
        self.image_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg")])
        if self.image_path:
            self.clear_plate_frame()
            self.detected_plates = []

            image = Image.open(self.image_path)
            image = image.resize((500, 400))
            self.current_image = ImageTk.PhotoImage(image)

            self.display_label.configure(image=self.current_image)
            self.result_text.delete(1.0, tk.END)
            self.append_result("Image uploaded successfully\n")

    # ---------------- VIDEO UPLOAD ----------------
    def upload_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if self.video_path:
            self.clear_plate_frame()
            self.detected_plates = []

            cap = cv2.VideoCapture(self.video_path)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame).resize((500, 400))
                self.current_image = ImageTk.PhotoImage(img)
                self.display_label.configure(image=self.current_image)
            cap.release()

            self.result_text.delete(1.0, tk.END)
            self.append_result("Video uploaded successfully\n")

    # ---------------- RIDER DETECTION ----------------
    def detect_rider(self):
        if not self.image_path:
            messagebox.showerror("Error", "Upload image first")
            return

        image = cv2.imread(self.image_path)
        results = self.rider_model(image)

        if results and results[0].boxes is not None:
            annotated = results[0].plot()
            annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            img = Image.fromarray(annotated).resize((500, 400))
            self.current_image = ImageTk.PhotoImage(img)
        self.display_label.configure(image=self.current_image)

        self.result_text.delete(1.0, tk.END)
        self.append_result("Rider detection done\n")

    # ---------------- OCR ----------------
    def extract_text_from_plate(self, image, box):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        # add small padding around plate for better OCR
        pad = 4
        h, w = image.shape[:2]
        x1p = max(0, x1 - pad)
        y1p = max(0, y1 - pad)
        x2p = min(w, x2 + pad)
        y2p = min(h, y2 + pad)
        plate = image[y1p:y2p, x1p:x2p]

        if plate is None or plate.size == 0:
            return "", None

        result = self.ocr.ocr(plate, cls=True)

        text = ""
        if result and len(result) > 0 and result[0]:
            for line in result[0]:
                if line and len(line) > 1:
                    text += line[1][0] + " "

        text = text.strip()
        if text:
            return text, plate

        # Fallback OCR using Tesseract when PaddleOCR returns empty
        try:
            def build_variants(src):
                variants = []
                gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                gray = cv2.bilateralFilter(gray, 9, 75, 75)

                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                eq = clahe.apply(gray)

                sharpen = cv2.filter2D(eq, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))

                _, otsu = cv2.threshold(sharpen, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                adaptive_g = cv2.adaptiveThreshold(
                    sharpen, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2
                )

                variants.extend([gray, eq, sharpen, otsu, cv2.bitwise_not(otsu), adaptive_g, cv2.bitwise_not(adaptive_g)])
                return variants

            def best_tesseract_text(variants):
                best_text = ""
                best_score = -1
                psm_modes = (7, 8, 6, 11, 13)
                for img_variant in variants:
                    for psm in psm_modes:
                        data = pytesseract.image_to_data(
                            img_variant,
                            config=f"--psm {psm} --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                            output_type=pytesseract.Output.DICT
                        )
                        words = []
                        confs = []
                        for i in range(len(data["text"])):
                            txt = data["text"][i].strip()
                            if not txt:
                                continue
                            conf = int(data["conf"][i]) if data["conf"][i].isdigit() else -1
                            if conf >= 0:
                                words.append(txt)
                                confs.append(conf)
                        if words:
                            raw = " ".join(words)
                            cleaned = re.sub(r"[^A-Z0-9]", "", raw.upper())
                            score = len(cleaned) * (sum(confs) / max(len(confs), 1))
                            if score > best_score and cleaned:
                                best_score = score
                                best_text = cleaned

                        # Fallback to image_to_string per variant
                        raw_simple = pytesseract.image_to_string(
                            img_variant,
                            config=f"--psm {psm} --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                        )
                        cleaned_simple = re.sub(r"[^A-Z0-9]", "", raw_simple.upper())
                        if len(cleaned_simple) > len(best_text):
                            best_text = cleaned_simple

                return best_text

            variants = build_variants(plate)
            best = best_tesseract_text(variants)
            return best, plate
        except Exception:
            return "", plate

    # ---------------- NUMBER PLATE DETECTION ----------------
    def detect_number_plate(self):
        if not self.image_path:
            messagebox.showerror("Error", "Upload image first")
            return

        image = cv2.imread(self.image_path)
        rider_results = self.rider_model(image)

        if not rider_results or rider_results[0].boxes is None:
            self.append_result("No riders detected\n")
            return

        self.detected_plates = []
        self.result_text.delete(1.0, tk.END)

        for i, box in enumerate(rider_results[0].boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            rider = image[y1:y2, x1:x2]

            if rider.size == 0:
                continue

            helmet_results = self.helmet_model(rider)
            has_helmet = False

            if helmet_results and helmet_results[0].boxes is not None:
                for h in helmet_results[0].boxes:
                    if int(h.cls) == 0:
                        has_helmet = True
                        break

            if not has_helmet:
                self.append_result(f"Rider {i+1}: No helmet\n")

                plate_results = self.plate_model(rider)

                if plate_results and plate_results[0].boxes is not None:
                    for p in plate_results[0].boxes:
                        text, plate_img = self.extract_text_from_plate(rider, p)
                        label_text = text if text else "Plate detected (OCR empty)"
                        self.detected_plates.append((label_text, plate_img))
                        if text:
                            self.append_result(f"Plate: {text}\n")
                        else:
                            self.append_result("Plate detected, OCR returned empty\n")
            else:
                self.append_result(f"Rider {i+1}: Helmet detected\n")

        self.show_detected_plates()

    # ---------------- VIDEO PROCESSING ----------------
    def process_video(self):
        if not self.video_path:
            messagebox.showerror("Error", "Upload video first")
            return

        cap = cv2.VideoCapture(self.video_path)
        self.is_processing = True
        self.stop_btn.configure(state=tk.NORMAL)
        self.detected_plates = []

        while cap.isOpened() and self.is_processing:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.rider_model(frame)

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    rider = frame[y1:y2, x1:x2]

                    if rider.size == 0:
                        continue

                    helmet_results = self.helmet_model(rider)
                    has_helmet = False

                    if helmet_results and helmet_results[0].boxes is not None:
                        for h in helmet_results[0].boxes:
                            if int(h.cls) == 0:
                                has_helmet = True
                                break

                    if not has_helmet:
                        plate_results = self.plate_model(rider)

                        if plate_results and plate_results[0].boxes is not None:
                            for p in plate_results[0].boxes:
                                text, plate_img = self.extract_text_from_plate(rider, p)
                                label_text = text if text else "Plate detected (OCR empty)"
                                self.detected_plates.append((label_text, plate_img))
                                if text:
                                    self.append_result(f"{text}\n")
                                else:
                                    self.append_result("Plate detected, OCR returned empty\n")

            # Display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb).resize((500, 400))
            self.current_image = ImageTk.PhotoImage(img)
            self.display_label.configure(image=self.current_image)

            self.root.update()
            time.sleep(0.03)

        cap.release()
        self.is_processing = False
        self.stop_btn.configure(state=tk.DISABLED)

        self.append_result("Video processing done\n")
        self.show_detected_plates()

    def draw_detection_box(self, frame, x1, y1, x2, y2, has_helmet, rider_idx):
        color = (0, 200, 0) if has_helmet else (0, 0, 255)
        label = f"Rider {rider_idx}: {'Helmet' if has_helmet else 'No Helmet'}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    # ---------------- LIVE DETECTION ----------------
    def use_webcam(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            messagebox.showerror("Error", "Could not access webcam")
            return

        self.is_processing = True
        self.stop_btn.configure(state=tk.NORMAL)
        self.detected_plates = []

        self.result_text.delete(1.0, tk.END)
        self.append_result("Webcam started...\nPress Stop to exit\n\n")

        rider_count_total = 0

        while cap.isOpened() and self.is_processing:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.rider_model(frame)
            rider_count = 0

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    rider_count += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    rider = frame[y1:y2, x1:x2]

                    if rider.size == 0:
                        continue

                    helmet_results = self.helmet_model(rider)
                    has_helmet = False

                    if helmet_results and helmet_results[0].boxes is not None:
                        for h in helmet_results[0].boxes:
                            if int(h.cls) == 0:
                                has_helmet = True
                                break

                    # Draw detection box with helmet status
                    self.draw_detection_box(frame, x1, y1, x2, y2, has_helmet, rider_count)

                    if not has_helmet:
                        rider_count_total += 1
                        self.append_result(f"Rider {rider_count_total}: NO HELMET DETECTED\n")

                        plate_results = self.plate_model(rider)
                        plate_found = False

                        if plate_results and plate_results[0].boxes is not None and len(plate_results[0].boxes) > 0:
                            # Only take first detected plate
                            p = plate_results[0].boxes[0]
                            text, plate_img = self.extract_text_from_plate(rider, p)
                            if text:
                                self.detected_plates.append((text, plate_img))
                                self.append_result(f"Number Plate: {text}\n")
                                plate_found = True

                        if not plate_found:
                            self.append_result("Number Plate: Not detected\n")
                        self.append_result("\n")

            # Display
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb).resize((500, 400))
            self.current_image = ImageTk.PhotoImage(img)
            self.display_label.configure(image=self.current_image)

            self.root.update()
            time.sleep(0.03)

        cap.release()
        self.is_processing = False
        self.stop_btn.configure(state=tk.DISABLED)

        self.append_result(f"\nWebcam stopped\nTotal violations detected: {rider_count_total}\n")
        self.show_detected_plates()

    # ---------------- STOP ----------------
    def stop_processing(self):
        self.is_processing = False

    # ---------------- DISPLAY PLATES ----------------
    def show_detected_plates(self):
        self.clear_plate_frame()

        if not self.detected_plates:
            return

        self.plate_frame = ctk.CTkFrame(self.plate_host, fg_color="transparent")
        self.plate_frame.pack(fill="x")
        self._plate_images = []

        for i, (text, img) in enumerate(self.detected_plates):
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb).resize((150, 80))
            tk_img = ImageTk.PhotoImage(pil)
            self._plate_images.append(tk_img)

            label = ctk.CTkLabel(self.plate_frame, image=tk_img, text="")
            label.image = tk_img
            label.grid(row=0, column=i, padx=6, pady=4)

            ctk.CTkLabel(self.plate_frame, text=text).grid(row=1, column=i, padx=6, pady=(0, 6))

        self.plate_frame.update_idletasks()
        self.root.update_idletasks()

    def clear_plate_frame(self):
        if hasattr(self, 'plate_frame'):
            self.plate_frame.destroy()
        self._plate_images = []


class LoginWindow:
    def __init__(self, on_success, db_manager, background_image_path=None):
        self.on_success = on_success
        self.db_manager = db_manager
        self.background_image_path = background_image_path

        self.root = ctk.CTk()
        self.root.title("Rider Detection - Login")
        self.root.geometry("900x600")
        self.root.minsize(840, 520)

        self._bg_source = None
        self._bg_image_tk = None
        self._bg_label = None

        self.setup_background()
        self.create_login_card()
        self.root.bind("<Return>", lambda _event: self.attempt_login())

    def setup_background(self):
        if self.background_image_path and os.path.exists(self.background_image_path):
            try:
                self._bg_source = Image.open(self.background_image_path).convert("RGBA")
                self._bg_label = tk.Label(self.root, borderwidth=0, highlightthickness=0)
                self._bg_label.place(relx=0, rely=0, relwidth=1, relheight=1)
                self.root.bind("<Configure>", self.resize_background)
                self.resize_background()
                return
            except Exception:
                pass

        self.root.configure(fg_color="#0b1220")

    def resize_background(self, _event=None):
        if self._bg_source is None or self._bg_label is None:
            return

        width = max(1, self.root.winfo_width())
        height = max(1, self.root.winfo_height())
        resized = ImageOps.fit(self._bg_source, (width, height), method=RESAMPLE_LANCZOS)

        # Dark transparent overlay to keep inputs readable over a photo.
        overlay = Image.new("RGBA", resized.size, (0, 0, 0, 120))
        blended = Image.alpha_composite(resized, overlay).convert("RGB")

        self._bg_image_tk = ImageTk.PhotoImage(blended)
        self._bg_label.configure(image=self._bg_image_tk)

    def create_login_card(self):
        self.card = ctk.CTkFrame(self.root, width=380, height=370, corner_radius=18, fg_color="#111827")
        self.card.place(relx=0.5, rely=0.5, anchor="center")
        self.card.pack_propagate(False)

        ctk.CTkLabel(
            self.card, text="Rider Detection System", font=ctk.CTkFont(size=22, weight="bold")
        ).pack(pady=(24, 8))
        ctk.CTkLabel(
            self.card, text="Please login to continue", text_color="#9ca3af", font=ctk.CTkFont(size=13)
        ).pack(pady=(0, 18))

        self.username_entry = ctk.CTkEntry(self.card, placeholder_text="Username", width=300, height=38, corner_radius=10)
        self.username_entry.pack(pady=8)

        self.password_entry = ctk.CTkEntry(
            self.card, placeholder_text="Password", show="*", width=300, height=38, corner_radius=10
        )
        self.password_entry.pack(pady=8)

        self.show_password_var = tk.BooleanVar(value=False)
        self.show_password_checkbox = ctk.CTkCheckBox(
            self.card,
            text="Show password",
            variable=self.show_password_var,
            command=self.toggle_password,
            onvalue=True,
            offvalue=False
        )
        self.show_password_checkbox.pack(anchor="w", padx=40, pady=(2, 12))

        self.login_button = ctk.CTkButton(
            self.card, text="Login", command=self.attempt_login, width=300, height=40, corner_radius=12
        )
        self.login_button.pack(pady=(4, 6))

        self.register_button = ctk.CTkButton(
            self.card,
            text="Register",
            command=self.open_register_window,
            width=300,
            height=36,
            corner_radius=12,
            fg_color="#334155",
            hover_color="#475569"
        )
        self.register_button.pack(pady=(0, 6))

        self.status_label = ctk.CTkLabel(self.card, text="", text_color="#ef4444", font=ctk.CTkFont(size=12))
        self.status_label.pack(pady=(8, 0))

        self.username_entry.focus_set()

    def toggle_password(self):
        if self.show_password_var.get():
            self.password_entry.configure(show="")
        else:
            self.password_entry.configure(show="*")

    def attempt_login(self):
        username = self.username_entry.get().strip()
        password = self.password_entry.get().strip()

        user = self.db_manager.authenticate_user(username, password)
        if user:
            self.status_label.configure(text="")
            self.root.destroy()
            self.on_success()
        else:
            self.status_label.configure(text="Invalid username or password")

    def open_register_window(self):
        register_win = ctk.CTkToplevel(self.root)
        register_win.title("Register User")
        register_win.geometry("420x360")
        register_win.resizable(False, False)
        register_win.transient(self.root)
        register_win.grab_set()

        ctk.CTkLabel(
            register_win, text="Create Account", font=ctk.CTkFont(size=20, weight="bold")
        ).pack(pady=(20, 8))

        full_name_entry = ctk.CTkEntry(register_win, placeholder_text="Full Name (optional)", width=300, height=36)
        full_name_entry.pack(pady=8)

        username_entry = ctk.CTkEntry(register_win, placeholder_text="Username", width=300, height=36)
        username_entry.pack(pady=8)

        password_entry = ctk.CTkEntry(register_win, placeholder_text="Password", show="*", width=300, height=36)
        password_entry.pack(pady=8)

        confirm_entry = ctk.CTkEntry(register_win, placeholder_text="Confirm Password", show="*", width=300, height=36)
        confirm_entry.pack(pady=8)

        status = ctk.CTkLabel(register_win, text="", text_color="#ef4444", font=ctk.CTkFont(size=12))
        status.pack(pady=(6, 2))

        def do_register():
            full_name = full_name_entry.get().strip()
            username = username_entry.get().strip()
            password = password_entry.get().strip()
            confirm = confirm_entry.get().strip()

            if not username or not password:
                status.configure(text="Username and password are required.")
                return
            if password != confirm:
                status.configure(text="Passwords do not match.")
                return

            success, msg = self.db_manager.register_user(username, password, full_name)
            if success:
                status.configure(text_color="#22c55e", text=msg)
            else:
                status.configure(text_color="#ef4444", text=msg)

        ctk.CTkButton(register_win, text="Register", command=do_register, width=300, height=40).pack(pady=10)

    def run(self):
        self.root.mainloop()


def launch_detection_window():
    root = ctk.CTk()
    app = DetectionGUI(root)
    root.mainloop()


# ---------------- MAIN ----------------
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    default_bg = os.path.join(BASE_DIR, "login_background.jpg")
    login_bg = default_bg if os.path.exists(default_bg) else None

    env_path = os.path.join(BASE_DIR, "backend", ".env")
    try:
        db_manager = DatabaseManager(env_path=env_path)
    except Exception as exc:
        error_root = tk.Tk()
        error_root.withdraw()
        messagebox.showerror("Database Error", f"Unable to connect to MySQL:\n{exc}")
        error_root.destroy()
        raise SystemExit(1)

    login = LoginWindow(on_success=launch_detection_window, db_manager=db_manager, background_image_path=login_bg)
    login.run()

    db_manager.close()
