import os
from os import path
import random
import re
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim
import torch.utils.data
from torch.utils.data import Dataset, DataLoader
import mediapipe as mp
import time
import threading

from utils.utils import *
from utils.config import MID_X, MID_Y, LR, EPOCH, BATCH_SIZE
from utils.OneEuroTuner import OneEuroTuner

from .GazeDataLogger import GazeDataLogger
from .GazeModel import GazeModel
from .Calibration import Calibration

from OneEuroFilter import OneEuroFilter

# ============================================================
# EVOLUTIONARY FASHION SYSTEM IMPORTS
# ============================================================

from evolution.genotype import (
    DRESS_ATTRIBUTES, encode_dress, display_genotype,
    decode_genotype, FEATURE_SCHEMAS
)

from evolution.diff_evo import (
    differential_mutation,
    binomial_crossover,
    generate_offspring,
    evolve_population,
    selection,
    nsga2_select,
)

from evolution.image_encoder import (
    encode_image,
    encode_selected_images
)

from evolution.image_generator import (
    generate_offspring_image,
    genotype_to_prompt
)

from evolution.offspring_evaluation import (
    OffspringEvaluator
)
print("[EvoDigitalMirror] Evolutionary libraries imported successfully.")


try:
    # Normal launch: python src/main.py (src is on the Python path)
    from evolution.genotype import DRESS_ATTRIBUTES, encode_dress, display_genotype
except ImportError:
    # Package-style launch
    from ..evolution.genotype import DRESS_ATTRIBUTES, encode_dress, display_genotype

NUM_GENERATIONS = 3        # change this number to run more or fewer generations
EVALUATION_SECONDS = 45.0  # gaze time per generation on the 20-image screen

class GazeTracker:
    """
    Main class for gaze tracking.
    Manages model initialization and gaze prediction.
    """

    def __init__(self, model_path: str = None):
        """
        Initializes the gaze tracking system, loads the model, and prepares mean normalization values.

        :param model_path: Path to the pre-trained model checkpoint, defaults to None.
        :type model_path: str, optional
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mp = model_path
        self.model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), f"../models/{model_path}"))

        self._load_mean()
        self.model = GazeModel()
        self._load_model(self.model_path)
        self.logger = GazeDataLogger()
        self.margin: int = 20
        self.calibration = Calibration(self)
        self.window_name = "EvoDigitalMirror Live Gaze Visualization"

        self.gaze_filtered: bool = True
        self.gaze_filter_x = OneEuroFilter(
            freq=30,
            mincutoff=1.5,
            beta=0.02,
            dcutoff=1.0
        )
        self.gaze_filter_y = OneEuroFilter(
            freq=30,
            mincutoff=1.5,
            beta=0.02,
            dcutoff=1.0
        )

    def _load_model(self, model_path: str, verbose: bool = True) -> None:
        """
        Loads the gaze tracking model and its weights.

        :param model_path: Path to the model checkpoint.
        :param verbose: verbosity
        :type model_path: str
        :type verbose: bool
        """
        print(self.device)
        if verbose:
            match self.device:
                case "cuda":
                    print(
                        f"\n-----------------\n"
                        f"Device : {torch.cuda.get_device_name(torch.cuda.current_device())}\n"
                        f"-----------------\n"
                    )
                case "cpu":
                    print("\n-----------------\nDevice : CPU\n-----------------\n")
                case _:
                    pass

        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)

        result = self.model.load_state_dict(checkpoint['state_dict'], strict=False)
        print("[load] missing:", result.missing_keys, "| unexpected:", result.unexpected_keys)
        self.model.to(self.device)
        self.model.eval()

    def _load_mean(self) -> None:
        """
        Loads mean images for normalization during preprocessing.
        """
        mean_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../mat/"))

        match self.mp:
            case "itracker_baseline.tar":
                self.faceMean = loadMetadata(os.path.join(mean_path, 'mean_face_224.mat'))['image_mean']
                self.eyeLeftMean = loadMetadata(os.path.join(mean_path, 'mean_left_224.mat'))['image_mean']
                self.eyeRightMean = loadMetadata(os.path.join(mean_path, 'mean_right_224.mat'))['image_mean']
            case "itracker_mpiiface.tar":
                self.faceMean = loadMetadata(os.path.join(mean_path, 'mean_face_224_MPIIFace.mat'))['mean_face']
                self.eyeLeftMean = loadMetadata(os.path.join(mean_path, 'mean_left_224_MPIIFace.mat'))['mean_eye_left']
                self.eyeRightMean = loadMetadata(os.path.join(mean_path, 'mean_right_224_MPIIFace.mat'))['mean_eye_right']
            case _ :
                pass

        self.faceMean = torch.tensor(self.faceMean / 255.0, dtype=torch.float32)
        self.eyeLeftMean = torch.tensor(self.eyeLeftMean / 255.0, dtype=torch.float32)
        self.eyeRightMean = torch.tensor(self.eyeRightMean / 255.0, dtype=torch.float32)

    def save_tracking_data(self) -> None:
        """
        Saves logged gaze tracking data to a file.
        """
        self.logger.save_data()

    def reset_model(self) -> None:
        """
        Reloads the original pre-trained weights from disk.
        This is useful to reset the model before performing a new calibration,
        ensuring that fine-tuning does not accumulate across sessions.
        """
        print(f"[GazeTracker] Resetting model to original pre-trained weights ({self.mp}).")
        self._load_model(self.model_path, verbose=False)
        self.model.eval()

    def train(self, dataset: Dataset, epochs: int = 10, learning_rate: float = 1e-4, batch_size: int = 4) -> None:
        """
        Fine-tune the gaze tracking model with a calibration session.

        :param dataset: A PyTorch Dataset containing new user-specific training samples.
        :param epochs: Number of epochs for fine-tuning.
        :param learning_rate: Learning rate for the optimizer.
        :param batch_size: Batch size for training.
        """
        self.model.train()
        self.model.to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            total_loss = 0
            for faces, eyes_left, eyes_right, face_grids, gaze_targets in dataloader:
                faces, eyes_left, eyes_right, face_grids, gaze_targets = (
                    faces.to(self.device),
                    eyes_left.to(self.device),
                    eyes_right.to(self.device),
                    face_grids.to(self.device),
                    gaze_targets.to(self.device)
                )

                optimizer.zero_grad()

                predictions = self.model(faces, eyes_left, eyes_right, face_grids)
                loss = criterion(predictions, gaze_targets)

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

        print("Fine-tuning complete.")

    def _show_loading_until_done(self, done_event: threading.Event, window_name: str | None = None) -> None:
        if window_name is None:
            window_name = self.window_name

        angle = 0.0

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while not done_event.is_set():
            frame = self._draw_loading_frame(angle)
            cv2.imshow(window_name, frame)
            cv2.waitKey(1)
            angle = (angle + 18) % 360

    def extract_features(self, img: torch.Tensor, face_landmarks, SCREEN_WIDTH: int, SCREEN_HEIGHT: int) -> tuple:
        """
        Extracts facial features from the image using detected landmarks.

        :param img: Input frame from the webcam.
        :type img: torch.Tensor
        :param face_landmarks: Detected facial landmarks.
        :return: Preprocessed face, eye, and face grid tensors for model inference.
        :rtype: tuple
        """
        h, w, _ = img.shape
        landmarks = [(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks.landmark]

        # Bounding boxes for eyes and face
        left_eye_bbox = get_bounding_box(LEFT_EYE, landmarks, SCREEN_WIDTH, SCREEN_HEIGHT, x_margin=self.margin, y_margin=self.margin)
        right_eye_bbox = get_bounding_box(RIGHT_EYE, landmarks, SCREEN_WIDTH, SCREEN_HEIGHT, x_margin=self.margin, y_margin=self.margin)
        face_bbox = get_bounding_box(FACE_OVAL, landmarks, SCREEN_WIDTH, SCREEN_HEIGHT, x_margin=self.margin, y_margin=self.margin)

        # Preprocess regions of interest
        left_eye_roi = preprocess_roi(img[left_eye_bbox[1]:left_eye_bbox[3], left_eye_bbox[0]:left_eye_bbox[2]])
        right_eye_roi = preprocess_roi(img[right_eye_bbox[1]:right_eye_bbox[3], right_eye_bbox[0]:right_eye_bbox[2]])
        face_roi = preprocess_roi(img[face_bbox[1]:face_bbox[3], face_bbox[0]:face_bbox[2]])

        # Generate inputs for the model
        match self.mp:
            case "itracker_mpiiface.tar":
                face_input = torch.tensor(face_roi[0], dtype=torch.float32).permute(2, 0, 1).sub(self.faceMean).to(self.device)
                left_eye_input = torch.tensor(left_eye_roi[0], dtype=torch.float32).permute(2, 0, 1).sub(self.eyeLeftMean).to(self.device)
                right_eye_input = torch.tensor(right_eye_roi[0], dtype=torch.float32).permute(2, 0, 1).sub(self.eyeRightMean).to(self.device)
                
                face_input = face_input.unsqueeze(0)
                left_eye_input = left_eye_input.unsqueeze(0)
                right_eye_input = right_eye_input.unsqueeze(0)
                
            case "itracker_baseline.tar":
                left_eye_input = torch.tensor(left_eye_roi, dtype=torch.float32).sub(self.eyeLeftMean).permute(0, 3, 1, 2).to(self.device)
                right_eye_input = torch.tensor(right_eye_roi, dtype=torch.float32).sub(self.eyeRightMean).permute(0, 3, 1, 2).to(self.device)
                face_input = torch.tensor(face_roi, dtype=torch.float32).sub(self.faceMean).permute(0, 3, 1, 2).to(self.device)

            case _:
                raise ValueError("Invalid model_path")

        face_grid = generate_face_grid(face_bbox, img.shape)
        face_grid_input = torch.tensor(face_grid, dtype=torch.float32).view(1, -1).to(self.device)

        return face_input, left_eye_input, right_eye_input, face_grid_input

    def filter_gaze_pixels(self, gaze_x_px: float, gaze_y_px: float, timestamp: float) -> tuple[float, float]:
        """
        Apply One Euro filtering in pixel space.

        :param gaze_x_px: X gaze coordinate in pixels
        :param gaze_y_px: Y gaze coordinate in pixels
        :param timestamp: Timestamp in seconds
        :return: Filtered gaze coordinates in pixels
        """
        filtered_x = float(self.gaze_filter_x.filter(float(gaze_x_px), timestamp))
        filtered_y = float(self.gaze_filter_y.filter(float(gaze_y_px), timestamp))
        return filtered_x, filtered_y
    
    def reset_gaze_filters(self) -> None:
        """
        Reset One Euro filters to their default state.
        Useful when calibration restarts or when filtering is toggled.
        """
        self.gaze_filter_x = OneEuroFilter(
            freq=30,
            mincutoff=1.5,
            beta=0.02,
            dcutoff=1.0
        )
        self.gaze_filter_y = OneEuroFilter(
            freq=30,
            mincutoff=1.5,
            beta=0.02,
            dcutoff=1.0
        )
    
    def predict_gaze(self, face_input: torch.Tensor, left_eye_input: torch.Tensor,
                           right_eye_input: torch.Tensor, face_grid_input: torch.Tensor,) -> tuple[float, float]:
        """
        Predicts the gaze direction based on the input features.

        :param face_input: Processed face image tensor.
        :type face_input: torch.Tensor
        :param left_eye_input: Processed left eye image tensor.
        :type left_eye_input: torch.Tensor
        :param right_eye_input: Processed right eye image tensor.
        :type right_eye_input: torch.Tensor
        :param face_grid_input: Face grid tensor representing spatial positioning.
        :type face_grid_input: torch.Tensor
        :return: Tuple containing gaze coordinates
        :rtype: tuple[float, float]
        """
        with torch.no_grad():
            gaze_prediction = self.model(
                face_input, left_eye_input, right_eye_input, face_grid_input
            )
            gaze_x, gaze_y = gaze_prediction.cpu().numpy().flatten()

            self.logger.log_data(gaze_x, gaze_y)

            return float(gaze_x), float(gaze_y)


    def _draw_loading_frame(self, angle_deg: float) -> np.ndarray:
        """
        Draw a white fullscreen loading screen with a spinning indicator.

        :param angle_deg: Current rotation angle of the spinner in degrees.
        :type angle_deg: float
        :return: Rendered loading frame.
        :rtype: np.ndarray
        """
        frame = np.ones((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8) * 255

        cx, cy = MID_X, MID_Y
        radius = 28
        orbit = 42

        theta = np.deg2rad(angle_deg)
        dot_x = int(cx + orbit * np.cos(theta))
        dot_y = int(cy + orbit * np.sin(theta))

        cv2.putText(
            frame,
            "Calibration in progress...",
            (MID_X - 220, MID_Y - 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        cv2.circle(frame, (cx, cy), radius, (0, 0, 0), 2)
        cv2.circle(frame, (dot_x, dot_y), 8, (0, 0, 0), -1)

        return frame


    def _show_loading_screen(self, duration_sec: float = 0.1, window_name: str | None = None) -> None:
        """
        Display a temporary white loading screen with a spinner animation.

        :param duration_sec: Duration in seconds.
        :type duration_sec: float
        :param window_name: Target OpenCV window name. Defaults to self.window_name.
        :type window_name: str | None
        """
        if window_name is None:
            window_name = self.window_name

        start = time.perf_counter()
        angle = 0.0

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while (time.perf_counter() - start) < duration_sec:
            frame = self._draw_loading_frame(angle)
            cv2.imshow(window_name, frame)
            cv2.waitKey(1)
            angle = (angle + 18) % 360

    def select_gender(self):
                """Full-screen choice: click a half or press W / M. Q cancels."""
                win = self.window_name
                cv2.namedWindow(win, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                choice = {"value": None}
    
                def on_mouse(event, x, y, flags, param):
                    if event == cv2.EVENT_LBUTTONDOWN:
                        choice["value"] = "women" if x < SCREEN_WIDTH // 2 else "men"
    
                cv2.setMouseCallback(win, on_mouse)
    
                while choice["value"] is None:
                    frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 255, dtype=np.uint8)
                    half = SCREEN_WIDTH // 2
                    cv2.rectangle(frame, (40, 120), (half - 20, SCREEN_HEIGHT - 120), (235, 225, 245), -1)
                    cv2.rectangle(frame, (half + 20, 120), (SCREEN_WIDTH - 40, SCREEN_HEIGHT - 120), (245, 235, 220), -1)
                    cv2.putText(frame, "Choose clothing category (click or press key)", (40, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
                    cv2.putText(frame, "WOMEN  (W)", (half // 2 - 130, SCREEN_HEIGHT // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
                    cv2.putText(frame, "MEN  (M)", (half + half // 2 - 110, SCREEN_HEIGHT // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
                    cv2.imshow(win, frame)
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("w"), ord("W")):
                        choice["value"] = "women"
                    elif key in (ord("m"), ord("M")):
                        choice["value"] = "men"
                    elif key in (ord("q"), ord("Q")):
                        break
    
                cv2.setMouseCallback(win, lambda *a: None)
                return choice["value"]
        
    def _show_message(self, text, ms=1):
        frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 255, dtype=np.uint8)
        cv2.putText(frame, text, (MID_X - 380, MID_Y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(ms)
    def _show_generation_progress(self, done_paths, total=10, current=None,
                                  title="Generating new designs"):
        """Grid of offspring; finished images appear one by one."""
        frame = np.full((SCREEN_HEIGHT, SCREEN_WIDTH, 3), 255, dtype=np.uint8)
        cols, rows, gap, header, footer = 5, 2, 14, 88, 40
        cw = (SCREEN_WIDTH - gap * (cols + 1)) // cols
        ch = (SCREEN_HEIGHT - header - footer - gap * (rows + 1)) // rows

        cv2.putText(frame, f"{title}: {len(done_paths)}/{total}", (20, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)

        for i in range(total):
            r, c = divmod(i, cols)
            x1 = gap + c * (cw + gap)
            y1 = header + gap + r * (ch + gap)
            x2, y2 = x1 + cw, y1 + ch
            cv2.rectangle(frame, (x1, y1), (x2, y2), (238, 238, 238), -1)

            if i < len(done_paths):
                img = cv2.imread(str(done_paths[i]))
                if img is not None:
                    box_w, box_h = cw - 12, ch - 40
                    ih, iw = img.shape[:2]
                    s = min(box_w / iw, box_h / ih)
                    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
                    small = cv2.resize(img, (nw, nh))
                    ox = x1 + (cw - nw) // 2
                    oy = y1 + 6
                    frame[oy:oy + nh, ox:ox + nw] = small
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 150, 0), 3)
                cv2.putText(frame, f"Offspring {i + 1}", (x1 + 8, y2 - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            elif i == current:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 145, 0), 3)
                cv2.putText(frame, "Generating...", (x1 + 12, y1 + ch // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)
    def run(self, webcam: cv2.VideoCapture) -> None:
        """
        Runs the gaze tracking loop, capturing frames and processing gaze estimation.
        Performs calibration and fine-tuning before running the tracking.

        :param webcam: OpenCV VideoCapture object.
        :type webcam: cv2.VideoCapture
        """
        

       
        
        calibration_dataset = self.calibration.run_calibration(webcam)
        
        print("\nFine-tuning the model with calibration data...")

        print("\n========== CALIBRATION DEBUG ==========")
        print("Dataset type:", type(calibration_dataset))
        print("Dataset size:", len(calibration_dataset))
        print("======================================\n")

        if len(calibration_dataset) == 0:
            raise RuntimeError(
                "Calibration failed: no training samples were collected. "
                "Check the calibration data collection process."
            )

        done_event = threading.Event()
        result_holder = {}

        def worker():
            try:
                self.train(calibration_dataset, epochs=EPOCH, learning_rate=LR, batch_size=BATCH_SIZE)
                mean_error, std_error = self.calibration.evaluate_calibration_accuracy()
                result_holder["mean_error"] = mean_error
                result_holder["std_error"] = std_error
                result_holder["error"] = None
            except Exception as e:
                result_holder["error"] = e
            finally:
                done_event.set()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        self._show_loading_until_done(done_event)

        if result_holder.get("error") is not None:
            raise result_holder["error"]

        mean_error = result_holder.get("mean_error", 0.0)
        std_error = result_holder.get("std_error", 0.0)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        fullscreen = True
        self.gender = self.select_gender()
        if self.gender is None:
            print("[EvoDigitalMirror] No gender selected. Exiting.")
            cv2.destroyAllWindows()
            return
        print(f"[EvoDigitalMirror] Selected category: {self.gender}")

        gaze_x_px, gaze_y_px = MID_X, MID_Y

        self.reset_gaze_filters()
        tuner = OneEuroTuner(window_name="EvoDigitalMirror Controls")

        start_time = time.perf_counter()
        
        #modification starts here
        
        # ---------------- DYNAMIC SHOPPING INTERFACE SETUP ----------------

        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../..")
        )
        asset_dir = os.path.join(project_root, "shopping_assets")

        

        # Load every supported image in shopping_assets. Natural sorting keeps
        # dress2 before dress10. Generated offspring images are also included.
        supported_extensions = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}

        def natural_sort_key(path):
            name = os.path.basename(path).lower()
            return [
                int(part) if part.isdigit() else part
                for part in re.split(r"(\d+)", name)
            ]

        # --------------------------------------------------
        # INITIAL GALLERY: IMAGE DISCOVERY AND LOADING
        # --------------------------------------------------

        def list_images(folder):
            if not os.path.isdir(folder):
                return []

            return [
                os.path.join(folder, name)
                for name in os.listdir(folder)
                if os.path.splitext(name)[1].lower() in supported_extensions
                and not name.startswith(".")
            ]


        def load_image_unicode(image_path):
            """Unicode-safe image loading for Windows."""
            try:
                with open(image_path, "rb") as file:
                    image_bytes = file.read()

                if not image_bytes:
                    return None

                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                return cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            except (OSError, ValueError, cv2.error) as error:
                print(f"[IMAGE ERROR] {repr(image_path)}")
                print(f"[DETAILS] {error}")
                return None


        # Prefer gender-specific images.
        gallery_dir = os.path.join(asset_dir, self.gender)
        dress_files = list_images(gallery_dir)

        if not dress_files:
            print(
                f"[EvoDigitalMirror] No images in {gallery_dir}; "
                f"falling back to {asset_dir}"
            )
            gallery_dir = asset_dir
            dress_files = list_images(gallery_dir)

        if not dress_files:
            raise FileNotFoundError(
                f"No supported images found in {gallery_dir}"
            )

        dress_files.sort(key=natural_sort_key)

        # Preserve the complete original gallery for future use.
        base_files = list(dress_files)

        MAX_DESIGNS = 40

        if len(dress_files) > MAX_DESIGNS:
            dress_files = random.sample(dress_files, MAX_DESIGNS)

        random.shuffle(dress_files)

        print(
            f"\n[EvoDigitalMirror] Initial exploration gallery: "
            f"{len(dress_files)} original clothing images"
        )

        # Load images and keep paths aligned with image arrays.
        dress_images = []
        valid_dress_files = []

        for image_path in dress_files:
            image = load_image_unicode(image_path)

            if image is None:
                print(f"[WARNING] Skipping unreadable image: {image_path}")
                continue

            dress_images.append(image)
            valid_dress_files.append(image_path)

        dress_files = valid_dress_files

        if len(dress_images) < 10:
            raise RuntimeError(
                f"At least 10 readable images are required. "
                f"Only {len(dress_images)} were loaded."
            )

        TOTAL_DRESSES = len(dress_images)

        print(
            f"[EvoDigitalMirror] Successfully loaded "
            f"{TOTAL_DRESSES} clothing images."
        )


        TOTAL_DRESSES = len(dress_images)
        PAGE_SIZE = 10
        GRID_COLUMNS = 5
        GRID_ROWS = 2
        PAGE_COUNT = (TOTAL_DRESSES + PAGE_SIZE - 1) // PAGE_SIZE

        current_page = 0
        current_dress = None

        # Dwell is stored against the global dress number, not the page slot.
        # Thus changing pages never resets any design's accumulated dwell time.
        dwell_times = {
            dress_id: 0.0 for dress_id in range(1, TOTAL_DRESSES + 1)
        }

        # Each page receives its own minimum viewing budget. For 30 images,
        # the user must spend at least 30 seconds on each of the three pages.
        OBSERVATION_SECONDS_PER_PAGE = 30.0
        page_view_times = {page: 0.0 for page in range(PAGE_COUNT)}
        last_frame_time = time.perf_counter()
        previous_frame_valid = False

        selection_finished = False
        selected_dresses = []
        selected_image_paths = []

        GAP = 14
        HEADER_HEIGHT = 88
        FOOTER_HEIGHT = 82

        card_width = (SCREEN_WIDTH - GAP * (GRID_COLUMNS + 1)) // GRID_COLUMNS
        card_height = (
            SCREEN_HEIGHT - HEADER_HEIGHT - FOOTER_HEIGHT
            - GAP * (GRID_ROWS + 1)
        ) // GRID_ROWS

        def build_page_regions(page_index):
            """Return screen rectangles keyed by global dress number."""
            regions = {}
            first_index = page_index * PAGE_SIZE
            last_index = min(first_index + PAGE_SIZE, TOTAL_DRESSES)

            for image_index in range(first_index, last_index):
                page_slot = image_index - first_index
                row = page_slot // GRID_COLUMNS
                col = page_slot % GRID_COLUMNS

                x1 = GAP + col * (card_width + GAP)
                y1 = HEADER_HEIGHT + GAP + row * (card_height + GAP)
                x2 = x1 + card_width
                y2 = y1 + card_height
                global_dress_id = image_index + 1
                regions[global_dress_id] = (x1, y1, x2, y2)

            return regions

        dress_regions = build_page_regions(current_page)

        def draw_dress_image(canvas, image, x1, y1, x2, y2):
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            img_h, img_w = image.shape[:2]
            scale = min(box_w / img_w, box_h / img_h)
            new_w = max(1, int(img_w * scale))
            new_h = max(1, int(img_h * scale))
            resized = cv2.resize(image, (new_w, new_h))
            offset_x = x1 + (box_w - new_w) // 2
            offset_y = y1 + (box_h - new_h) // 2
            canvas[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

        def detect_dress(x, y):
            for dress_id, (x1, y1, x2, y2) in dress_regions.items():
                if x1 <= x < x2 and y1 <= y < y2:
                    return dress_id
            return None

        print(f"[EvoDigitalMirror] Loaded {TOTAL_DRESSES} designs from {asset_dir}")
        print(
            f"[EvoDigitalMirror] {PAGE_COUNT} page(s), {PAGE_SIZE} designs per page, "
            f"minimum {OBSERVATION_SECONDS_PER_PAGE:.0f} seconds per page."
        )

        # ----------------------------------------------------------
        #Modification ends here

        with mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1) as face_mesh:
            while True:
                frame_now = time.perf_counter()
                frame_dt = frame_now - last_frame_time
                last_frame_time = frame_now
                if not selection_finished:
                    page_view_times[current_page] += min(frame_dt, 0.1)
                frame_valid = False
                page_changed = False
                current_dress = None

                success, img = webcam.read()
                if not success:
                    print("Error reading from the webcam.")
                    break

                tuner.update_filters(self.gaze_filter_x, self.gaze_filter_y)

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_mp = face_mesh.process(img_rgb)

                # Estimate gaze when a face is present. Rendering and keyboard
                # handling happen outside this block, so page navigation still
                # works even if MediaPipe temporarily loses the face.
                if img_mp.multi_face_landmarks:
                    face_landmarks = img_mp.multi_face_landmarks[0]
                    face_input, left_eye_input, right_eye_input, face_grid_input = self.extract_features(
                        img, face_landmarks, SCREEN_WIDTH, SCREEN_HEIGHT
                    )
                    gaze_x, gaze_y = self.predict_gaze(
                        face_input, left_eye_input, right_eye_input, face_grid_input
                    )

                    match self.mp:
                        case "itracker_mpiiface.tar":
                            gx_px, gy_px = denormalized_MPIIFaceGaze(
                                gaze_x, gaze_y, SCREEN_WIDTH, SCREEN_HEIGHT
                            )
                        case "itracker_baseline.tar":
                            gx_px, gy_px = gaze_cm_to_pixels(
                                gaze_x, gaze_y, SCREEN_WIDTH, SCREEN_HEIGHT
                            )
                        case _:
                            raise ValueError("invalid model_path")

                    timestamp = time.perf_counter() - start_time
                    if self.gaze_filtered:
                        gaze_x_px, gaze_y_px = self.filter_gaze_pixels(
                            gx_px, gy_px, timestamp
                        )
                    else:
                        gaze_x_px, gaze_y_px = gx_px, gy_px

                    frame_valid = True
                    cx = int(np.clip(gaze_x_px, 0, SCREEN_WIDTH - 1))
                    cy = int(np.clip(gaze_y_px, 0, SCREEN_HEIGHT - 1))
                    current_dress = detect_dress(cx, cy)

                    # Count dwell only for a valid gaze on a currently visible
                    # design. The dictionary key is the global dress ID.
                    if (
                        not selection_finished
                        and previous_frame_valid
                        and current_dress is not None
                    ):
                        dwell_times[current_dress] += min(frame_dt, 0.1)
                else:
                    cx, cy = int(MID_X), int(MID_Y)

                # ---------------- DYNAMIC DESIGN GALLERY ----------------
                white_bg = np.full(
                    (SCREEN_HEIGHT, SCREEN_WIDTH, 3), 255, dtype=np.uint8
                )

                cv2.putText(
                    white_bg,
                    "GAZE CONTROLLED DRESS SHOPPING",
                    (20, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 0),
                    2,
                )
                cv2.putText(
                    white_bg,
                    f"DESIGNS: {TOTAL_DRESSES}  |  PAGE {current_page + 1}/{PAGE_COUNT}",
                    (20, 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (70, 70, 70),
                    1,
                )

                for dress_id, (x1, y1, x2, y2) in dress_regions.items():
                    cv2.rectangle(white_bg, (x1, y1), (x2, y2), (238, 238, 238), -1)

                    draw_dress_image(
                        white_bg,
                        dress_images[dress_id - 1],
                        x1 + 6,
                        y1 + 6,
                        x2 - 6,
                        y2 - 48,
                    )

                    cv2.putText(
                        white_bg,
                        f"Dress {dress_id}",
                        (x1 + 8, y2 - 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 0, 0),
                        1,
                    )
                    cv2.putText(
                        white_bg,
                        f"Dwell {dwell_times[dress_id]:.1f}s",
                        (x1 + 8, y2 - 9),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (40, 40, 40),
                        1,
                    )

                    if current_dress == dress_id and frame_valid:
                        cv2.rectangle(
                            white_bg, (x1, y1), (x2, y2), (255, 145, 0), 4
                        )

                if frame_valid:
                    cv2.circle(white_bg, (cx, cy), 12, (0, 0, 255), -1)
                    cv2.putText(
                        white_bg,
                        f"Gaze: ({cx}, {cy})",
                        (SCREEN_WIDTH - 250, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (0, 0, 0),
                        1,
                    )

                current_page_remaining = max(
                    0.0,
                    OBSERVATION_SECONDS_PER_PAGE - page_view_times[current_page],
                )
                completed_pages = sum(
                    seconds >= OBSERVATION_SECONDS_PER_PAGE
                    for seconds in page_view_times.values()
                )
                all_pages_complete = completed_pages == PAGE_COUNT


                if all_pages_complete:
                    status = "All pages viewed - preparing global top-10 selection..."

                elif page_view_times[current_page] >= OBSERVATION_SECONDS_PER_PAGE:
                    if current_page < PAGE_COUNT - 1:
                        current_page += 1
                        dress_regions = build_page_regions(current_page)
                        page_changed = True
                        current_dress = None

                        status = (
                            f"Page {current_page + 1}/{PAGE_COUNT} | "
                            f"30 seconds observation required"
                        )
                    else:
                        status = "Completing final page..."

                else:
                    status = (
                        f"Page {current_page + 1}: "
                        f"{current_page_remaining:.1f}s left | "
                        f"Pages completed: {completed_pages}/{PAGE_COUNT}"
                    )


                cv2.putText(
                    white_bg,
                    status,
                    (20, SCREEN_HEIGHT - 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    1,
                )
                cv2.putText(
                    white_bg,
                    "LEFT/RIGHT or P/N: change page     Q: quit     ESC: fullscreen",
                    (20, SCREEN_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (80, 80, 80),
                    1,
                )

                cv2.imshow(self.window_name, white_bg)

                # waitKeyEx supports extended arrow-key codes on Windows.
                key = cv2.waitKeyEx(1)
                key_ascii = key & 0xFF if key >= 0 else -1

                if key_ascii in (ord("q"), ord("Q")):
                    print("[EvoDigitalMirror] User quit the gallery.")
                    break

                
                elif key_ascii == 27:
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        self.window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                    )

                # Remember whether this frame had a valid gaze. Resetting this
                # after a page change prevents the transition interval from
                # being incorrectly credited to a design on the new page.
                previous_frame_valid = frame_valid and not page_changed

                # Select the ten highest-dwell designs across the WHOLE folder.
                if all_pages_complete:
                    ranked_dresses = sorted(
                        dwell_times.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    selected_dresses = [
                        dress_id for dress_id, _ in ranked_dresses[:10]
                    ]
                    selection_finished = True
                    selected_image_paths = [
                        dress_files[dress_id - 1]
                        for dress_id in selected_dresses
                    ]

                    print("\n========== GLOBAL TOP 10 DESIGNS ==========")
                    for rank, dress_id in enumerate(selected_dresses, start=1):
                        print(
                            f"{rank:02d}. Dress {dress_id} | "
                            f"{os.path.basename(dress_files[dress_id - 1])} | "
                            f"Dwell: {dwell_times[dress_id]:.2f}s"
                        )
                    print("===========================================")

                    # Keep the top-10 results page open until Q is pressed.
                    result_page = 0
                    result_page_count = (
                        len(selected_dresses) + PAGE_SIZE - 1
                    ) // PAGE_SIZE
                    results_end = time.perf_counter() + 5.0                    
                    while True:
                        results_bg = np.full(
                            (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
                            255,
                            dtype=np.uint8,
                        )
                        cv2.putText(
                            results_bg,
                            "TOP 10 INITIAL CANDIDATE SOLUTIONS",
                            (20, 48),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 0, 0),
                            2,
                        )
                        cv2.putText(
                            results_bg,
                            f"RESULTS PAGE {result_page + 1}/{result_page_count}",
                            (20, 78),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (70, 70, 70),
                            1,
                        )

                        first_result = result_page * PAGE_SIZE
                        visible_results = selected_dresses[
                            first_result:first_result + PAGE_SIZE
                        ]

                        for slot, dress_id in enumerate(visible_results):
                            row = slot // GRID_COLUMNS
                            col = slot % GRID_COLUMNS
                            x1 = GAP + col * (card_width + GAP)
                            y1 = HEADER_HEIGHT + GAP + row * (card_height + GAP)
                            x2 = x1 + card_width
                            y2 = y1 + card_height

                            cv2.rectangle(
                                results_bg, (x1, y1), (x2, y2),
                                (225, 245, 225), -1
                            )
                            cv2.rectangle(
                                results_bg, (x1, y1), (x2, y2),
                                (0, 150, 0), 3
                            )
                            rank = first_result + slot + 1
                            cv2.putText(
                                results_bg,
                                f"RANK {rank} | DRESS {dress_id}",
                                (x1 + 8, y1 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.43,
                                (0, 90, 0),
                                1,
                            )
                            draw_dress_image(
                                results_bg,
                                dress_images[dress_id - 1],
                                x1 + 6,
                                y1 + 26,
                                x2 - 6,
                                y2 - 40,
                            )
                            cv2.putText(
                                results_bg,
                                f"Dwell: {dwell_times[dress_id]:.2f}s",
                                (x1 + 8, y2 - 12),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.42,
                                (0, 0, 0),
                                1,
                            )

                        cv2.putText(
                            results_bg,
                            "Pages change automatically     Q: quit",
                            (20, SCREEN_HEIGHT - 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.43,
                            (80, 80, 80),
                            1,
                        )
                        cv2.imshow(self.window_name, results_bg)

                        result_key = cv2.waitKeyEx(30)
                        if time.perf_counter() >= results_end:
                            break
                        result_ascii = result_key & 0xFF if result_key >= 0 else -1

                        if result_ascii in (ord("q"), ord("Q")):
                            break
                        elif (
                            result_ascii in (ord("n"), ord("N"))
                            or result_key in (83, 2555904, 65363)
                        ):
                            result_page = min(result_page + 1, result_page_count - 1)
                        elif (
                            result_ascii in (ord("p"), ord("P"))
                            or result_key in (81, 2424832, 65361)
                        ):
                            result_page = max(result_page - 1, 0)

                    break  # Exit the webcam loop after the results page closes.
        
        
                
            # ============================================================
            # STAGE 2: GENOTYPE FORMATION
            # ============================================================

            print("\n========== GENOTYPE FORMATION ==========")

            if len(selected_image_paths) != 10:
                raise RuntimeError(
                    f"Expected 10 selected images, got {len(selected_image_paths)}"
                )

            encoded_population = []

            for index, image_path in enumerate(selected_image_paths):

                print(f"\nEncoding Parent {index + 1}: {image_path}")

                result = encode_image(image_path, gender=self.gender)

                encoded_population.append(result)

                print("Attributes:", result["attributes"])
                print("Genotype:", result["genotype"])


            parent_population = [
                item["genotype"]
                for item in encoded_population
            ]

            print("\nInitial population encoded successfully.")
            
            # Cumulative attention across the entire evolutionary process.
            # Include the initial gallery attention for the selected 10 parents.
            score_memory = {
                dress_files[dress_id - 1]: float(dwell_times[dress_id])
                for dress_id in selected_dresses
            }

            attention_history = []

            for dress_id in selected_dresses:
                image_path = dress_files[dress_id - 1]
                initial_dwell = float(dwell_times[dress_id])

                attention_history.append({
                    "generation": 0,
                    "image_path": image_path,
                    "origin": "initial_gallery",
                    "dwell_seconds": initial_dwell,
                    "cumulative_dwell_seconds": initial_dwell
                })

            print("[EvoDigitalMirror] Initial attention scores carried into evolution.")

        for generation in range(1, NUM_GENERATIONS + 1):
            print(f"\n########## GENERATION {generation} / {NUM_GENERATIONS} ##########")
        
            # ============================================================
            # STAGE 3: DIFFERENTIAL EVOLUTION
            # ============================================================
            

            print("\n========== DIFFERENTIAL EVOLUTION ==========")

            offspring_population = evolve_population(
                parent_population,
                F=0.5,
                CR=0.7
            )

            print(f"Generated {len(offspring_population)} offspring genotypes.")

            for index, child in enumerate(offspring_population):
                print(f"Offspring {index + 1}:")
                display_genotype(index + 1, child, gender=self.gender);


            # ============================================================
            # STAGE 4: IMAGE GENERATION
            # ============================================================

            print("\n========== OFFSPRING IMAGE GENERATION ==========")

            offspring_image_paths = []

            for index, offspring_genotype in enumerate(offspring_population):

                generated_dir = os.path.join(project_root, "generated_offspring")
                os.makedirs(generated_dir, exist_ok=True)
                gen_dir = os.path.join(asset_dir, "generated", self.gender)
                os.makedirs(gen_dir, exist_ok=True)
                output_path = os.path.join(gen_dir, f"gen{generation}_offspring_{index + 1}.png")

                print(f"\nGenerating offspring {index + 1}...")
                self._show_message(f"Generating new designs {index + 1}/10 ...")
                self._show_generation_progress(offspring_image_paths, current=len(offspring_image_paths))
                generate_offspring_image(
                    offspring_genotype,
                    output_path=output_path,
                    gender=self.gender
                )
                intended = decode_genotype(
                    offspring_genotype,
                    gender=self.gender
                )

                seen = encode_image(
                    output_path,
                    gender=self.gender
                )["attributes"]

                hits = sum(
                    intended[f] == seen[f]
                    for f in FEATURE_SCHEMAS[self.gender]
)
                print(f"[check] attribute match: {hits}/6")
                self._show_generation_progress(offspring_image_paths)
                offspring_image_paths.append(output_path)

                print(f"Saved: {output_path}")

            self._show_generation_progress(offspring_image_paths, title="All new designs ready")
            cv2.waitKey(2000)
            print("\n========== GENERATION COMPLETE ==========")
            print("Parents:", len(parent_population))
            print("Offspring:", len(offspring_population))
            print("Generated images:", len(offspring_image_paths))
            
            
            
            # ============================================================
            # STAGE 5: PARENT-OFFSPRING EVALUATION
            # ============================================================

            print("\n========== PARENT-OFFSPRING EVALUATION ==========")

            evaluator = OffspringEvaluator(
                parent_paths=selected_image_paths,
                offspring_paths=offspring_image_paths,
                screen_width=SCREEN_WIDTH,
                screen_height=SCREEN_HEIGHT,
            )

            evaluator.start()

            
            eval_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
            self.reset_gaze_filters()      # filter timestamps are stale after generation
            for _ in range(10):            # drop webcam frames buffered during generation
                webcam.read()
            start_time = time.perf_counter()
            evaluation_start = time.perf_counter()

            evaluation_window = "EvoDigitalMirror - Parent vs Offspring"

            # Create an independent comparison window.
            cv2.namedWindow(
                evaluation_window,
                cv2.WINDOW_NORMAL
            )
            cv2.setWindowProperty(evaluation_window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

            cv2.resizeWindow(
                evaluation_window,
                1600,
                900
            )

            cv2.moveWindow(
                evaluation_window,
                100,
                50
            )

            print("[EvoDigitalMirror] Mixed design gallery evaluation started.")
            print("[EvoDigitalMirror] Look naturally at the clothing designs.")
            print("[EvoDigitalMirror] Parent and offspring identities are hidden.")
            print("[EvoDigitalMirror] Press Q to finish evaluation early.")

            
            while time.perf_counter() - evaluation_start < EVALUATION_SECONDS:

                success, img = webcam.read()

                if not success:
                    print("[EvoDigitalMirror] Webcam read failed.")
                    break

                img_rgb = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                img_mp = eval_mesh.process(img_rgb)

                frame_valid = False

                if img_mp.multi_face_landmarks:

                    face_landmarks = img_mp.multi_face_landmarks[0]

                    face_input, left_eye_input, right_eye_input, face_grid_input = (
                        self.extract_features(
                            img,
                            face_landmarks,
                            SCREEN_WIDTH,
                            SCREEN_HEIGHT
                        )
                    )

                    gaze_x, gaze_y = self.predict_gaze(
                        face_input,
                        left_eye_input,
                        right_eye_input,
                        face_grid_input
                    )

                    match self.mp:

                        case "itracker_mpiiface.tar":

                            gx_px, gy_px = denormalized_MPIIFaceGaze(
                                gaze_x,
                                gaze_y,
                                SCREEN_WIDTH,
                                SCREEN_HEIGHT
                            )

                        case "itracker_baseline.tar":

                            gx_px, gy_px = gaze_cm_to_pixels(
                                gaze_x,
                                gaze_y,
                                SCREEN_WIDTH,
                                SCREEN_HEIGHT
                            )

                        case _:
                            raise ValueError("Invalid model_path")

                    timestamp = time.perf_counter() - start_time

                    if self.gaze_filtered:

                        gaze_x_px, gaze_y_px = self.filter_gaze_pixels(
                            gx_px,
                            gy_px,
                            timestamp
                        )

                    else:

                        gaze_x_px, gaze_y_px = gx_px, gy_px

                    screen_x = int(
                        np.clip(gaze_x_px, 0, SCREEN_WIDTH - 1)
                    )

                    screen_y = int(
                        np.clip(gaze_y_px, 0, SCREEN_HEIGHT - 1)
                    )

                    frame_valid = True

                # Update gaze dwell time.
                if frame_valid:

                    evaluator.update_gaze(
                        screen_x,
                        screen_y
                    )

                else:

                    evaluator.update_gaze(
                        None,
                        None
                    )

                # Render all 20 designs in the randomized gallery..
                panel = evaluator.render_panel()

                elapsed = time.perf_counter() - evaluation_start

                remaining = max(
                    0.0,
                    EVALUATION_SECONDS - elapsed
                )

                cv2.putText(
                    panel,
                    f"Evaluation time remaining: {remaining:.1f}s",
                    (SCREEN_WIDTH - 450, SCREEN_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.imshow(
                    evaluation_window,
                    panel
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    print("[EvoDigitalMirror] Evaluation stopped manually.")
                    break

            
            print("\n[EvoDigitalMirror] Gaze evaluation finished.")
            eval_mesh.close()
            print("Total dwell recorded:", round(sum(evaluator.dwell_times.values()), 2), "s")

            # ============================================================
            # STAGE 6: SURVIVOR SELECTION
            # ============================================================

            print("\n========== SURVIVOR SELECTION ==========")

                        
            # ============================================================
            # STAGE 6: COLLECT GAZE RESULTS
            # ============================================================

            results = evaluator.get_results()
            dwell_times = results["dwell_times"]

            # ============================================================
            # STAGE 7: GLOBAL NSGA-II SELECTION
            # ============================================================

            print("\n========== GLOBAL NSGA-II SELECTION ==========")

            candidates = []

            for i in range(len(parent_population)):

                # Stable internal evaluator IDs:
                # 2*i     = parent i
                # 2*i + 1 = offspring i

                parent_dwell = float(dwell_times[2 * i])
                offspring_dwell = float(dwell_times[2 * i + 1])

                candidates.append({
                    "path": selected_image_paths[i],
                    "genotype": parent_population[i],
                    "dwell": parent_dwell,
                    "origin": "parent"
                })

                candidates.append({
                    "path": offspring_image_paths[i],
                    "genotype": offspring_population[i],
                    "dwell": offspring_dwell,
                    "origin": "offspring"
                })

            # ------------------------------------------------------------
            # Update cumulative attention for every evaluated candidate.
            # ------------------------------------------------------------

            generation_attention = []

            for candidate in candidates:

                image_path = candidate["path"]
                dwell = float(candidate["dwell"])

                score_memory[image_path] = (
                    score_memory.get(image_path, 0.0) + dwell
                )

                record = {
                    "generation": generation,
                    "image_path": image_path,
                    "origin": candidate["origin"],
                    "dwell_seconds": dwell,
                    "cumulative_dwell_seconds": score_memory[image_path],
                    "genotype": candidate["genotype"]
                }

                generation_attention.append(record)
                attention_history.append(record)

            # ------------------------------------------------------------
            # Select 10 from all 20 candidates.
            # ------------------------------------------------------------

            selected_indices = nsga2_select(
                candidates,
                population_size=len(parent_population),
                neighbors=3
            )

            next_population = [
                candidates[index]["genotype"]
                for index in selected_indices
            ]

            next_image_paths = [
                candidates[index]["path"]
                for index in selected_indices
            ]

            print("\n[EvoDigitalMirror] Selected next-generation population:")

            for rank, index in enumerate(selected_indices, start=1):

                candidate = candidates[index]

                print(
                    f"{rank:02d}. {candidate['origin']} | "
                    f"Dwell: {candidate['dwell']:.2f}s | "
                    f"Cumulative: "
                    f"{score_memory[candidate['path']]:.2f}s | "
                    f"{os.path.basename(candidate['path'])}"
                )

            # ------------------------------------------------------------
            # Save this generation's complete history.
            # ------------------------------------------------------------

            import json

            runs_dir = os.path.join(project_root, "runs")
            os.makedirs(runs_dir, exist_ok=True)

            generation_report = {
                "generation": generation,
                "population_size": len(parent_population),
                "candidate_count": len(candidates),
                "selection_method": "NSGA-II",
                "objectives": [
                    "maximize_gaze_dwell",
                    "maximize_design_novelty"
                ],
                "candidates": candidates,
                "attention_records": generation_attention,
                "selected_indices": selected_indices,
                "next_population": next_population,
                "next_image_paths": next_image_paths
            }

            generation_file = os.path.join(
                runs_dir,
                f"gen{generation}.json"
            )

            with open(generation_file, "w", encoding="utf-8") as f:
                json.dump(generation_report, f, indent=2)

            print(f"[EvoDigitalMirror] Generation report saved: {generation_file}")

            # ------------------------------------------------------------
            # Carry survivors into the next generation.
            # ------------------------------------------------------------

            parent_population = next_population
            selected_image_paths = next_image_paths

            print(
                f"[EvoDigitalMirror] Generation {generation} completed. "
                f"Next parent population: {len(parent_population)}"
            )


            print("\n========== UPDATED POPULATION ==========")

            for i in range(len(parent_population)):

                print(f"\nIndividual {i + 1}")

                print(
                    f"Image: {selected_image_paths[i]}"
                )

                print(
                    f"Genotype: {parent_population[i]}"
                )

            print("\nPopulation update completed.")
            
            # ============================================================
            # STAGE 8: DISPLAY UPDATED POPULATION
            # ============================================================

            print("\n========== DISPLAYING UPDATED POPULATION ==========")

            DISPLAY_WIDTH = 1400
            DISPLAY_HEIGHT = 850

            columns = 5
            rows = 2

            cell_width = DISPLAY_WIDTH // columns
            cell_height = DISPLAY_HEIGHT // rows

            population_canvas = np.zeros(
                (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),
                dtype=np.uint8
            )

            population_canvas[:] = (35, 35, 35)

            for i, image_path in enumerate(selected_image_paths):

                image = load_image_unicode(image_path)

                if image is None:

                    print(
                        f"[WARNING] Could not load image: {image_path}"
                    )

                    continue

                row = i // columns
                col = i % columns

                x_start = col * cell_width
                y_start = row * cell_height

                title_height = 40

                available_width = cell_width - 20
                available_height = cell_height - title_height - 20

                image = cv2.resize(
                    image,
                    (available_width, available_height),
                    interpolation=cv2.INTER_AREA
                )

                x = x_start + 10
                y = y_start + title_height

                population_canvas[
                    y:y + available_height,
                    x:x + available_width
                ] = image

                cv2.putText(
                    population_canvas,
                    f"Individual {i + 1}",
                    (x_start + 10, y_start + 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.rectangle(
                    population_canvas,
                    (x_start, y_start),
                    (
                        x_start + cell_width - 2,
                        y_start + cell_height - 2
                    ),
                    (100, 100, 100),
                    1
                )

            population_window = "EvoDigitalMirror - Updated Population"

            # Create another independent window.
            cv2.namedWindow(
                population_window,
                cv2.WINDOW_NORMAL
            )

            cv2.resizeWindow(
                population_window,
                DISPLAY_WIDTH,
                DISPLAY_HEIGHT
            )

            cv2.moveWindow(
                population_window,
                150,
                80
            )

            cv2.imshow(population_window, population_canvas)
            cv2.waitKey(2000)

            print("\nUpdated population displayed.")
        

            cv2.waitKey(2000)

            # Close both evaluation and population windows.
            cv2.destroyWindow(population_window)
            cv2.destroyWindow(evaluation_window)

            cv2.destroyAllWindows()
            

        # ============================================================
        # FINAL RESULTS: RANK THE FINAL POPULATION
        # ============================================================

        print("\n========== FINAL EVO DIGITALMIRROR RESULTS ==========")

        final_ranked = sorted(
            zip(selected_image_paths, parent_population),
            key=lambda item: score_memory.get(item[0], 0.0),
            reverse=True
        )

        final_results = []

        for rank, (image_path, genotype) in enumerate(
            final_ranked,
            start=1
        ):

            attributes = decode_genotype(
                genotype,
                gender=self.gender
            )

            final_results.append({
                "rank": rank,
                "image_path": image_path,
                "cumulative_dwell_seconds": round(
                    score_memory.get(image_path, 0.0), 3
                ),
                "genotype": genotype,
                "attributes": attributes
            })

            print(
                f"{rank:02d}. "
                f"{os.path.basename(image_path)} | "
                f"Attention: "
                f"{score_memory.get(image_path, 0.0):.2f}s"
            )

        # ------------------------------------------------------------
        # Save the final report.
        # ------------------------------------------------------------

        final_report = {
            "total_generations": NUM_GENERATIONS,
            "final_population_size": len(final_results),
            "ranking_basis": "cumulative_gaze_dwell_seconds",
            "selection_method": "NSGA-II",
            "final_population": final_results,
            "all_generation_attention": attention_history
        }

        final_file = os.path.join(
            project_root,
            "runs",
            "final_preference_results.json"
        )

        with open(final_file, "w", encoding="utf-8") as f:
            json.dump(final_report, f, indent=2)

        print(f"\n[EvoDigitalMirror] Final report saved: {final_file}")

        # ============================================================
        # DISPLAY FINAL RANKED GALLERY
        # ============================================================

        DISPLAY_WIDTH = 1400
        DISPLAY_HEIGHT = 850

        columns = 5
        rows = 2

        cell_width = DISPLAY_WIDTH // columns
        cell_height = DISPLAY_HEIGHT // rows

        final_canvas = np.full(
            (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3),
            35,
            dtype=np.uint8
        )

        for index, result in enumerate(final_results):

            image_path = result["image_path"]
            dwell = result["cumulative_dwell_seconds"]

            image = cv2.imread(image_path)

            if image is None:
                print(f"[WARNING] Cannot load final image: {image_path}")
                continue

            row = index // columns
            col = index % columns

            x_start = col * cell_width
            y_start = row * cell_height

            # Preserve the original image aspect ratio.
            max_width = cell_width - 20
            max_height = cell_height - 65

            image_height, image_width = image.shape[:2]

            scale = min(
                max_width / image_width,
                max_height / image_height
            )

            new_width = max(1, int(image_width * scale))
            new_height = max(1, int(image_height * scale))

            resized = cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )

            x = x_start + (cell_width - new_width) // 2
            y = y_start + 45 + (max_height - new_height) // 2

            final_canvas[
                y:y + new_height,
                x:x + new_width
            ] = resized

            cv2.putText(
                final_canvas,
                f"RANK {index + 1}",
                (x_start + 10, y_start + 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                final_canvas,
                f"Attention: {dwell:.2f}s",
                (x_start + 10, y_start + cell_height - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

        final_window = "EvoDigitalMirror - Final Personalized Collection"

        cv2.namedWindow(final_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(final_window, DISPLAY_WIDTH, DISPLAY_HEIGHT)

        while True:

            cv2.imshow(final_window, final_canvas)

            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

        cv2.destroyAllWindows()

        print("\n[EvoDigitalMirror] Evolution completed successfully.")

