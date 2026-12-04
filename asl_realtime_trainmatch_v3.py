"""ASL-HG realtime webcam inference, with reliable crops and safer predictions.

Works with the original training notebook's .keras model and labels.json.
The model includes its own Rescaling(1/255), so webcam pixels MUST remain
in 0..255 float32; do NOT divide by 255 a second time.

Example:
    python asl_realtime_trainmatch_v3.py --model asl_hg_cnn_from_scratch.keras \
        --labels labels.json --hand-model hand_landmarker.task

Controls:
    q             Quit
    a / Enter     Accept currently stable letter into text
    Space         Add a space
    Backspace     Remove the last character
    c             Clear text
    b             Compare background treatments (raw, black, white, blur)
    f             Cycle portrait-training / square-landmark / fixed-central ROI
    + / -         Increase / decrease crop padding or fixed ROI size
    s             Save current CNN input crop to inspect
    m             Toggle webcam mirror; resets temporal state

Optional auto spelling: --auto-commit
    One character is added per continuous hand presentation. Remove your hand
    from view briefly before accepting another character, including repeats.

Important: actual example P1_A_1.jpg from training was 127x194 pixels.
Keras image_dataset_from_directory(..., image_size=(128,128)) stretched this
portrait image to a square. Portrait mode first crops webcam with the SAME
aspect ratio, then stretches the portrait crop to 128x128 to better match
training. This is a TESTABLE hypothesis, not an accuracy guarantee.
For portrait mode use raw background and keep the entire hand in frame.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np


BG_MODES = ("raw", "black", "white", "blur")


@dataclass
class CropPacket:
    image: np.ndarray  # RGB uint8, shape (S,S,3), input to classifier
    box: tuple[int, int, int, int]
    timestamp: float
    generation: int


class State:
    def __init__(self, bg_mode: str, mirror: bool):
        self.lock = threading.Lock()
        self.running = True
        self.bg_mode = bg_mode
        self.mirror = mirror
        self.generation = 0
        self.crop_mode = "portrait"
        self.crop_margin = 0.35
        self.crop_clipped = False
        self.roi_fraction = 0.74
        self.raw_top3 = "(none)"
        self.ema_top3 = "(none)"
        self.box = None
        self.label = "-"       # Only stable/confident labels become valid
        self.conf = 0.0
        self.margin = 0.0
        self.status = "Looking for a hand"
        self.spelled = ""
        self.preview = None
        self.last_crop_time = 0.0
        self.fps_det = 0.0
        self.fps_cnn = 0.0


def newest_put(q: queue.Queue, item) -> None:
    """Avoid displaying inference based on a backlog of old video frames."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


def hand_crop(
    frame_bgr: np.ndarray,
    hand_landmarks,
    img_size: int,
    margin: float,
    bg_mode: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Square, non-stretched hand ROI, with optional landmark-hull background.

    All transformations are applied to the ORIGINAL webcam resolution, not the
    downscaled detection input. MediaPipe landmarks are normalized coordinates.
    """
    if not hand_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    hands_xy = [np.asarray([(p.x * w, p.y * h) for p in hand], np.float32)
                for hand in hand_landmarks]
    all_xy = np.concatenate(hands_xy, axis=0)
    xy_min = np.min(all_xy, axis=0)
    xy_max = np.max(all_xy, axis=0)
    span = xy_max - xy_min
    side = max(float(span[0]), float(span[1])) * (1.0 + margin)
    if not np.isfinite(side) or side < 18:
        return None

    center = (xy_min + xy_max) / 2.0
    x0 = float(center[0] - side / 2)
    y0 = float(center[1] - side / 2)
    scale = img_size / side
    affine = np.array([[scale, 0, -x0 * scale],
                       [0, scale, -y0 * scale]], dtype=np.float32)

    # Same scaling on X and Y: no accidentally squashed/stretched fingers.
    crop_bgr = cv2.warpAffine(
        frame_bgr, affine, (img_size, img_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    if bg_mode != "raw":
        # This mask is a ROUGH silhouette from landmarks, not full segmentation.
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        for pts in hands_xy:
            proj = cv2.transform(pts.reshape(1, -1, 2), affine)[0]
            hull = cv2.convexHull(np.rint(proj).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 255)
        # Expand to preserve the visible finger outlines beyond the landmarks.
        k = max(5, 2 * (img_size // 15) + 1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = cv2.GaussianBlur(mask, (7, 7), 1.7)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        if bg_mode == "blur":
            background = cv2.GaussianBlur(crop_bgr, (39, 39), 0)
        else:
            fill = 0 if bg_mode == "black" else 255
            background = np.full_like(crop_bgr, fill)
        crop_bgr = np.clip(crop_bgr * alpha + background * (1.0 - alpha), 0, 255).astype(np.uint8)

    box = (int(max(0, x0)), int(max(0, y0)),
           int(min(w - 1, x0 + side)), int(min(h - 1, y0 + side)))
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), box


def portrait_training_crop(frame_bgr, hand_landmarks, img_size, margin,
                           train_aspect=127 / 194):
    """Match portrait input shape from training before Keras squashed it square.

    Training: 127x194 JPG -> tf.image.resize to 128x128, distorting aspect.
    We match that resizing geometry intentionally; contrast with square crop.
    This does NOT replicate segmentation or trained data distribution entirely.
    """
    if not hand_landmarks:
        return None
    h, w = frame_bgr.shape[:2]
    coords = np.concatenate([
        np.array([(lm.x * w, lm.y * h) for lm in hand], np.float32)
        for hand in hand_landmarks
    ], axis=0)
    if coords.size == 0 or not np.all(np.isfinite(coords)):
        return None
    min_x, min_y = coords.min(axis=0)
    max_x, max_y = coords.max(axis=0)
    dx = float(max_x - min_x)
    dy = float(max_y - min_y)
    if max(dx, dy) < 18:
        return None

    # Hand should fill most of a tall crop. A slight downward bias leaves room
    # below the wrist (which is visible in the user's real training example).
    crop_h = max(dy * (1.0 + margin), dx * (1.0 + margin) / train_aspect)
    crop_w = crop_h * train_aspect
    center_x = (float(min_x) + float(max_x)) / 2.0
    center_y = (float(min_y) + float(max_y)) / 2.0 + 0.04 * dy
    x0, y0 = center_x - crop_w / 2, center_y - crop_h / 2
    x1, y1 = x0 + crop_w, y0 + crop_h

    # Pixels outside camera are replicated, just like the square diagnostic;
    # this is a sign to move the entire hand into view rather than accept the
    # resulting prediction as trustworthy.
    affine = np.array([[img_size / crop_w, 0, -x0 * img_size / crop_w],
                       [0, img_size / crop_h, -y0 * img_size / crop_h]],
                      np.float32)
    crop_bgr = cv2.warpAffine(frame_bgr, affine, (img_size, img_size),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    box = (max(0, int(x0)), max(0, int(y0)),
           min(w - 1, int(x1)), min(h - 1, int(y1)))
    clipped = (x0 < 0 or y0 < 0 or x1 > w or y1 > h)
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), box, clipped


def detection_thread(state, frame_q, crop_q, hand_model, img_size, num_hands,
                     detect_hz, mp_height, loss_seconds, train_aspect):
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        period = 1.0 / max(0.5, detect_hz)
        last_run = -1e9
        last_ts = -1
        last_hand = time.monotonic()
        lost_reported = False
        start = time.monotonic()
        runs = 0
        with vision.HandLandmarker.create_from_options(opts) as landmarker:
            while state.running:
                try:
                    frame, timestamp, generation = frame_q.get(timeout=0.08)
                except queue.Empty:
                    continue
                now = time.monotonic()
                if now - last_run < period:
                    continue
                last_run = now
                h, w = frame.shape[:2]
                small_w = int(round(w * mp_height / h))
                small = cv2.resize(frame, (small_w, mp_height))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(int((now - start) * 1000), last_ts + 1)
                last_ts = ts
                result = landmarker.detect_for_video(mp_img, ts)
                runs += 1
                with state.lock:
                    state.fps_det = runs / max(now - start, 0.01)
                    mode = state.bg_mode
                    current_margin = state.crop_margin
                    crop_mode = state.crop_mode
                    valid_generation = state.generation
                if generation != valid_generation or crop_mode not in ("landmark", "portrait"):
                    continue
                if crop_mode == "portrait":
                    cropped = portrait_training_crop(
                        frame, result.hand_landmarks, img_size,
                        current_margin, train_aspect)
                else:
                    cropped = hand_crop(frame, result.hand_landmarks, img_size,
                                        current_margin, mode)
                if cropped is not None:
                    last_hand = now
                    lost_reported = False
                    if crop_mode == "portrait":
                        rgb_input, box, clipped = cropped
                    else:
                        rgb_input, box = cropped
                        clipped = False
                    with state.lock:
                        state.box = box
                        state.crop_clipped = clipped
                        state.last_crop_time = now
                    newest_put(crop_q, CropPacket(rgb_input, box, now, generation))
                elif now - last_hand >= loss_seconds and not lost_reported:
                    lost_reported = True
                    with state.lock:
                        state.box = None
                        state.label = "-"
                        state.conf = 0.0
                        state.margin = 0.0
                        state.status = "No hand"
                        state.preview = None
                        state.raw_top3 = "(none)"
                        state.ema_top3 = "(none)"
                    newest_put(crop_q, ("reset", generation))
    except Exception:
        print("[MediaPipe] detection thread error:")
        traceback.print_exc()
        state.running = False


def cnn_thread(state, crop_q, model, names, confidence, min_margin,
               stable_frames, ema_alpha, alphabet_only, auto_commit,
               commit_frames, loss_seconds):
    try:
        import tensorflow as tf

        @tf.function(reduce_retracing=True)
        def infer(batch):
            return model(batch, training=False)

        size = int(model.input_shape[1])
        _ = infer(tf.zeros((1, size, size, 3), tf.float32))
        avg = None
        current = None
        stable_n = 0
        appended_for_presentation = False
        generation_seen = -1
        start = time.monotonic()
        run_count = 0

        def reset():
            nonlocal avg, current, stable_n, appended_for_presentation
            avg = None
            current = None
            stable_n = 0
            appended_for_presentation = False

        while state.running:
            try:
                item = crop_q.get(timeout=0.08)
            except queue.Empty:
                continue
            if isinstance(item, tuple) and item[0] == "reset":
                if item[1] == generation_seen:
                    reset()
                continue
            with state.lock:
                generation_now = state.generation
            if item.generation != generation_now:
                continue
            if item.generation != generation_seen:
                reset()
                generation_seen = item.generation
            if time.monotonic() - item.timestamp > max(1.0, loss_seconds * 2):
                continue

            # Training notebook already has layers.Rescaling(1./255).
            batch = item.image[np.newaxis].astype(np.float32)
            probabilities = np.asarray(infer(tf.convert_to_tensor(batch)).numpy()[0], np.float64)
            if len(probabilities) != len(names):
                raise ValueError("Model and labels.json class count differ")
            if not np.all(np.isfinite(probabilities)):
                continue
            run_count += 1
            avg = probabilities if avg is None else (ema_alpha * probabilities + (1.0 - ema_alpha) * avg)
            raw_ranking = np.argsort(probabilities)[-3:][::-1]
            raw_top3 = ", ".join(f"{names[i]} {probabilities[i]:.0%}" for i in raw_ranking)
            ranking = np.argsort(avg)
            top = int(ranking[-1])
            second = int(ranking[-2]) if len(ranking) > 1 else top
            name = str(names[top])
            score = float(avg[top])
            gap = float(avg[top] - avg[second]) if second != top else 1.0

            accepted = (score >= confidence and gap >= min_margin and
                        (not alphabet_only or (len(name) == 1 and name.isalpha())))
            if accepted:
                if name == current:
                    stable_n += 1
                else:
                    current, stable_n = name, 1
            else:
                current, stable_n = None, 0
            stable = current if accepted and stable_n >= stable_frames else None

            with state.lock:
                # Do not publish an old result after toggling mirror/background.
                if generation_seen != state.generation:
                    continue
                state.fps_cnn = run_count / max(time.monotonic() - start, 0.01)
                state.preview = item.image.copy()
                state.raw_top3 = raw_top3
                state.ema_top3 = ", ".join(
                    f"{names[i]} {avg[i]:.0%}" for i in ranking[-3:][::-1])
                state.conf = score
                state.margin = gap
                if stable:
                    state.label = stable
                    state.status = "Stable - press A to accept" if not auto_commit else "Stable"
                    if auto_commit and not appended_for_presentation and stable_n >= commit_frames:
                        state.spelled += stable
                        appended_for_presentation = True
                        state.status = "Accepted - remove hand for next sign"
                else:
                    state.label = "-"
                    state.status = ("Low confidence / ambiguous" if not accepted
                                    else f"Hold still ({stable_n}/{stable_frames})")
    except Exception:
        print("[CNN] inference thread error:")
        traceback.print_exc()
        state.running = False


def main():
    parser = argparse.ArgumentParser(description="Improved ASL-HG real-time webcam inference")
    parser.add_argument("--model", default="asl_hg_cnn_from_scratch.keras")
    parser.add_argument("--labels", default="labels.json")
    parser.add_argument("--hand-model", default="hand_landmarker.task")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--num-hands", type=int, default=1, choices=[1, 2])
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--background", choices=BG_MODES, default="raw")
    parser.add_argument("--crop", choices=("portrait", "landmark", "fixed"), default="portrait",
                        help="Portrait mimics original training image's aspect ratio")
    parser.add_argument("--train-aspect", type=float, default=127/194,
                        help="Width divided by height of original training images (127/194)")
    parser.add_argument("--roi-fraction", type=float, default=0.74,
                        help="Fraction of webcam frame height inside central ROI")
    parser.add_argument("--detect-hz", type=float, default=10.0)
    parser.add_argument("--mp-height", type=int, default=320)
    parser.add_argument("--margin", type=float, default=0.35,
                        help="Extra padding around hand (0.55 = 55%% extra side length)")
    parser.add_argument("--conf", type=float, default=0.70)
    parser.add_argument("--min-margin", type=float, default=0.12,
                        help="Top predicted probability must exceed runner-up by this amount")
    parser.add_argument("--stable-frames", type=int, default=4)
    parser.add_argument("--ema-alpha", type=float, default=0.45)
    parser.add_argument("--loss-seconds", type=float, default=0.65)
    parser.add_argument("--alphabet-only", action="store_true",
                        help="Reject digits, don't incorrectly relabel them as letters")
    parser.add_argument("--auto-commit", action="store_true")
    parser.add_argument("--commit-frames", type=int, default=9)
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    if not 0.25 <= args.train_aspect <= 2.0:
        parser.error("--train-aspect must be between 0.25 and 2.0")
    if not 0 <= args.conf <= 1 or not 0 <= args.min_margin <= 1:
        parser.error("--conf and --min-margin must be in [0, 1]")
    if not 0 < args.ema_alpha <= 1 or args.stable_frames < 1 or args.commit_frames < args.stable_frames:
        parser.error("Use --ema-alpha in (0, 1] and commit-frames >= stable-frames >= 1")
    for filename in (args.model, args.labels, args.hand_model):
        if not Path(filename).exists():
            parser.error(f"Missing file: {filename}")

    import tensorflow as tf
    # TensorFlow may occupy RAM/CPU: do not force accelerator changes here.
    try:
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass
    model = tf.keras.models.load_model(args.model, compile=False)
    with open(args.labels, encoding="utf-8") as f:
        label_data = json.load(f)
    names = label_data["class_names"] if isinstance(label_data, dict) else label_data
    if model.output_shape[-1] != len(names):
        parser.error(f"Model has {model.output_shape[-1]} outputs but {len(names)} class names")
    size = int(model.input_shape[1])
    if model.input_shape[-1] != 3 or int(model.input_shape[2]) != size:
        parser.error(f"Expected square RGB CNN input, received {model.input_shape}")
    print(f"Model: {len(names)} classes, {size}x{size}, use float32 pixels 0..255")
    print("Controls: q quit | a/Enter accept | b background | m mirror | s save crop")
    print("          f portrait/landmark/fixed crop | +/- adjust size | top-3 predictions")
    print("TRAIN-MATCH: actual dataset A image 127x194 -> training resized 128x128.")
    print("          space space | Backspace delete | c clear")
    if args.num_hands == 1:
        print("NOTE: Dataset's digit 0 is a TWO-hand sign. Use --num-hands 2 for it.")

    state = State(args.background, not args.no_mirror)
    state.crop_mode = args.crop
    state.crop_margin = args.margin
    state.roi_fraction = args.roi_fraction
    if not 0.2 <= args.roi_fraction <= 1.0:
        parser.error("--roi-fraction must be between 0.2 and 1.0")
    frame_q = queue.Queue(maxsize=2)
    crop_q = queue.Queue(maxsize=2)
    det = threading.Thread(target=detection_thread, daemon=True,
                           args=(state, frame_q, crop_q, args.hand_model, size,
                                 args.num_hands, args.detect_hz, args.mp_height,
                                 args.loss_seconds, args.train_aspect))
    cnn = threading.Thread(target=cnn_thread, daemon=True,
                           args=(state, crop_q, model, names, args.conf,
                                 args.min_margin, args.stable_frames,
                                 args.ema_alpha, args.alphabet_only,
                                 args.auto_commit, args.commit_frames,
                                 args.loss_seconds))
    # Open camera before threads; avoids workers waiting forever on camera failure.
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Try --camera 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    det.start()
    cnn.start()
    frames = 0
    start = time.monotonic()

    try:
        while state.running:
            ok, frame = cap.read()
            if not ok:
                print("[webcam] frame read failed")
                break
            now = time.monotonic()
            frames += 1
            with state.lock:
                mirror = state.mirror
                generation = state.generation
                crop_mode = state.crop_mode
                roi_fraction = state.roi_fraction
                mode = state.bg_mode
            display = cv2.flip(frame, 1) if mirror else frame.copy()
            if crop_mode in ("landmark", "portrait"):
                newest_put(frame_q, (display.copy(), now, generation))
            else:
                # Fixed, centered square ROI lets us test whether landmark
                # localization (not the CNN) is causing the bad predictions.
                h, w = display.shape[:2]
                side = max(32, min(w, h, int(round(h * roi_fraction))))
                x1 = (w - side) // 2
                y1 = (h - side) // 2
                roi = display[y1:y1 + side, x1:x1 + side]
                sample = cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA)
                sample = cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)
                # Fixed ROI deliberately uses raw RGB; black/white/blur landmark
                # masks cannot be applied meaningfully without hand landmarks.
                newest_put(crop_q, CropPacket(sample, (x1, y1, x1 + side, y1 + side),
                                              now, generation))
                with state.lock:
                    state.last_crop_time = now
                    state.crop_clipped = False
                    state.box = (x1, y1, x1 + side, y1 + side)

            with state.lock:
                age = now - state.last_crop_time
                if age > args.loss_seconds + 0.2:
                    label, conf, status = "-", 0.0, "Looking for a hand"
                    box = None
                else:
                    label, conf, status = state.label, state.conf, state.status
                    box = state.box
                score_gap = state.margin
                spelled = state.spelled
                mode = state.bg_mode
                crop_mode = state.crop_mode
                crop_value = state.crop_margin if crop_mode != "fixed" else state.roi_fraction
                crop_clipped = state.crop_clipped
                raw_top3 = state.raw_top3
                ema_top3 = state.ema_top3
                preview = state.preview.copy() if state.preview is not None else None
                d_fps, c_fps = state.fps_det, state.fps_cnn

            if box is not None:
                cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]),
                              (50, 215, 50) if label != "-" else (0, 175, 255), 2)
            # High contrast HUD, so predictions remain legible on busy backgrounds.
            cv2.rectangle(display, (0, 0), (display.shape[1], 203), (25, 25, 25), -1)
            cv2.putText(display, f"Stable sign: {label}   {conf:.0%}   gap {score_gap:.2f}",
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
            cv2.putText(display, f"RAW top-3: {raw_top3[:66]}",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 130), 1)
            cv2.putText(display, f"EMA top-3: {ema_top3[:66]}",
                        (12, 81), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 235, 255), 1)
            if crop_clipped and crop_mode == "portrait":
                status = "CROP OUTSIDE FRAME - MOVE HAND TOWARD CENTER"
            cv2.putText(display, f"Status: {status[:53]}",
                        (12, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 230, 210), 1)
            cv2.putText(display, f"Text: {spelled[-35:]}",
                        (12, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 235, 255), 1)
            cv2.putText(display, f"Crop: {crop_mode} ({crop_value:.2f})  BG: {mode if crop_mode == 'landmark' else 'raw'}",
                        (12, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1)
            cv2.putText(display, "F: change crop | +/-: size | M: mirror | S: save | Q: quit",
                        (12, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 190), 1)

            if preview is not None and not args.no_preview:
                # Thumbnail shows what the CNN actually sees, not the webcam ROI.
                pv = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
                tile = min(150, display.shape[1] // 3, display.shape[0] // 3)
                pv = cv2.resize(pv, (tile, tile), interpolation=cv2.INTER_NEAREST)
                y, x = display.shape[0] - tile - 30, display.shape[1] - tile - 12
                display[y:y + tile, x:x + tile] = pv
                cv2.putText(display, "CNN input", (x, y - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.imshow("ASL-HG Improved Realtime", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key in (ord('a'), 13):
                with state.lock:
                    if state.label != "-" and time.monotonic() - state.last_crop_time < args.loss_seconds:
                        state.spelled += state.label
                        state.status = f"Accepted: {state.label}"
            elif key == ord(' '):
                with state.lock:
                    state.spelled += ' '
            elif key in (8, 127):
                with state.lock:
                    state.spelled = state.spelled[:-1]
            elif key == ord('c'):
                with state.lock:
                    state.spelled = ""
            elif key == ord('f'):
                with state.lock:
                    modes = ("portrait", "landmark", "fixed")
                    state.crop_mode = modes[(modes.index(state.crop_mode) + 1) % len(modes)]
                    state.generation += 1
                    state.box = None
                    state.crop_clipped = False
                    state.label = "-"
                    state.preview = None
                    state.raw_top3 = "(none)"
                    state.ema_top3 = "(none)"
                    print("Crop mode:", state.crop_mode)
            elif key in (ord('+'), ord('='), ord('-'), ord('_')):
                direction = 1 if key in (ord('+'), ord('=')) else -1
                with state.lock:
                    if state.crop_mode in ("landmark", "portrait"):
                        state.crop_margin = max(0.05, min(1.9, state.crop_margin + direction * 0.15))
                        print(f"Landmark margin: {state.crop_margin:.2f}")
                    else:
                        state.roi_fraction = max(0.3, min(1.0, state.roi_fraction + direction * 0.06))
                        print(f"ROI fraction: {state.roi_fraction:.2f}")
                    state.generation += 1
                    state.label = "-"
                    state.preview = None
                    state.raw_top3 = "(none)"
                    state.ema_top3 = "(none)"
            elif key == ord('b'):
                with state.lock:
                    index = (BG_MODES.index(state.bg_mode) + 1) % len(BG_MODES)
                    state.bg_mode = BG_MODES[index]
                    state.generation += 1
                    state.box = None
                    state.crop_clipped = False
                    state.label = "-"
                    state.preview = None
                    state.raw_top3 = "(none)"
                    state.ema_top3 = "(none)"
                    print("Background mode:", state.bg_mode,
                          "(used only in square-landmark mode)")
            elif key == ord('m'):
                with state.lock:
                    state.mirror = not state.mirror
                    state.generation += 1
                    state.box = None
                    state.crop_clipped = False
                    state.label = "-"
                    state.preview = None
                    state.raw_top3 = "(none)"
                    state.ema_top3 = "(none)"
                    print("Mirrored:", state.mirror)
            elif key == ord('s'):
                with state.lock:
                    to_save = state.preview.copy() if state.preview is not None else None
                if to_save is not None:
                    out = Path('debug_crops')
                    out.mkdir(exist_ok=True)
                    filename = out / f"crop_{int(time.time() * 1000)}.png"
                    cv2.imwrite(str(filename), cv2.cvtColor(to_save, cv2.COLOR_RGB2BGR))
                    print("Saved exact CNN input:", filename)
    finally:
        state.running = False
        det.join(timeout=2.0)
        cnn.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
