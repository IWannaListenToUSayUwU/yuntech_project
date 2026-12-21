import argparse
from collections import Counter
from gate import Gate, update_vote
from recovery import sample_parts, Encoder, sample as reid_sample, bridge, retry_gap
from evidence import quality as crop_quality, contrast_due, stitch, descriptors, verified_reread, digit_support
from clip_clock import recording_start, timestamp, clock
import ast
import atexit
import csv
import json
import os
import re
import sys
import subprocess
import cv2
from clothing import clothing_descriptor, clothing_distance
from identity import reconnect, associate_pose, unambiguous_pose_owner, partial_number
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def box_text(box):
    """Store boxes as plain numbers; numpy 2 prints np.int64(5), which literal_eval cannot read back."""
    return str([v.item() if isinstance(v, np.generic) else v for v in box])


def json_numpy_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

# 設置 PaddleX / Matplotlib 離線工作環境
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
# Reuse the project's existing PaddleX cache so this experiment does not create
# another copy of OCR model files inside NEW.
PADDLEX_CACHE = os.environ.get("PADDLE_PDX_CACHE_HOME") or os.path.join(PROJECT_DIR, ".paddlex")
_TEMP_CACHE_ALIAS = None


def setup_ascii_cache_alias():
    """Use a temporary drive alias for Paddle's native runtime on Unicode paths."""
    global PADDLEX_CACHE, _TEMP_CACHE_ALIAS
    if os.name != "nt" or os.environ.get("PADDLE_PDX_CACHE_HOME"):
        return
    if not any(ord(char) > 127 for char in PADDLEX_CACHE):
        return
    for letter in "RQPONMLKJIHGFED":
        drive = f"{letter}:"
        if os.path.exists(drive + "\\"):
            continue
        result = subprocess.run(
            ["subst", drive, PROJECT_DIR], capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0 and os.path.isdir(drive + "\\"):
            _TEMP_CACHE_ALIAS = drive
            PADDLEX_CACHE = os.path.join(drive + "\\", ".paddlex")
            os.environ["PADDLE_PDX_CACHE_HOME"] = PADDLEX_CACHE
            os.environ["MPLCONFIGDIR"] = os.path.join(PADDLEX_CACHE, "mpl")
            atexit.register(lambda: subprocess.run(
                ["subst", _TEMP_CACHE_ALIAS, "/d"], capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ))
            print(f"使用暫時磁碟別名 {_TEMP_CACHE_ALIAS} 存取既有 OCR 快取；結束時自動移除。")
            return


setup_ascii_cache_alias()
os.environ["PADDLE_PDX_CACHE_HOME"] = PADDLEX_CACHE
os.environ.setdefault("MPLCONFIGDIR", os.path.join(PADDLEX_CACHE, "mpl"))
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

OCR_MIN_SCORE = 0.30
BIB_CONTRAST = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
with open(os.environ.get("MARATHON_ROSTER", os.path.join(PROJECT_DIR, "GPU_KAOJIMA_VALIDATION_20261201_095458", "bib_roster.csv")), encoding="utf-8-sig", newline="") as roster_file:
    ROSTER = {row["bib"]: row for row in csv.DictReader(roster_file)}
if not ROSTER:
    raise ValueError("Empty bib roster")
ROSTER_FONT = ImageFont.truetype(os.environ.get("MARATHON_FONT", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "msjh.ttc") if os.name == "nt" else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"), 16)
USE_CONTRAST = True
BATCH_ROI = int(os.environ.get("MARATHON_BATCH_ROI", "0"))
HALF = os.environ.get("MARATHON_HALF") == "1"   # FP16 inference for the YOLO models (off = original FP32)


def on_gpu(path):
    """Load a YOLO model on the GPU, optionally in FP16."""
    loaded = YOLO(path).to("cuda:0")
    if HALF:
        # ultralytics 8.4 replaced "half" with "quantize" (16 = FP16); "half" in overrides was silently ignored.
        loaded.overrides["quantize"] = 16
    return loaded   # 0 = one torso inference at a time (original)
REVIEW_PANEL_WIDTH = 432
ROAD_POLYGON = np.array([(330, 310), (620, 310), (960, 720), (0, 720)], dtype=np.int32)
CHINESE_BIB_PREFIXES = {"甲": "#", "乙": "#", "丙": "#", "丁": "#"}

import multiprocessing as mp
mp = mp.get_context("spawn")

def ocr_worker(connection):
    # Paddle and PyTorch ship different cuDNN libraries on Windows.
    os.environ["USE_TORCH"] = "0"
    sys.modules["torch"] = None
    import paddle
    from paddleocr import PaddleOCR
    paddle.set_device("gpu:0")
    engine = PaddleOCR(device="gpu:0", use_doc_orientation_classify=False,
                       use_doc_unwarping=False, use_textline_orientation=False, lang="en")
    connection.send("ready")
    while True:
        try:
            crop = connection.recv()
        except EOFError:
            return
        results = engine.predict(crop)
        connection.send([{"rec_texts": r["rec_texts"], "rec_scores": r["rec_scores"], "rec_boxes":r.get("rec_boxes",[])} for r in results])

class GPUOCR:
    def __init__(self):
        self.connection, child = mp.Pipe()
        self.worker = mp.Process(target=ocr_worker, args=(child,), daemon=True)
        self.worker.start()
        child.close()
        if not self.connection.poll(180):
            self.close()
            raise RuntimeError("PaddleOCR GPU worker did not initialize within 180 seconds")
        if self.connection.recv() != "ready":
            self.close()
            raise RuntimeError("PaddleOCR worker initialization failed")

    def predict(self, crop):
        self.connection.send(crop)
        return self.connection.recv()

    def close(self):
        self.connection.close()
        self.worker.join(timeout=10)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join()

if __name__ == "__main__":
    from ultralytics import YOLO

def get_ocr_engine():
    return GPUOCR()

def normalize_bib_number(raw_digits):
    """Accept only one unambiguous five-digit bib in the requested range."""
    # Chinese wave/group labels (甲乙丙丁) are prefixes, not bib digits.
    text = str(raw_digits)
    for prefix in CHINESE_BIB_PREFIXES:
        text = text.replace(prefix, "#")
    digits = re.sub(r"\D", "", text)
    return digits if digits in ROSTER else ""


def point_in_polygon(point, polygon=ROAD_POLYGON):
    """Return whether an image-space point lies inside the usable road area."""
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def torso_match_cost(bib_box, person_box):
    """Score a bib candidate against the chest/abdomen area of one person box."""
    bx1, by1, bx2, by2 = bib_box
    px1, py1, px2, py2 = person_box
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    x_norm = abs(cx - (px1 + px2) / 2.0) / pw
    y_norm = (cy - py1) / ph
    aspect = bw / bh
    if x_norm > 0.36 or not 0.18 <= y_norm <= 0.78:
        return None
    if not 0.75 <= aspect <= 6.0 or bh > ph * 0.42 or bw > pw * 0.88:
        return None
    return x_norm + abs(y_norm - 0.47) * 0.65 + abs(np.log(max(0.1, aspect) / 2.0)) * 0.08


def shared_box_fraction(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    return intersection / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))


def bib_has_ambiguous_owner(box, pid, visible):
    owner = visible[pid]
    cost = torso_match_cost(box, owner["box"])
    if cost is None:
        return True
    contenders = {pid: owner}
    for other_id, other in visible.items():
        if other_id == pid or shared_box_fraction(owner["box"], other["box"]) < .15:
            continue
        other_cost = torso_match_cost(box, other["box"])
        if other_cost is not None and other_cost <= cost + .065:
            contenders[other_id] = other
    if len(contenders)<2:
        return False
    return unambiguous_pose_owner(box,contenders)!=pid


def assign_bibs_to_people(detections, people, frame_idx, visible=None):
    """One-to-one assignment: a moving in-course person and one torso bib per frame."""
    pairs = []
    for det_i, detection in enumerate(detections):
        for person_id, person in people.items():
            if person.get("last_frame") != frame_idx or not person.get("moving"):
                continue
            if detection["source"].startswith("torso_roi:") and detection["source"] != f"torso_roi:{person_id}":
                continue
            cost = torso_match_cost(detection["box"], person["box"])
            if cost is not None and not bib_has_ambiguous_owner(detection["box"], person_id, visible if visible is not None else people):
                # Prefer closer torso geometry; confidence only breaks near ties.
                pairs.append((cost - 0.04 * detection["yolo_conf"], det_i, person_id, cost))
    pairs.sort()
    used_detections, used_people = set(), set()
    for _, det_i, person_id, cost in pairs:
        if det_i in used_detections or person_id in used_people:
            continue
        detections[det_i]["owner_track_id"] = person_id
        detections[det_i]["match_cost"] = round(float(cost), 4)
        used_detections.add(det_i)
        used_people.add(person_id)
    return used_people


def should_replace_bib(old_bib, old_conf, new_bib, new_conf):
    """
    在有效五位號碼間保留較高信心的讀值。
    """
    old_is_std = len(old_bib) in (4, 5)
    new_is_std = len(new_bib) in (4, 5)

    if new_is_std and not old_is_std:
        return True
    if not new_is_std and old_is_std:
        return False

    if len(new_bib) == len(old_bib):
        return new_conf > old_conf

    return len(new_bib) > len(old_bib)


def read_crop(ocr, crop, digit_regions=None):
    h, w = crop.shape[:2]
    if min(h,w) < 8:
        return [], [], "too_small"
    scale = max(3., min(7., 220./h))
    enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    valid, details = [], []
    for result in ocr.predict(enlarged):
        for idx,(text, score) in enumerate(zip(result["rec_texts"], result["rec_scores"])):
            number = normalize_bib_number(text)
            reason = "accepted" if number and score >= OCR_MIN_SCORE else "low_score" if number else "format_or_range"
            details.append((str(text), round(float(score), 3), reason))
            if reason == "accepted":
                valid.append((number, float(score)))
                boxes=result.get("rec_boxes")
                if digit_regions is not None and boxes is not None and idx<len(boxes):
                    digit_regions.append((number,str(text).strip(),enlarged,boxes[idx]))
    return valid, details, "read" if valid else "rejected" if details else "no_text"


def verify_digit(ocr, regions, number, index):
    # Only use a located, single OCR line with a known five-digit suffix.
    for n,text,image,box in regions:
        if n!=number or not re.fullmatch(r"[^0-9]?\d{5}",text):
            continue
        l,t,r,b=map(int,box)
        step=(r-l)/len(text)
        x=l+(len(text)-5+index)*step
        patch=image[max(0,t-2):b+2,max(0,int(x-.12*step)):int(x+1.12*step)]
        if min(patch.shape[:2])<8:
            continue
        patch=cv2.copyMakeBorder(patch,12,12,12,12,cv2.BORDER_REPLICATE)
        hits=[(str(value).strip(),float(score)) for res in ocr.predict(patch)
              for value,score in zip(res["rec_texts"],res["rec_scores"])
              if re.fullmatch("[0-9]",str(value).strip()) and score>=.9]
        if len(hits)==1:
            return hits[0]
    return None


def extract_pure_digits_from_crop(ocr, crop):
    return read_crop(ocr, crop)[0]


def box_center_distance(boxA, boxB):
    """計算兩候選框的中心歐幾里得距離。"""
    cA_x = (boxA[0] + boxA[2]) / 2.0
    cA_y = (boxA[1] + boxA[3]) / 2.0
    cB_x = (boxB[0] + boxB[2]) / 2.0
    cB_y = (boxB[1] + boxB[3]) / 2.0
    return ((cA_x - cB_x) ** 2 + (cA_y - cB_y) ** 2) ** 0.5


def calculate_iou(boxA, boxB):
    """計算兩候選框的交集面積比 (IoU)。"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    denom = float(boxAArea + boxBArea - interArea)
    return interArea / denom if denom > 0 else 0


def parse_timing_line(value):
    """Parse a timing mat edge as x1,y1,x2,y2 in source-video pixels."""
    try:
        coords = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("計時線格式應為 x1,y1,x2,y2") from exc
    if len(coords) != 4 or abs(coords[2] - coords[0]) < 1:
        raise argparse.ArgumentTypeError("計時線需要兩個不同的水平位置")
    return coords


def parse_timing_bounds(value):
    try:
        values = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("範圍格式應為 x_min,x_max") from exc
    if len(values) != 2 or values[0] >= values[1]:
        raise argparse.ArgumentTypeError("跑道範圍需為遞增的 x_min,x_max")
    return values


def timing_line_offset(point, line):
    """Signed vertical distance from a foot point to the mat edge."""
    x, y = point
    x1, y1, x2, y2 = line
    line_y = y1 + (y2 - y1) * ((x - x1) / (x2 - x1))
    return y - line_y


def estimate_line_crossing(previous, current, line, direction="down"):
    """Interpolate time when the supplied tracking point crosses the extended gate."""
    if previous is None:
        return None
    prev_time, prev_x, prev_y = previous
    curr_time, curr_x, curr_y = current
    d0 = timing_line_offset((prev_x, prev_y), line)
    d1 = timing_line_offset((curr_x, curr_y), line)
    # In this camera view runners approach from the far end (top to bottom).
    crossed = (d0 < 0 <= d1) if direction == "down" else (d0 > 0 >= d1)
    if crossed and d0 != d1:
        fraction = -d0 / (d1 - d0)
        return prev_time + fraction * (curr_time - prev_time)
    return None


def short_gap_crossing(previous, current, line, direction, sample_interval):
    """Accept only nearby points bracketing the gate after a few missed samples."""
    if previous is None:
        return False
    gap = current[0] - previous[0]
    sign = 1 if direction == "down" else -1
    return (2.1 * sample_interval < gap <= min(.40, 4.1 * sample_interval)
            and -70 <= sign * timing_line_offset(previous[1:], line) <= -4
            and 0 <= sign * timing_line_offset(current[1:], line) <= 60)


def bib_label_position(text, box, frame_width, frame_height, timing_line,
                       timing_x_bounds, font, font_scale=0.65, thickness=2):
    """Place the bib label fully in frame and clear of the timing line."""
    x1, y1, x2, y2 = box
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    margin = 3
    x = min(max(margin, x1), max(margin, frame_width - text_w - margin))
    y = max(text_h + margin, y1 - 8)

    def overlaps_gate(label_y):
        overlap_left = max(float(x), float(timing_x_bounds[0]))
        overlap_right = min(float(x + text_w), float(timing_x_bounds[1]))
        if overlap_left > overlap_right:
            return False, None
        lx1, ly1, lx2, ly2 = timing_line
        slope = (ly2 - ly1) / (lx2 - lx1)
        gate_y = [
            ly1 + slope * (xx - lx1)
            for xx in (overlap_left, overlap_right)
        ]
        label_top = label_y - text_h
        label_bottom = label_y + baseline
        gate_top, gate_bottom = min(gate_y) - 5, max(gate_y) + 5
        return label_bottom >= gate_top and label_top <= gate_bottom, min(gate_y)

    collides, gate_y = overlaps_gate(y)
    if collides:
        # Put the complete text above the line, with a visible gap.
        y = int(gate_y - 8)
        if y - text_h < margin:
            # If there is no room above, place it below its bib box.
            y = y2 + text_h + 8
        y = min(max(text_h + margin, y), frame_height - baseline - margin)
        collides, _ = overlaps_gate(y)
        if collides:
            # Last resort: keep the label readable at the closest safe row.
            y = max(text_h + margin, int(gate_y - text_h - 8))

    return x, y


def body_appearance(crop):
    """Compact upper/lower-body color descriptor for runner re-identification."""
    if crop is None or crop.size == 0:
        return None
    resized = cv2.resize(crop, (48, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    descriptors = []
    for part in (hsv[8:48, :, :], hsv[48:88, :, :]):
        hist = cv2.calcHist([part], [0, 1], None, [12, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        descriptors.append(hist.reshape(-1))
    return np.concatenate(descriptors).astype(np.float32).reshape(1, -1)


def consensus_bib(readings):
    """Confirm only repeated identical full numbers from independent sampled frames."""
    if not readings:
        return "", False, 0
    weights = {}
    counts = {}
    for number, score in readings:
        number = str(number)
        if number not in ROSTER:
            continue
        weights[number] = weights.get(number, 0.0) + float(score)
        counts[number] = counts.get(number, 0) + 1
    if not weights:
        return "", False, 0
    best = max(weights, key=lambda number: (weights[number], counts[number], number))
    complete = counts[best] >= 2 and counts[best] / max(1, sum(counts.values())) >= 0.60
    rival = max((w for n, w in weights.items() if n != best), default=0.0)
    return best, complete and weights[best] >= 1.5*rival, counts[best]


def process_image(img_path, model_path, ocr, conf=0.08, imgsz=960):
    """處理單張圖片。"""
    print(f"\n[處理圖片] 讀取：{img_path}")
    img = cv2.imread(img_path)
    if img is None:
        print(f"錯誤：無法開啟圖片 {img_path}")
        return

    model = YOLO(model_path).to("cuda:0")
    results = model.predict(img, conf=conf, imgsz=imgsz, max_det=100, verbose=False)[0]

    detections = []
    annotated = img.copy()

    for idx, box in enumerate(results.boxes):
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        yolo_conf = float(box.conf[0])
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = img[y1:y2, x1:x2]
        numbers = extract_pure_digits_from_crop(ocr, crop)

        for num, ocr_conf in numbers:
            detections.append({
                "bib": num,
                "ocr_conf": ocr_conf,
                "yolo_conf": yolo_conf,
                "bbox": [x1, y1, x2, y2],
            })
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"#{num} ({ocr_conf*100:.0f}%)"
            cv2.putText(
                annotated,
                label,
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    out_name = os.path.splitext(img_path)[0] + "_result.jpg"
    cv2.imwrite(out_name, annotated)
    print(f"已儲存標註圖片：{out_name}")
    print(f"純數字辨識結果（共 {len(detections)} 個）：")
    for d in detections:
        print(f"  - 號碼：{d['bib']} | 信心度：{d['ocr_conf']:.2f}")


def finalize_bib_identities(cap, people, raw_records, audit, ocr, fps):
    """Re-read close, competing bibs before displaying names anywhere in the video."""
    by_track = {}
    for row in raw_records:
        if row["person_track_id"]:
            by_track.setdefault(int(row["person_track_id"][1:]), []).append(row)

    for pid, state in people.items():
        readings = by_track.get(pid, [])
        candidates = sorted({row["bib_number"][1:] for row in readings})
        leading = state["bib"]
        close_rivals = [number for number in candidates if leading and number != leading
                        and sum(a != b for a, b in zip(number, leading)) == 1]
        ranks={}
        for number in candidates:
            originals=[row for row in readings if row["bib_number"]==f"#{number}"]
            kept=[]
            for second in sorted(float(row["timestamp_sec"]) for row in originals):
                if not kept or second-kept[-1]>=.2-1e-7:
                    kept.append(second)
            ranks[number]=(len(kept),max(r["confidence"] for r in originals))
        ordered = sorted(candidates, key=lambda number: (-ranks[number][0], -ranks[number][1], number))
        if not state["bib_complete"]:
            state["display_candidates"] = ordered
            if ordered:
                state["bib"] = ordered[0]
        if not close_rivals:
            continue

        # Retain the strongest originals of each candidate. Prefer complete,
        # larger crops for the second read and keep temporal evidence distinct.
        selected = []
        for number in [leading, *close_rivals]:
            originals = [row for row in readings if row["bib_number"] == f"#{number}"]
            originals.sort(key=lambda row: (ast.literal_eval(row["box"])[3] - ast.literal_eval(row["box"])[1],
                                            row["confidence"]), reverse=True)
            samples = []
            for row in originals:
                if any(abs(row["frame"] - other["frame"]) < .18 * fps for other in samples):
                    continue
                samples.append(row)
                if len(samples) == 3:
                    break
            selected.extend(samples)

        votes = []
        uncertain={i for n in close_rivals for i,(a,b) in enumerate(zip(n,leading)) if a!=b}
        for row in selected:
            source_frame = row["frame"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
            ok, frame = cap.read()
            if not ok:
                continue
            x1, y1, x2, y2 = ast.literal_eval(row["box"])
            bw, bh = x2-x1, y2-y1
            h, w = frame.shape[:2]
            left, top = max(0,x1-max(4,bw//3)), max(0,y1-max(3,bh//2))
            right, bottom = min(w,x2+max(3,bw//4)), min(h,y2+max(3,bh//2))
            crop = frame[top:bottom,left:right]
            regions=[]
            numbers, texts, reason = read_crop(ocr,crop,regions)
            audit.append((source_frame,row["timestamp_sec"],pid,"conflict_reread",
                          (left,top,right,bottom),texts,reason))
            if not numbers and USE_CONTRAST and min(crop.shape[:2]) >= 8:
                gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
                enhanced = cv2.cvtColor(BIB_CONTRAST.apply(gray),cv2.COLOR_GRAY2BGR)
                numbers,texts,reason = read_crop(ocr,enhanced,regions)
                audit.append((source_frame,row["timestamp_sec"],pid,"conflict_reread_contrast",
                              (left,top,right,bottom),texts,reason))
            supported = {n for n, score in numbers if score >= .80}
            if len(uncertain)==1 and len(supported)==1:
                idx=next(iter(uncertain))
                n=next(iter(supported))
                hit=verify_digit(ocr,regions,n,idx)
                if hit:
                    agrees=hit[0]==n[idx]
                    audit.append((source_frame,row["timestamp_sec"],pid,f"digit_{idx+1}",
                        (left,top,right,bottom),[(hit[0],hit[1],"digit")],"agree" if agrees else "disagree"))
                    if not agrees:
                        state["digit_disagreement"]=True
                        supported.clear()
            for number in supported:
                votes.append((number,source_frame))
                score = max(score for n,score in numbers if n == number)
                raw_records.append(dict(timestamp_sec=row["timestamp_sec"],frame=source_frame,
                    bib_number=f"#{number}",confidence=round(score,3),box=box_text([left,top,right,bottom]),
                    person_track_id=f"P{pid}",association_status="same_track_recheck",detector_source="conflict_reread"))

        numbers = {number for number, _ in votes}
        state["bib_complete"] = False
        state["recheck_frames"]=sorted(set(f for _,f in votes))
        if len(numbers) == 1 and not state.get("digit_disagreement"):
            winner = next(iter(numbers))
            frames = [frame for _, frame in votes]
            # A lone sharp frame cannot establish identity. The two samples
            # must be at least 0.20 seconds apart and the reread unambiguous.
            strongest = max(selected, key=lambda r: (ast.literal_eval(r["box"])[3] - ast.literal_eval(r["box"])[1], r["confidence"]))
            if verified_reread(state,winner,frames) and strongest["bib_number"] == f"#{winner}":
                state["recheck_winner"]=winner
                state["bib"] = winner
                state["bib_complete"] = True
        if not state["bib_complete"]:
            state["display_candidates"] = ordered + sorted(numbers - set(ordered))
            if ordered:
                state["bib"] = ordered[0]
        else:
            state.pop("display_candidates", None)


def process_video(
    video_path,
    model_path,
    ocr,
    conf=0.08,
    imgsz=960,
    frame_step=3,
    save_video=True,
    start_sec=0.0,
    max_duration=0.0,
    timing_enabled=True,
    person_model_path="yolo11n.pt",
    timing_line=(180.0, 391.0, 800.0, 410.0),
    crossing_direction="down",
    tracker_config="botsort_runner_reid.yaml",
    timing_x_bounds=(180.0, 800.0),
    output_dir=None,
    checkpoint="P1",
    pose_model_path="yolo11n-pose.pt",
    pose_enabled=True,
    person_step=1,
    person_imgsz=1280,
):
    """
    處理路跑影片：
    - 使用短期時序記憶維持遮擋前後的 track 身分與號碼。
    - 以全域一對一框配對，降低跑者交錯時的錯誤沿用。
    - 只在偵測到號碼布框時畫框，不輸出遮擋期間的幽靈框。
    - BoT-SORT/ReID 追蹤賽道區域內的全身框，以框中心通過門檻估算時間。
    """
    print(f"\n[處理影片] 讀取：{video_path}")
    started = recording_start(video_path, os.environ.get("MARATHON_CLIP_START"))
    if person_step < 1 or frame_step < 1 or frame_step % person_step:
        raise ValueError("OCR step must be a positive multiple of person step")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"錯誤：無法開啟影片 {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_duration = total_frames / fps

    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)
        start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    else:
        start_frame = 0

    target_duration = max_duration if max_duration > 0 else (total_duration - start_sec)
    print(f"影片資訊：{width}x{height} | {fps:.1f} FPS | 總長度：{total_duration:.1f} 秒 (約 {total_duration/60:.1f} 分鐘)")
    if max_duration > 0:
        print(f"處理範圍：從 {start_sec:.1f}s 起，共處理 {max_duration:.1f} 秒 (約 {int(target_duration*fps)} 幀)")
    print(f"人體每 {person_step} 幀，號碼布每 {frame_step} 幀分析一次 (約每 {frame_step/fps:.2f} 秒)")
    print(f"偵測門檻：{conf:.2f} | YOLO 尺寸：{imgsz} | OCR 門檻：{OCR_MIN_SCORE:.2f}")
    if timing_enabled:
        print(f"計時線：({timing_line[0]:.0f},{timing_line[1]:.0f}) 到 ({timing_line[2]:.0f},{timing_line[3]:.0f}) | 方向：{crossing_direction}")

    writer = None
    input_dir = os.path.dirname(os.path.abspath(video_path))
    output_dir = os.path.abspath(output_dir or SCRIPT_DIR)
    os.makedirs(output_dir, exist_ok=True)
    encoder=Encoder() if os.getenv("MARATHON_OSNET") else None
    if encoder is None:
        print("OSNet disabled: set MARATHON_OSNET to the verified MSMT17 ONNX model")
    history_size = max(3, round(.5 * fps / person_step))
    print(f"Person step={person_step}, imgsz={person_imgsz}, OCR step={frame_step}, recording={started}")
    input_stem = os.path.splitext(os.path.basename(video_path))[0]
    reader_log = None
    if os.getenv("MARATHON_READER"):
        from bib_reader import ReaderLog
        reader_log = ReaderLog(os.environ["MARATHON_READER"], input_stem, fps)
        print("Bib reader:", reader_log.reader.name, "folds", reader_log.reader.folds)
    run_tag = f"botsort_reid_suc_gate_step{frame_step}_start{int(start_sec):02d}s"
    if any(os.path.exists(os.path.join(output_dir, f"{input_stem}_{run_tag}_{suffix}")) for suffix in ("review_panel.mp4", "timing.csv", "review.csv")):
        from datetime import datetime
        run_tag += "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    out_video_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_review_panel.mp4")
    render_plan = []

    model = on_gpu(model_path)
    person_model = on_gpu(person_model_path) if timing_enabled else None

    pose_model = None
    trajectory_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_tracks.jsonl")
    trajectory_file = open(trajectory_path, "w", encoding="utf-8")
    raw_records = []
    ocr_audit = []
    recent_frames = []
    frame_annotation_rows = [{
        "frame": -1,
        "timestamp_sec": "",
        "annotation_type": "timing_gate" if timing_enabled else "metadata",
        "track_id": "",
        "bib_number": "",
        "confidence": "",
        "box": str([
            timing_x_bounds[0],
            timing_line[1] + (timing_line[3] - timing_line[1]) * ((timing_x_bounds[0] - timing_line[0]) / (timing_line[2] - timing_line[0])),
            timing_x_bounds[1],
            timing_line[1] + (timing_line[3] - timing_line[1]) * ((timing_x_bounds[1] - timing_line[0]) / (timing_line[2] - timing_line[0])),
        ]) if timing_enabled else "",
        "label_x": "",
        "label_y": "",
        "details": str(list(timing_x_bounds)) if timing_enabled else "",
    }]
    bib_summary = {}
    evidence_dir = os.path.join(output_dir, "review_crops")
    os.makedirs(evidence_dir, exist_ok=True)

    # 時序記憶：短暫漏檢或 OCR 失敗時保留同一目標的號碼與位置。
    active_tracks = {}
    next_track_id = 1

    current_active_draw_boxes = []
    current_unmatched_bib_count = 0
    current_rejected_bib = []

    # BoT-SORT 保持全身人物追蹤 ID 與短期號碼投票記憶。
    all_people = {}
    identity_segments = {}
    active_people = all_people
    next_person_id = 1
    timing_events = []
    stats=Counter({k:0 for k in ("gate_pose_frames","ankle_observations","ambiguity_pose_frames",
        "torso_matches","pose_resolved_bibs","contrast_deferred","contrast_attempts","A","B","C","D")})
    quality_log=open(os.path.join(output_dir,"quality.jsonl"),"w",encoding="utf8")
    gate_log=open(os.path.join(output_dir,"gate_candidates.jsonl"),"w",encoding="utf8",buffering=1)

    frame_idx = start_frame
    last_progress_log = 0
    current_timing_events = []
    current_person_draws = []

    print("開始辨識...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        recent_frames.append((frame_idx, frame.copy()))
        recent_frames = recent_frames[-min(frame_step, 3):]
        reported_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        current_time = reported_msec / 1000.0 if reported_msec > 0 else frame_idx / fps
        elapsed_sec = current_time - start_sec

        if max_duration > 0 and elapsed_sec >= max_duration:
            print(f"已達到指定處理長度：{max_duration:.1f} 秒")
            break

        if int(current_time) // 5 > last_progress_log:
            last_progress_log = int(current_time) // 5
            progress_pct = (elapsed_sec / target_duration) * 100 if target_duration > 0 else 0
            print(f"  [進度 {progress_pct:.0f}%] 目前處理到：{current_time:.1f}s (累計鎖定 {len(bib_summary)} 位選手)...")

        pose_data=None
        current_timing_events = []
        current_person_draws = []
        current_active_draw_boxes = []
        current_unmatched_bib_count = 0
        current_rejected_bib = []

        # 每 frame_step 幀執行一次 YOLO + OCR 分析
        if frame_idx % person_step == 0:
            if timing_enabled:
                person_result = person_model.track(
                    frame, persist=True, tracker=tracker_config, conf=0.08,
                    imgsz=person_imgsz, classes=[0], max_det=120, verbose=False,
                )[0]
                person_boxes = person_result.boxes
                if person_boxes is not None and len(person_boxes) and person_boxes.id is not None:
                    observations = []
                    for coords, raw_id in zip(person_boxes.xyxy.cpu().numpy().astype(int), person_boxes.id.cpu().numpy()):
                        px1, py1, px2, py2 = coords
                        px1, py1 = max(0, px1), max(0, py1)
                        px2, py2 = min(width, px2), min(height, py2)
                        px1, py1, px2, py2 = (int(v) for v in (px1, py1, px2, py2))
                        if px2-px1 < 5 or py2-py1 < 12:
                            continue
                        observations.append((int(raw_id), (px1, py1, px2, py2)))

                    if pose_enabled and any(
                        timing_x_bounds[0]-100 <= (b[0]+b[2])/2 <= timing_x_bounds[1]+100
                        and abs(timing_line_offset(((b[0]+b[2])/2,b[3]),timing_line))<=75
                        and b[3]-b[1]>=60 and (all_people.get(identity_segments.get(r),{}).get("ever_moving",False)
                             or all_people.get(identity_segments.get(r),{}).get("seen_count",0)<history_size)
                        for r,b in observations):
                        if pose_model is None:
                            pose_model=on_gpu(pose_model_path)
                        pose_data={r:dict(box=b) for r,b in observations}
                        associate_pose(frame,pose_data,pose_model)
                        stats["gate_pose_frames"]+=1
                    observed_raw = {raw_id for raw_id, _ in observations}
                    for raw_person_id, person_bbox in observations:
                        px1, py1, px2, py2 = person_bbox
                        near_other = any(
                            other_id != raw_person_id and
                            (shared_box_fraction(person_bbox, other_box) >= .16
                             or box_center_distance(person_bbox, other_box) <= .55 * (px2 - px1))
                            for other_id, other_box in observations
                        )
                        appearance = clothing_descriptor(frame[py1:py2, px1:px2])
                        center = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
                        split_start=False
                        person_id = identity_segments.get(raw_person_id)
                        person = all_people.get(person_id)
                        if person is not None:
                            gap = frame_idx - person["last_frame"]
                            jump = box_center_distance(person_bbox, person["box"])
                            distance = clothing_distance(person.get("appearance"), appearance)
                            crowded_recently = frame_idx - person.get("crowded_frame", -999) <= .7 * fps
                            old_box = person["box"]
                            old_foot = person["last_foot"]
                            crossing_zone = timing_x_bounds[0] - 55 <= center[0] <= timing_x_bounds[1] + 55
                            stable_clothing_size = min(old_box[3] - old_box[1], py2 - py1) >= 125
                            reliable_appearance = (person.get("appearance") is not None and appearance is not None
                                                   and stable_clothing_size and py2 < height - 3)
                            # A track that abruptly moves towards the mat entrance
                            # while leaving a crowd may have jumped to the runner behind.
                            foot_reversal = ((old_foot[2] - py2) if crossing_direction == "down" else
                                             (py2 - old_foot[2])) if old_foot else 0
                            overlap = calculate_iou(person_bbox, old_box)
                            # Leaving through the bottom edge can hand the same detector
                            # track to the person behind, well past the timing gate.
                            replaced_at_exit = (
                                person["mat_time"] is not None and old_box[3] >= height - 3
                                and reliable_appearance and foot_reversal > 55
                                and distance > .105
                            )
                            changed_in_crowd = (
                                (near_other or crowded_recently) and person["seen_count"] >= 2 and
                                reliable_appearance and crossing_zone and
                                ((foot_reversal > 30 and distance > .105)
                                 or (distance > .50 and overlap < .64))
                            ) or replaced_at_exit
                            if changed_in_crowd:
                                frame_annotation_rows.append(dict(
                                    frame=frame_idx, timestamp_sec=round(current_time,3),
                                    annotation_type="identity_split", track_id=f"P{person_id}",
                                    box=str(person_bbox), details=f"appearance changed in crowd: {distance:.3f}"))
                            if changed_in_crowd or gap > fps or (overlap < 0.02
                                             and jump > max(40, (py2-py1)*0.65)):
                                split_start=True
                                person["split_retired"] = True
                                person = None
                        else:
                            # Reconnect only a uniquely supported recently lost segment.
                            recovered = reconnect(person_bbox, appearance, all_people, observed_raw,
                                frame_idx, fps, person_step, [b for r,b in observations if r != raw_person_id])
                            if recovered is not None:
                                person_id, person = recovered, all_people[recovered]
                                old_raw = person["raw_id"]
                                if identity_segments.get(old_raw) == recovered:
                                    del identity_segments[old_raw]
                                identity_segments[raw_person_id] = recovered
                                person["raw_id"] = raw_person_id
                                person.setdefault("raw_ids", [old_raw]).append(raw_person_id)
                                old_box = person["box"]
                                overlap = calculate_iou(person_bbox, old_box)
                                distance = clothing_distance(person.get("appearance"), appearance)
                                crowded_recently = frame_idx - person.get("crowded_frame", -999) <= .7 * fps
                                frame_annotation_rows.append(dict(frame=frame_idx,timestamp_sec=round(current_time,3),
                                    annotation_type="identity_reconnect",track_id=f"P{recovered}",box=str(person_bbox),
                                    details=f"raw {old_raw} -> {raw_person_id}"))
                        if person is None:
                            person_id = next_person_id
                            next_person_id += 1
                            identity_segments[raw_person_id] = person_id
                            person = {
                                "box": person_bbox, "last_frame": frame_idx, "last_foot": None, "raw_id": raw_person_id, "start_frame": frame_idx,
                                "bib_votes": {}, "bib_readings": [], "bib": "", "bib_complete": False,
                                "mat_time": None, "mat_frame": None, "mat_point": None,
                                "mat_box": None, "seen_count": 0, "center_history": [], "bottom_history": [],
                                "moving": False, "ever_moving": False,
                                "gate":Gate(timing_line,timing_x_bounds,crossing_direction,fps),
                                "observations":[], "first_seen":current_time, "split_start":split_start,
                                "closest":(float("inf"),current_time),
                            }
                            all_people[person_id] = person
                        if near_other:
                            person["crowded_frame"] = frame_idx
                        reference = person.get("appearance")
                        if reference is None:
                            person["appearance"] = appearance
                        elif not near_other and clothing_distance(reference, appearance) < .24:
                            person["appearance"] = .8 * reference + .2 * appearance
                        previous = person["last_foot"]
                        now = (current_time, center[0], py2)
                        person["box"] = person_bbox
                        person["last_frame"] = frame_idx
                        person["seen_count"] += 1
                        direction = 1 if crossing_direction == "down" else -1
                        side = direction * timing_line_offset(now[1:], timing_line)
                        history=person["center_history"]
                        history[:]=[v for v in history if current_time-v[0]<=.55]
                        span=current_time-history[0][0] if history else 0.
                        progress=side-history[0][1] if history else 0.
                        near_gate=timing_x_bounds[0]-120<=center[0]<=timing_x_bounds[1]+120 and abs(side)<145
                        person["moving"]=len(history)>=3 and span>=.23 and progress>=5 and progress/span>=20
                        person["ever_moving"] |= person["moving"]
                        history.append((current_time,side))
                        person["closest"]=min(person["closest"],(abs(side),current_time))
                        gate=person["gate"]
                        if previous is None and side>=4:
                            person["started_past_gate"]=True
                        pose=(pose_data or {}).get(raw_person_id,{})
                        person.pop("pose_torso",None)
                        if "pose_torso" in pose:
                            person["pose_torso"]=pose["pose_torso"]
                        ankle=pose.get("ankle") if near_gate else None
                        if ankle is not None:
                            stats["ankle_observations"]+=1
                        sample=(current_time,frame_idx,person_bbox,person["ever_moving"],near_other,ankle)
                        person["observations"].append(sample)
                        prior=len(gate.candidates)
                        gate.observe(*sample)
                        for candidate in gate.candidates[prior:]:
                            gate_log.write(json.dumps(dict(track=person_id,**candidate),default=json_numpy_value)+"\n")
                        if gate.result and person["mat_time"] is None:
                            person.update(gate.result)
                        if appearance is not None and abs(side)<=200 and py2-py1>=70 and py2<height-3:
                            samples=person.setdefault("outfit_samples",[])
                            if not samples or current_time-samples[-1][0]>=.20:
                                samples.append((current_time,frame_idx,appearance,bool(near_other)))
                                if len(samples)>16:
                                    samples.pop(max(range(len(samples)),key=lambda k:(samples[k][3],abs(samples[k][0]-person["closest"][1]))))
                        if encoder and abs(side)<225 and timing_x_bounds[0]-250<center[0]<timing_x_bounds[1]+250:
                            reid_sample(person,frame,person_bbox,current_time,near_other)
                            sample_parts(person,frame,pose,[b for r,b in observations if r!=raw_person_id],current_time)
                        person["last_foot"] = now
                        if reader_log is not None:
                            reader_log.add(person_id, current_time, frame, person_bbox)
                        tail = person.setdefault("trajectory_tail", [])
                        tail.append((frame_idx, person_bbox))
                        del tail[:-history_size]
                        trajectory_file.write(json.dumps(dict(frame=frame_idx,seconds=round(current_time,6),
                            track_id=f"P{person_id}",raw_tracker_id=raw_person_id,box=person_bbox,
                            moving=bool(person["moving"]),ever_moving=bool(person["ever_moving"]),
                            crowded=bool(near_other),ankle=ankle,appearance=appearance.round(5).tolist() if appearance is not None else None),separators=(",",":"))+"\n")
                        if person["moving"]:
                            person["last_moving_frame"] = frame_idx
                            current_person_draws.append((person_bbox, person_id, person.get("bib", "")))

        if reader_log is not None and frame_idx % 15 == 0:
            reader_log.flush(frame_idx, lambda pid: all_people[pid]["last_frame"])

        if frame_idx % frame_step == 0:
            detections = []
            eligible_people = {
                pid: person for pid, person in active_people.items()
                if person["last_frame"] == frame_idx and person.get("moving")
            }
            roi_jobs = []
            for person_id, person in eligible_people.items():
                px1, py1, px2, py2 = person["box"]
                person_h = py2 - py1
                person_w = px2 - px1
                rx1 = max(0, px1 + int(person_w * 0.06))
                rx2 = min(width, px2 - int(person_w * 0.06))
                ry1 = max(0, py1 + int(person_h * 0.16))
                ry2 = min(height, py1 + int(person_h * 0.78))
                roi = frame[ry1:ry2, rx1:rx2]
                if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
                    continue
                roi_jobs.append((person_id, rx1, ry1, roi))
            roi_args = dict(conf=max(0.04, conf * 0.70), imgsz=max(640, min(960, imgsz)), max_det=20, verbose=False)
            if BATCH_ROI and roi_jobs:
                # One batched call keeps the GPU busy instead of one small inference per runner.
                roi_results = []
                for k in range(0, len(roi_jobs), BATCH_ROI):
                    roi_results.extend(model.predict([job[3] for job in roi_jobs[k:k + BATCH_ROI]], **roi_args))
            else:
                roi_results = [model.predict(job[3], **roi_args)[0] for job in roi_jobs]
            for (person_id, rx1, ry1, _), roi_preds in zip(roi_jobs, roi_results):
                for roi_box in roi_preds.boxes:
                    bx1, by1, bx2, by2 = roi_box.xyxy[0].cpu().numpy().astype(int)
                    mapped = (
                        max(0, rx1 + int(bx1)), max(0, ry1 + int(by1)),
                        min(width, rx1 + int(bx2)), min(height, ry1 + int(by2)),
                    )
                    if mapped[2] - mapped[0] < 5 or mapped[3] - mapped[1] < 4:
                        continue
                    if any(calculate_iou(mapped, d["box"]) >= 0.60 for d in detections):
                        continue
                    detections.append({
                        "box": mapped, "numbers": [], "yolo_conf": float(roi_box.conf[0]),
                        "aspect": (mapped[2] - mapped[0]) / max(1.0, float(mapped[3] - mapped[1])),
                        "owner_track_id": None, "source": f"torso_roi:{person_id}",
                    })

            # Periodic whole-frame recovery; torso proposals take priority.
            periodic_scan = (frame_idx // frame_step) % max(1, round(fps / frame_step)) == 0
            needs_recovery = any(not p["bib_complete"] and p["box"][3]-p["box"][1] >= 60
                                 for p in eligible_people.values())
            if periodic_scan or (needs_recovery and (frame_idx // frame_step) % 3 == 0):
                preds = model.predict(frame, conf=conf, imgsz=imgsz, max_det=160, verbose=False)[0]
                for box in preds.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if (x2 - x1) < 5 or (y2 - y1) < 4:
                        continue
                    curr_box = (x1, y1, x2, y2)
                    detections = [item for item in detections if calculate_iou(curr_box, item["box"]) < 0.60]
                    detections.append({
                        "box": curr_box, "numbers": [], "yolo_conf": float(box.conf[0]),
                        "aspect": (x2 - x1) / max(1.0, float(y2 - y1)),
                        "owner_track_id": None, "source": "full_frame",
                    })

            visible_people = {pid: state for pid, state in active_people.items() if state["last_frame"] == frame_idx}
            if pose_data is None:
                for person in visible_people.values():
                    person.pop("pose_torso",None)
            without={i:{"box":p["box"]} for i,p in visible_people.items()}
            ambiguous = any(bib_has_ambiguous_owner(d["box"], pid, without)
                for d in detections for pid in eligible_people
                if torso_match_cost(d["box"], eligible_people[pid]["box"]) is not None)
            if pose_enabled and ambiguous and pose_data is None:
                if pose_model is None:
                    pose_model = on_gpu(pose_model_path)
                associate_pose(frame, visible_people, pose_model)
            assigned_people = assign_bibs_to_people(detections, eligible_people, frame_idx, visible_people)
            if pose_enabled and ambiguous:
                stats["ambiguous_frames"]+=1
            if pose_data is not None or (pose_enabled and ambiguous):
                stats["torso_matches"]+=sum("pose_torso" in p for p in visible_people.values())
                if pose_data is None:
                    stats["ambiguity_pose_frames"]+=1
                for det in detections:
                    owner=det["owner_track_id"]
                    if owner is not None and bib_has_ambiguous_owner(det["box"],owner,without):
                        stats["pose_resolved_bibs"]+=1
            # Save early proposals before the track has enough samples to establish motion.
            if elapsed_sec <= .6:
                unready = {pid: dict(state, moving=True) for pid, state in active_people.items()
                           if state["last_frame"] == frame_idx and pid not in eligible_people}
                proposals = [d.copy() for d in detections if d["owner_track_id"] is None]
                assign_bibs_to_people(proposals, unready, frame_idx, visible_people)
                for proposal in proposals:
                    owner = proposal["owner_track_id"]
                    if owner is None:
                        continue
                    x1, y1, x2, y2 = proposal["box"]
                    dx, dy = max(2, (x2-x1)//3), max(2, (y2-y1)//3)
                    coords = max(0,x1-dx), max(0,y1-dy), min(width,x2+dx), min(height,y2+dy)
                    left, top, right, bottom = coords
                    crop = frame[top:bottom,left:right].copy()
                    person = active_people[owner]
                    quality = crop.shape[0] * crop.shape[1] * proposal["yolo_conf"] / (1 + proposal["match_cost"])
                    if quality > person.get("opening_quality", 0):
                        person["opening_quality"] = quality
                        person["opening_crop"] = (frame_idx, current_time, proposal, coords, crop)
            for detection in detections:
                if detection["owner_track_id"] is None:
                    continue
                x1, y1, x2, y2 = detection["box"]
                box_w, box_h = x2 - x1, y2 - y1
                pad_x, pad_y = max(2, int(box_w * 0.08)), max(2, int(box_h * 0.12))
                crop = frame[max(0, y1-pad_y):min(height, y2+pad_y), max(0, x1-pad_x):min(width, x2+pad_x)]
                person = eligible_people[detection["owner_track_id"]]
                person["last_bib_box_frame"] = frame_idx
                overlap_fraction=max((shared_box_fraction(detection["box"],other["box"])
                    for other in visible_people.values() if other is not person),default=0.)
                metrics=crop_quality(crop,overlap_fraction)
                detection["metrics"]=metrics
                detection["quality"]=(.1+.9*metrics["score"])/(1+detection["match_cost"])
                quality_log.write(json.dumps(dict(frame=frame_idx,pid=detection["owner_track_id"],**metrics),default=json_numpy_value)+"\n")
                pid = detection["owner_track_id"]
                variants = [
                    ("original", (x1-pad_x, y1-pad_y, x2+pad_x, y2+pad_y)),
                    ("expanded", (x1-max(4,box_w//2), y1-max(3,box_h//2), x2+max(4,box_w//2), y2+max(3,box_h//2))),
                    ("number_row", (x1-box_w//5, y1+box_h//5, x2+box_w//5, y2+box_h//5)),
                ]
                # Tight detections can cut off the first or last digit. Keep
                # this retry inside the owner and reject competing torsos.
                owner_box = person["box"]
                wide = (max(owner_box[0],x1-box_w), y1-box_h//3,
                        min(owner_box[2],x2+box_w), y2+box_h//3)
                if (box_w < .28*(owner_box[2]-owner_box[0])
                        and not any(other != pid and torso_match_cost(wide,st["box"]) is not None
                                    for other,st in visible_people.items())):
                    variants.append(("wide_row",wide))
                for variant, coords in variants:
                    left, top, right, bottom = coords
                    left, top = max(0,left), max(0,top)
                    right, bottom = min(width,right), min(height,bottom)
                    patch = frame[top:bottom,left:right]
                    numbers, texts, reason = read_crop(ocr, patch)
                    ocr_audit.append((frame_idx, round(current_time,3), pid, variant,
                                      (left,top,right,bottom), texts, reason))
                    if numbers:
                        detection["numbers"] = numbers
                        break

            for pid, person in eligible_people.items():
                if person["bib_complete"]:
                    continue
                if abs(timing_line_offset(person["last_foot"][1:], timing_line)) > 120:
                    continue
                paired = next((item for item in detections if item["owner_track_id"] == pid), None)
                if paired is not None and paired["numbers"]:
                    continue
                alternatives = []
                for item in detections:
                    if item["owner_track_id"] is not None or item["source"] != f"torso_roi:{pid}":
                        continue
                    box = item["box"]
                    cost = torso_match_cost(box, person["box"])
                    if cost is None or bib_has_ambiguous_owner(box, pid, visible_people) or (paired and calculate_iou(box, paired["box"]) > .55):
                        continue
                    if any(other["owner_track_id"] not in (None, pid)
                           and calculate_iou(box, other["box"]) > .40 for other in detections):
                        continue
                    x1, y1, x2, y2 = box
                    dx, dy = max(4, (x2-x1)//2), max(3, (y2-y1)//2)
                    coords = max(0,x1-dx), max(0,y1-dy), min(width,x2+dx), min(height,y2+dy)
                    left, top, right, bottom = coords
                    patch = frame[top:bottom,left:right]
                    sharpness = cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    quality = (.4+.6*min(1,sharpness/250))*(.4+.6*min(1,(y2-y1)/24))/(1+cost)
                    alternatives.append((quality * item["yolo_conf"], quality, item, coords, patch))
                if not alternatives:
                    continue
                _, quality, proposal, coords, patch = max(alternatives, key=lambda item: item[0])
                numbers, texts, reason = read_crop(ocr, patch)
                ocr_audit.append((frame_idx, round(current_time,3), pid, "expanded_alternate", coords, texts, reason))
                if numbers:
                    if paired is not None:
                        paired["owner_track_id"] = None
                    proposal.update(owner_track_id=pid, quality=quality, numbers=numbers, source="expanded_alternate")
                    person["last_bib_box_frame"] = frame_idx

            # Retry contrast only after the original-color paths fail.
            for pid, person in eligible_people.items() if USE_CONTRAST else ():
                paired = next((item for item in detections if item["owner_track_id"] == pid), None)
                if paired is not None and paired["numbers"]:
                    continue
                if paired is None:
                    continue
                x1, y1, x2, y2 = paired["box"]
                pad_x, pad_y = (x2 - x1) // 5, (y2 - y1) // 4
                coords = (max(0,x1-pad_x), max(0,y1-pad_y), min(width,x2+pad_x), min(height,y2+pad_y))
                left, top, right, bottom = coords
                patch = frame[top:bottom, left:right]
                source, box = frame_idx, paired["box"]
                quality, aspect, confidence = paired["quality"], paired["aspect"], paired["yolo_conf"]
                if min(patch.shape[:2]) < 8 or any(
                    item["owner_track_id"] not in (None, pid) and calculate_iou(box, item["box"]) > .4
                    for item in detections
                ):
                    continue
                metrics=paired.get("metrics") or crop_quality(patch,0)
                if not contrast_due(person,metrics,current_time):
                    stats["contrast_deferred"]+=1
                    continue
                stats["contrast_attempts"]+=1
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                enhanced = cv2.cvtColor(BIB_CONTRAST.apply(gray), cv2.COLOR_GRAY2BGR)
                numbers, texts, reason = read_crop(ocr, enhanced)
                ocr_audit.append((source, round(current_time-(frame_idx-source)/fps,3), pid,
                                  "local_contrast", coords, texts, reason))
                if len({number for number, _ in numbers}) != 1:
                    continue
                paired.update(box=box, numbers=numbers, owner_track_id=pid,
                              source="local_contrast", quality=quality, yolo_conf=confidence, aspect=aspect)
                person["last_bib_box_frame"] = frame_idx

            for pid, person in eligible_people.items():
                saved = person.pop("opening_crop", None)
                if saved is None:
                    continue
                saved_frame, saved_time, proposal, coords, patch = saved
                if current_time - saved_time > .8:
                    continue
                numbers, texts, reason = read_crop(ocr, patch)
                ocr_audit.append((saved_frame, round(saved_time,3), pid, "opening_replay", coords, texts, reason))
                if not numbers and USE_CONTRAST and min(patch.shape[:2]) >= 8:
                    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    enhanced = cv2.cvtColor(BIB_CONTRAST.apply(gray), cv2.COLOR_GRAY2BGR)
                    numbers, texts, reason = read_crop(ocr, enhanced)
                    ocr_audit.append((saved_frame, round(saved_time,3), pid, "opening_replay_contrast", coords, texts, reason))
                if not numbers:
                    continue
                scores = {}
                for number, score in numbers:
                    scores[number] = max(scores.get(number, 0), score)
                    raw_records.append(dict(timestamp_sec=round(saved_time,3), frame=saved_frame, bib_number=f"#{number}",
                        confidence=round(score,3), box=box_text(proposal["box"]), person_track_id=f"P{pid}",
                        association_status="delayed_motion_confirmation", detector_source="opening_replay"))
                if len(scores) == 1:
                    number, score = next(iter(scores.items()))
                    update_vote(person,saved_frame,saved_time,number,score*proposal["yolo_conf"]/(1+proposal["match_cost"]))
                    person["bib"], person["bib_complete"], _ = consensus_bib(person["bib_readings"])

            owner_detections = {d["owner_track_id"]: d for d in detections if d["owner_track_id"] is not None}
            for pid, state in active_people.items():
                if state["last_frame"] != frame_idx:
                    continue
                det = owner_detections.get(pid)
                stage = ("motion_filter" if pid not in eligible_people else "no_matched_bib" if det is None
                         else "ocr_no_valid_number" if not det["numbers"] else "ocr_read")
                state.setdefault("stage_counts",Counter())[stage]+=1
                frame_annotation_rows.append(dict(frame=frame_idx, timestamp_sec=round(current_time,3),
                    annotation_type="track_diagnostic", track_id=f"P{pid}", box=str(state["box"]),
                    details=stage, bib_candidate=",".join(n for n,_ in det["numbers"]) if det else ""))
            # One candidate can vote once per person per sampled frame. Votes are
            # accumulated by persistent person ID, with geometric and detector quality.
            per_person_frame_votes = {}
            for detection in detections:
                person_id = detection["owner_track_id"]
                if person_id not in active_people or active_people[person_id]["last_frame"] != frame_idx:
                    continue
                candidate = per_person_frame_votes.setdefault(person_id, {})
                for num, score in detection["numbers"]:
                    shape_quality = max(0.0, 1.0 - abs(np.log(max(0.2, detection["aspect"]) / 2.0)))
                    evidence = (detection["quality"] * detection["yolo_conf"] * shape_quality, float(score))
                    if num not in candidate or evidence > candidate[num]:
                        candidate[num] = evidence
            for person_id, frame_votes in per_person_frame_votes.items():
                if not frame_votes:
                    continue
                # Only one number may vote for a person in one sampled frame.
                ranked = sorted(frame_votes.items(), key=lambda item: item[1][0] * item[1][1], reverse=True)
                voted_bib, (box_quality, ocr_score) = ranked[0]
                if len(ranked)>1 and ranked[1][1][0]*ranked[1][1][1] >= .8*box_quality*ocr_score:
                    continue
                votes = active_people[person_id]["bib_votes"].setdefault(voted_bib, [0, 0.0])
                votes[0] += 1
                votes[1] += ocr_score * max(0.1, box_quality)
                person = active_people[person_id]
                evidence = (voted_bib, ocr_score * max(0.02, box_quality))
                update_vote(person,frame_idx,current_time,*evidence)
                person["bib"], person["bib_complete"], agreeing = consensus_bib(person["bib_readings"])
                person["bib_complete"] = bool(person["bib_complete"] and agreeing >= 2)
                if person["bib_complete"]:
                    person.setdefault("first_provisional",current_time)

            # 全域一對一配對，避免多個相鄰號碼框被串到同一條記憶。
            # 使用上一段位移預測位置，短暫遮擋後回來時仍可接回原 track。
            candidates = []
            for di, detection in enumerate(detections):
                for tid, track in active_tracks.items():
                    gap = frame_idx - track["last_frame"]
                    predicted = tuple(track["box"][i] + track["velocity"][i] * gap for i in range(4))
                    dist = box_center_distance(detection["box"], predicted)
                    gate = min(180.0, max(70.0, 0.75 * max(detection["box"][2] - detection["box"][0], detection["box"][3] - detection["box"][1]) + 5.0 * gap))
                    iou = calculate_iou(detection["box"], predicted)
                    if dist <= gate or iou >= 0.08:
                        candidates.append((dist - iou * 40.0, di, tid))
            candidates.sort()
            detection_to_track = {}
            used_tracks = set()
            for _, di, tid in candidates:
                if di not in detection_to_track and tid not in used_tracks:
                    detection_to_track[di] = tid
                    used_tracks.add(tid)

            detected_this_frame = []
            for di, detection in enumerate(detections):
                curr_box, numbers = detection["box"], detection["numbers"]
                tid = detection_to_track.get(di)
                if tid is None:
                    tid = next_track_id
                    next_track_id += 1
                    active_tracks[tid] = {
                        "box": curr_box, "prev_box": curr_box, "velocity": (0, 0, 0, 0),
                        "bib": "", "conf": 0.0, "last_frame": frame_idx,
                        "owner_track_id": None,
                    }
                else:
                    track = active_tracks[tid]
                    gap = max(1, frame_idx - track["last_frame"])
                    velocity = tuple((curr_box[i] - track["box"][i]) / gap for i in range(4))
                    track["velocity"] = tuple(0.65 * track["velocity"][i] + 0.35 * velocity[i] for i in range(4))
                    track["prev_box"] = track["box"]
                    track["box"] = curr_box
                    track["last_frame"] = frame_idx

                track = active_tracks[tid]
                owner_id = detection.get("owner_track_id")
                if track.get("owner_track_id") != owner_id:
                    # Never carry a memorized number across different people or
                    # from an unassociated sign into a person track.
                    track["bib"], track["conf"] = "", 0.0
                track["owner_track_id"] = owner_id
                if owner_id is None:
                    current_unmatched_bib_count += 1
                    current_rejected_bib.append(detection)
                if not numbers:
                    continue
                for num, score in numbers:
                    accepted_person = active_people.get(owner_id) if owner_id is not None else None
                    associated = bool(
                        accepted_person and accepted_person["last_frame"] == frame_idx
                        and accepted_person.get("moving")
                    )
                    raw_records.append({
                        "timestamp_sec": round(current_time, 3), "frame": frame_idx,
                        "bib_number": f"#{num}", "confidence": round(float(score), 3),
                        "box": f"[{curr_box[0]},{curr_box[1]},{curr_box[2]},{curr_box[3]}]",
                        "person_track_id": f"P{owner_id}" if associated else "",
                        "association_status": "torso_match_moving_track" if associated else "unmatched_or_not_moving",
                        "detector_source": detection.get("source", "full_frame"),
                    })
                    if not associated:
                        continue
                    if not track["bib"] or should_replace_bib(track["bib"], track["conf"], num, score):
                        track["bib"], track["conf"] = num, score
                    person = accepted_person
                    confirmed = bool(person["bib_complete"] and person["bib"] == num)
                    detected_this_frame.append((curr_box, num, float(score), owner_id, confirmed))
                    if confirmed:
                        summary_key = f"{owner_id}:{person['bib']}"
                        if summary_key not in bib_summary:
                            bib_summary[summary_key] = {
                                "bib": person["bib"], "track_id": owner_id, "count": 1,
                                "max_conf": float(score), "first_time": current_time, "last_time": current_time,
                            }
                            print(f"  [{current_time:5.2f}s] ★ 多影格確認跑者 #{person['bib']} (track {owner_id})")
                        else:
                            bib_summary[summary_key]["count"] += 1
                            bib_summary[summary_key]["max_conf"] = max(bib_summary[summary_key]["max_conf"], float(score))
                            bib_summary[summary_key]["last_time"] = current_time

            # 僅保留目前幀真正活躍的框
            current_active_draw_boxes = detected_this_frame
            current_person_draws = [
                (person["box"], person_id, person.get("bib", ""))
                for person_id, person in active_people.items()
                if person["last_frame"] == frame_idx
            ]

            # 清理過期追蹤目標
            for tid in list(active_tracks.keys()):
                if frame_idx - active_tracks[tid]["last_frame"] > max(10, int(fps * 1.5)):
                    del active_tracks[tid]

        # 每個輸出影格顯示最近一次人體追蹤框；取樣間隔內短暫沿用框，避免 ID 閃爍。
        if timing_enabled:
            # Keep all person tracks internally for association/timing, but only
            # draw people with forward motion in the roadway. The previous version
            # replaced the moving-runner list with every active person, which made
            # stationary staff and spectators look like participants.
            current_person_draws = [
                (person["box"], person_id, person.get("bib", ""))
                for person_id, person in active_people.items()
                if (0 <= frame_idx - person["last_frame"] < person_step
                    and person["seen_count"] >= 3
                    and (bool(person["gate"].pending) or person["moving"] or (person["ever_moving"]
                         and frame_idx - person.get("last_moving_frame", -999) <= .35 * fps))
                    and (person["mat_time"] is not None or bool(person["bib"]) or bool(person["gate"].pending)
                         or frame_idx - person.get("last_bib_box_frame", -10000) <= .35*fps
                         or (timing_x_bounds[0]-170 <= person["last_foot"][1] <= timing_x_bounds[1]+80
                             and abs(timing_line_offset(person["last_foot"][1:], timing_line)) <= 100)))
            ]

        if save_video:
            render_plan.append((frame_idx, current_time, current_person_draws, current_active_draw_boxes,
                                current_unmatched_bib_count, current_rejected_bib, current_timing_events,
                                len(timing_events)))
        frame_idx += 1

    trajectory_file.close()
    if encoder:
        encoder.encode(all_people)
        encoder.encode({(pid,k):v for pid,p in all_people.items() for k,v in p.get("parts",{}).items()})
        stats["osnet_tracks"]=sum(len(p.get("embeddings",[]))>=2 for p in all_people.values())
    quality_log.close()
    gate_log.close()
    for state in all_people.values():
        gate=state["gate"]
        gate.recover(state["observations"])
        bridge(gate,state["observations"])
        if retry_gap(cap,gate,state["observations"]):
            stats["flow_rts"]+=1
        if gate.result:
            state.update(gate.result)
    aliases=stitch(all_people,timing_line,timing_x_bounds,crossing_direction,fps,cap)
    if reader_log is not None:
        stats.update(reader_log.finish(aliases, os.path.join(output_dir, f"{input_stem}_{run_tag}_reader.jsonl")))
    from reverse_lookup import reverse_pass
    reverse_pass(cap,all_people,encoder,start_frame,stats)
    stats["rts_bracket"]=sum(p.get("timing_source")=="rts_bracket" for p in all_people.values())
    with open(os.path.join(output_dir,"recovery.json"),"w",encoding="utf8") as file:
        tracks={}
        for pid,state in all_people.items():
            if not state.get("observations") or pid in aliases:
                continue
            obs=state["observations"]
            tracks[f"P{pid}"]=dict(embeddings=state.get("embeddings",[]),parts=state.get("parts",{}),
                reverse=state.get("reverse_observations",[]),first=obs[:6],last=obs[-6:],head=[o for o in obs if o[0]<3],
                tail=[o for o in obs if o[0]>=frame_idx/fps-3],
                nearby=[o for o in obs if abs(o[0]-(state["mat_time"] if state["mat_time"] is not None else state["closest"][1]))<=1.6],
                joins=state.get("join_evidence",[]))
        json.dump(dict(line=timing_line,bounds=timing_x_bounds,direction=crossing_direction,
                       fps=fps,tracks=tracks,size=[width,height],start=start_sec,end=frame_idx/fps),file,default=json_numpy_value)
    stats["offline_stitches"]=len(aliases)
    stats["stable_bracket"]=sum(p.get("timing_source")=="stable_bracket" for p in all_people.values())
    stats["rejected_positions"]=sum(len(p["gate"].rejected) for p in all_people.values())
    for old,new in aliases.items():
        frame_annotation_rows.append(dict(frame=-1,annotation_type="offline_stitch",
            track_id=f"P{new}",details=f"P{old} -> P{new}"))
    for row in raw_records:
        if row["person_track_id"]:
            pid=int(row["person_track_id"][1:])
            row["person_track_id"]=f"P{aliases.get(pid,pid)}"
    ocr_audit=[(f,t,aliases.get(pid,pid),*rest) for f,t,pid,*rest in ocr_audit]
    for pid,p in all_people.items():
        p["bib"],p["bib_complete"],_=consensus_bib(p["bib_readings"])
    finalize_bib_identities(cap, all_people, raw_records, ocr_audit, ocr, fps)
    # Recover local brackets before rendering so the panel and timing CSV agree.
    confirmed_counts=Counter(p["bib"] for p in all_people.values() if p["bib_complete"])
    for p in all_people.values():
        if p["bib_complete"] and confirmed_counts[p["bib"]]==1 and p["mat_time"] is None:
            bridge(p["gate"],p["observations"],True)
            if p["gate"].result:
                p.update(p["gate"].result)
                p["timing_source"]="same_station_rts"
                stats["confirmed_local_rts"]+=1
        p["estimate"]=p["gate"].estimate() if p["ever_moving"] else None
        stats[p.get("timing_grade","C" if p["estimate"] else "D")]+=int(
            p["ever_moving"] or bool(p["gate"].candidates or p["bib"]))
    timing_events=sorted(((pid,p["mat_time"]) for pid,p in all_people.items()
                          if p["mat_time"] is not None),key=lambda v:v[1])
    with open(os.path.join(output_dir,"gate_final.jsonl"),"w",encoding="utf8") as final_log:
        for pid,state in all_people.items():
            final_log.write(json.dumps(dict(track_id=f"P{pid}",crossings=state["gate"].candidates,
                rejected=state["gate"].rejected,joined=state.get("joined_segments",[])),
                default=json_numpy_value)+"\n")
    confirmed_by_number={}
    for pid,p in all_people.items():
        if p["bib_complete"] and p["mat_time"] is not None:
            confirmed_by_number.setdefault(p["bib"],set()).add(pid)
    for row in raw_records:
        if row["person_track_id"]:
            state=all_people[int(row["person_track_id"][1:])]
            if confirmed_by_number.get(row["bib_number"][1:],set())-{int(row["person_track_id"][1:])}:
                state.setdefault("rival_numbers",set()).add(row["bib_number"])
            state["first_read"]=min(state.get("first_read",float("inf")),row["timestamp_sec"])
    with open(os.path.join(output_dir,f"{input_stem}_{run_tag}_vote_groups.jsonl"),"w",encoding="utf-8") as vote_file:
        for pid,state in all_people.items():
            vote_file.write(json.dumps(dict(track_id=f"P{pid}",groups=state.get("time_groups",{}),
                final_bib=state["bib"],final_confirmed=state["bib_complete"],
                competing_candidates=state.get("display_candidates",[])),ensure_ascii=False)+"\n")
    partial_by_track = {}
    with open(os.path.join(output_dir, f"{input_stem}_{run_tag}_reads.jsonl"), "w", encoding="utf-8") as reads_file:
        for f,t,pid,variant,box,texts,reason in ocr_audit:
            partials = sorted({partial_number(text) for text,score,_ in texts if score >= OCR_MIN_SCORE} - {""})
            if partials:
                partial_by_track.setdefault(pid,set()).update(partials)
            reads_file.write(json.dumps(dict(frame=f,seconds=t,track_id=f"P{pid}",variant=variant,box=box,
                texts=texts,result=reason,partial_candidates=partials),ensure_ascii=False,default=json_numpy_value)+"\n")
    for pid, values in partial_by_track.items():
        if pid in all_people:
            all_people[pid]["partial_candidates"] = sorted(values)
    stats["D"]=sum(p["mat_time"] is None and not p["estimate"] and
        bool(p["ever_moving"] or p["gate"].candidates or p["bib"] or p.get("partial_candidates")) for p in all_people.values())
    with open(os.path.join(output_dir,f"{input_stem}_{run_tag}_meta.json"),"w",encoding="utf-8") as meta:
        json.dump(dict(source_file=os.path.basename(video_path),station=checkpoint,fps=fps,frame_size=[width,height],
            diagnostics=dict(stats),aliases=aliases,line=timing_line,bounds=timing_x_bounds,direction=crossing_direction,start=start_sec,duration=max_duration,
            frame_step=frame_step,person_step=person_step,person_imgsz=person_imgsz,recording_start=started.isoformat() if started else None, processed_end=frame_idx/fps),meta,indent=2)

    # Store only annotations during inference, then decode the same input for a
    # single render using finalized identities consistently across all frames.
    if save_video:
        cap.set(cv2.CAP_PROP_POS_FRAMES, render_plan[0][0] if render_plan else start_frame)
        writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (width + REVIEW_PANEL_WIDTH, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create {out_video_path}")
        for (frame_idx, current_time, current_person_draws, current_active_draw_boxes,
             current_unmatched_bib_count, current_rejected_bib, current_timing_events,
             event_count) in render_plan:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot reread source frame {frame_idx}")
            current_person_draws=[(box,aliases.get(pid,pid),n) for box,pid,n in current_person_draws]
            current_active_draw_boxes=[(box,n,sc,aliases.get(pid,pid),confirmed)
                                      for box,n,sc,pid,confirmed in current_active_draw_boxes]
            visible_events=[e for e in timing_events if all_people[e[0]]["mat_sample_frame"]<=frame_idx]
            current_timing_events=[e for e in visible_events if all_people[e[0]]["mat_sample_frame"]==frame_idx]
            panel = np.full((height, REVIEW_PANEL_WIDTH, 3), (32, 32, 32), dtype=np.uint8)
            cv2.putText(panel, "PERSON ID / BIB REVIEW", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, f"t={current_time:.2f}s  frame={frame_idx}  {clock(started,current_time)}", (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
            sampled_this_frame = frame_idx % frame_step == 0
            sample_text = "OCR analyzed this frame" if sampled_this_frame else "No OCR sample this frame"
            cv2.putText(panel, sample_text, (14, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
            if timing_enabled:
                slope = (timing_line[3] - timing_line[1]) / (timing_line[2] - timing_line[0])
                gate_y_start = timing_line[1] + slope * (timing_x_bounds[0] - timing_line[0])
                gate_y_end = timing_line[1] + slope * (timing_x_bounds[1] - timing_line[0])
                cv2.putText(panel, f"{checkpoint} gate ({timing_x_bounds[0]:.0f},{gate_y_start:.0f})-({timing_x_bounds[1]:.0f},{gate_y_end:.0f})", (14, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA)

            cv2.putText(panel, f"Matched bibs: {len(current_active_draw_boxes)} | unmatched: {current_unmatched_bib_count}", (14, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 255, 80), 1, cv2.LINE_AA)
            row_y = 145
            for index, ((bx1, by1, bx2, by2), b_bib, b_conf, owner_id, confirmed) in enumerate(current_active_draw_boxes[:2]):
                crop = frame[max(0, by1):min(height, by2), max(0, bx1):min(width, bx2)]
                if crop.size:
                    crop_h, crop_w = crop.shape[:2]
                    scale = min((REVIEW_PANEL_WIDTH - 28) / max(1, crop_w), 58 / max(1, crop_h), 5.0)
                    thumb = cv2.resize(crop, (max(1, int(crop_w * scale)), max(1, int(crop_h * scale))), interpolation=cv2.INTER_CUBIC)
                    thumb_y = min(row_y, height - thumb.shape[0] - 5)
                    panel[thumb_y:thumb_y + thumb.shape[0], 14:14 + thumb.shape[1]] = thumb
                prefix = "#" if all_people[owner_id]["bib_complete"] and all_people[owner_id]["bib"] == b_bib else "?"
                cv2.putText(panel, f"{prefix}{b_bib}  {b_conf*100:.0f}%  P{owner_id}", (14, row_y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 255, 80) if prefix == "#" else (0, 190, 255), 1, cv2.LINE_AA)
                cv2.putText(panel, f"box {bx1},{by1},{bx2},{by2}", (14, row_y + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA)
                row_y += 112
                if row_y > height - 120:
                    cv2.putText(panel, f"+ {len(current_active_draw_boxes)-index-1} more", (14, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
                    break

            if not current_active_draw_boxes:
                empty_text = (f"No matched bib; unmatched candidates: {current_unmatched_bib_count}"
                              if sampled_this_frame else "No OCR sample this frame")
                cv2.putText(panel, empty_text, (14, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)

            card = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(card)
            card_y = 368
            draw.text((14, card_y), "最終身分及通過紀錄 A直接 B內插 C估算", font=ROSTER_FONT, fill="#a9d5ee")
            card_y += 27
            recent_ids = {pid for pid, _ in visible_events[-3:]}
            visible_ids = [pid for _, pid, _ in current_person_draws if pid not in recent_ids]
            visible_ids.sort(key=lambda pid: (not bool(all_people[pid]["bib"]), -all_people[pid]["box"][3]))
            visible_times = dict(visible_events)
            entries = list(reversed(visible_events[-3:]))
            if len(visible_ids)>3:
                offset=(frame_idx//max(1,round(fps)))%len(visible_ids)
                visible_ids=visible_ids[offset:]+visible_ids[:offset]
            entries.extend((pid,visible_times.get(pid)) for pid in visible_ids[:3])
            selected_ids = {pid for pid, _ in entries}
            for _, pid, _ in current_person_draws:
                if pid not in selected_ids and all_people[pid].get("display_candidates"):
                    entries.append((pid, visible_times.get(pid)))
            for pid, crossing_time in entries:
                state = all_people[pid]
                roster_entry = ROSTER.get(state["bib"]) if state["bib_complete"] else None
                if crossing_time is None:
                    est=state["estimate"]
                    if est and current_time>=est["seconds"]:
                        time_label="C 估算 ～"+(clock(started,est["seconds"]) or str(est["seconds"]))
                    else:
                        time_label="D 未確認過線" if state["mat_time"] is None else "追蹤中"
                else:
                    duplicate = roster_entry and any(
                        t < crossing_time and all_people[i]["bib_complete"] and all_people[i]["bib"] == state["bib"]
                        for i, t in visible_events)
                    time_label = ("通過 " + clock(started, crossing_time) if started else f"通過 {crossing_time:.2f} 秒")
                    time_label=state["timing_grade"]+" "+time_label.replace("通過 ","通過 ～" if state["timing_grade"]=="B" else "通過 ")
                    if duplicate:
                        time_label += " 重複?"
                text = f"#{state['bib']}  {roster_entry['name']}" if roster_entry else f"P{pid}  號碼待確認"
                options = state.get("display_candidates", [state["bib"]] if state["bib"] else [])
                if not roster_entry:
                    options = options + [f"partial:{v}" for v in state.get("partial_candidates", [])]
                candidate_lines = [", ".join(options[i:i+7]) for i in range(0,len(options),7)] if not roster_entry else []
                if candidate_lines:
                    text = f"P{pid}  候選待確認"
                if candidate_lines:
                    import textwrap
                    candidate_lines=textwrap.wrap(", ".join(options),width=41)
                    capacity=max(1,min(3,(height-card_y-26)//19))
                    if len(candidate_lines)>capacity:
                        pos=(frame_idx//max(1,round(fps)))%len(candidate_lines)
                        candidate_lines=[candidate_lines[(pos+j)%len(candidate_lines)] for j in range(capacity)]
                if state.get("rival_numbers"):
                    time_label+=" *"
                row_height = 24 + 19 * (len(candidate_lines) or int(bool(roster_entry)))
                if card_y + row_height > height:
                    continue
                draw.text((14, card_y), f"{text}   {time_label}", font=ROSTER_FONT,
                          fill="#8de6a8" if roster_entry else "#ffda83")
                if roster_entry:
                    draw.text((14, card_y + 22), f"{roster_entry['race']}  ·  {roster_entry['division']}",
                              font=ROSTER_FONT, fill="#d8e1e8")
                for index, line in enumerate(candidate_lines):
                    draw.text((14, card_y+20+index*19), line, font=ROSTER_FONT, fill="#ffda83")
                card_y += row_height
            panel = cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)

            for (px1, py1, px2, py2), person_id, person_bib in current_person_draws:
                person_state = all_people[person_id]
                bib_confirmed = bool(person_state.get("bib_complete"))
                person_color = (0, 210, 0) if bib_confirmed else (0, 215, 255)
                cv2.rectangle(frame, (px1, py1), (px2, py2), person_color, 2)
                candidate_bib = person_state.get("bib", "")
                person_label = (f"P{person_id} #{candidate_bib}" if bib_confirmed
                                else f"P{person_id} ?{candidate_bib}" if candidate_bib
                                else f"P{person_id} ?")
                options = person_state.get("display_candidates", [])
                if options:
                    extra = f" +{len(options)-1}" if len(options) > 1 else ""
                    person_label = f"P{person_id} ?{options[0]}{extra}"
                (label_w, label_h), baseline = cv2.getTextSize(person_label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                label_x = min(max(0, px1), max(0, width - label_w - 8))
                label_y = max(0, py1 - label_h - baseline - 8)
                cv2.rectangle(frame, (label_x, label_y), (label_x + label_w + 8, label_y + label_h + baseline + 8), person_color, -1)
                cv2.putText(frame, person_label, (label_x + 4, label_y + label_h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2, cv2.LINE_AA)
                frame_annotation_rows.append({
                    "frame": frame_idx,
                    "timestamp_sec": f"{current_time:.3f}",
                    "annotation_type": "person",
                    "track_id": f"P{person_id}",
                    "bib_number": f"#{all_people[person_id]['bib']}" if all_people[person_id]["bib_complete"] else "",
                    "bib_candidate": f"#{candidate_bib}" if candidate_bib else "",
                    "confidence": "",
                    "box": str([int(px1), int(py1), int(px2), int(py2)]),
                    "label_x": px1,
                    "label_y": min(height - 4, py2 + 20),
                    "details": f"passage_or_bib_linked_track; bib_candidate={candidate_bib}; bib_confirmed={bib_confirmed}",
                })
            for detection in current_rejected_bib:
                bx1, by1, bx2, by2 = detection["box"]
                observed = ",".join(f"#{n}" for n, _ in detection.get("numbers", []))
                frame_annotation_rows.append({
                    "frame": frame_idx, "timestamp_sec": f"{current_time:.3f}",
                    "annotation_type": "bib_rejected", "track_id": "", "bib_number": observed,
                    "confidence": f"{detection['yolo_conf']:.4f}",
                    "box": str([int(bx1), int(by1), int(bx2), int(by2)]),
                    "label_x": "", "label_y": "",
                    "details": "號碼布候選未配到道路內、前進中的人物軀幹；不作身分確認",
                })
            if timing_enabled:
                for person_id, crossing_time in current_timing_events:
                    person = all_people[person_id]
                    px, py = person["mat_point"]
                    frame_annotation_rows.append({
                        "frame": frame_idx,
                        "timestamp_sec": f"{current_time:.3f}",
                        "annotation_type": "crossing",
                        "track_id": f"P{person_id}",
                        "bib_number": f"#{person['bib']}" if person["bib_complete"] else "",
                        "confidence": "",
                        "box": str([float(v) for v in person.get("mat_box", [])]),
                        "label_x": f"{px:.1f}",
                        "label_y": f"{py:.1f}",
                        "details": f"{crossing_time:.3f}s",
                    })
            for bib_index, ((bx1, by1, bx2, by2), b_bib, b_conf, owner_id, confirmed) in enumerate(current_active_draw_boxes):
                confirmed = all_people[owner_id]["bib_complete"] and all_people[owner_id]["bib"] == b_bib
                blabel = f"#{b_bib} ({b_conf*100:.0f}%)"
                frame_annotation_rows.append({
                    "frame": frame_idx,
                    "timestamp_sec": f"{current_time:.3f}",
                    "annotation_type": "bib",
                    "track_id": f"P{owner_id}",
                    "bib_number": f"#{b_bib}" if confirmed else "",
                    "confidence": f"{b_conf:.4f}",
                    "box": str([int(bx1), int(by1), int(bx2), int(by2)]),
                    "label_x": width + 14,
                    "label_y": 145 + bib_index * 112 + 76,
                    "details": f"person_track={owner_id}; {'confirmed' if confirmed else 'candidate_only'}",
                })
            review_frame = np.empty((height, width + REVIEW_PANEL_WIDTH, 3), dtype=np.uint8)
            review_frame[:, :width] = frame
            review_frame[:, width:] = panel
            writer.write(review_frame)

    evidence=[]
    for pid, state in all_people.items():
        if state["mat_time"] is not None:
            x1,y1,x2,y2=state["mat_box"]
            evidence_frame=state["mat_sample_frame"]
        else:
            if not (state["ever_moving"] or state["bib"] or state.get("partial_candidates") or state["gate"].candidates):
                continue
            _,evidence_frame,(x1,y1,x2,y2),*_=min(state["observations"],key=lambda v:(v[4],abs(v[0]-state["closest"][1])))
        evidence.append((int(evidence_frame),pid,(x1,y1,x2,y2)))
    # In frame order: step forward with grab() over short gaps instead of one seek per runner.
    position,original,ok=None,None,False
    for evidence_frame,pid,(x1,y1,x2,y2) in sorted(evidence,key=lambda item:item[:2]):
        state=all_people[pid]
        if position!=evidence_frame:
            if position is None or not 0<evidence_frame-position<=90:
                cap.set(cv2.CAP_PROP_POS_FRAMES,evidence_frame)
            else:
                for _ in range(evidence_frame-position-1):
                    cap.grab()
            ok, original = cap.read()
            position=evidence_frame
        if not ok:
            continue
        state["evidence_box"]=str([x1,y1,x2,y2])
        if not state["bib_complete"] or state["mat_time"] is None:
            patch=original[max(0,y1):y2,max(0,x1):x2]
            if patch.size:
                path=os.path.join(evidence_dir,f"P{pid:04d}_evidence.jpg")
                success,encoded=cv2.imencode(".jpg",patch,[cv2.IMWRITE_JPEG_QUALITY,94])
                if success:
                    encoded.tofile(path)
                    state["evidence_path"]=os.path.relpath(path,output_dir)
        garment = original[y1 + round((y2-y1)*.22):y2, x1:x2]
        if garment.size and (state["mat_time"] is not None or state["bib"] or state.get("partial_candidates") or state["gate"].candidates):
            path = os.path.join(evidence_dir, f"P{pid:04d}_outfit.jpg")
            ok, encoded = cv2.imencode(".jpg", garment)
            if ok:
                encoded.tofile(path)
                state["outfit_crop"] = os.path.relpath(path, output_dir)
                state["outfit_frame"] = evidence_frame

    with open(os.path.join(output_dir,"ocr_attempts.csv"),"w",newline="",encoding="utf-8-sig") as audit:
        out = csv.writer(audit)
        out.writerow(["frame","seconds","person_id","variant","original_frame_box","ocr_text_score_reason","result"])
        out.writerows(ocr_audit)
    export_quality(output_dir,aliases,all_people,ocr_audit)
    cap.release()
    if writer is not None:
        writer.release()
        print(f"\n[輸出完成] 已生成精準校正標註影片：{out_video_path}")

    annotations_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_frame_annotations.csv")
    with open(annotations_path, "w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "frame", "timestamp_sec", "annotation_type", "track_id", "bib_number", "bib_candidate",
            "confidence", "box", "label_x", "label_y", "details",
        ]
        annotations_writer = csv.DictWriter(f, fieldnames=fields)
        annotations_writer.writeheader()
        annotations_writer.writerows(frame_annotation_rows)
    print(f"[輸出完成] 逐影格標註紀錄：{annotations_path} (共 {len(frame_annotation_rows)-1} 筆標註)")

    export_tables(all_people,raw_records,output_dir,input_stem,run_tag,video_path,checkpoint,started,timing_enabled)


def export_quality(output_dir,aliases,people,audit):
    attempts={}
    for f,t,pid,variant,box,texts,reason in audit:
        attempts.setdefault((pid,f),[]).append([variant,reason,[(str(k),round(float(v),3)) for k,v,_ in texts]])
    with open(os.path.join(output_dir,"quality.jsonl"),encoding="utf8") as src, open(
            os.path.join(output_dir,"ocr_quality.csv"),"w",encoding="utf-8-sig",newline="") as dst:
        fields="track_id frame width height laplacian tenengrad edge_density contrast exposure occlusion score frame_vote weight independent attempts".split()
        writer=csv.DictWriter(dst,fieldnames=fields)
        writer.writeheader()
        for line in src:
            row=json.loads(line)
            raw=row.pop("pid")
            pid=aliases.get(raw,raw)
            f=row["frame"]
            state=people[pid]
            _,n,w=state.get("vote_pool",{}).get(f,(None,"",""))
            row.update(track_id=f"P{pid}",frame_vote=n,weight=w,independent=f in state.get("time_groups",{}),
                       attempts=json.dumps(attempts.get((pid,f),[]),ensure_ascii=False))
            writer.writerow(row)


def issue_codes(state,numbers):
    codes=[]
    gate=state["gate"]
    if state["mat_time"] is None:
        if state.get("estimate"):
            codes.append("estimate_only")
        if state.get("split_start") or state.get("split_retired"):
            codes.append("track_split")
        if gate.rejected:
            codes.append("unstable_box")
        if state.get("started_past_gate"):
            codes.append("late_start")
        codes.extend(sorted({c["reason"] for c in gate.candidates if c["reason"]!="accepted"}))
        if not codes:
            codes.append("no_bracket")
    if not state["bib_complete"]:
        counts=state.get("stage_counts",{})
        if state.get("digit_disagreement"):
            codes.append("digit_disagreement")
        if len(numbers)>1:
            codes.append("ocr_conflict")
        elif numbers:
            codes.append("insufficient_votes")
        elif state.get("partial_candidates"):
            codes.append("partial_digits")
        elif counts.get("ocr_no_valid_number"):
            codes.append("ocr_empty")
        elif counts.get("no_matched_bib"):
            codes.append("no_bib_match")
        else:
            codes.append("no_eligible_sample")
    return "|".join(codes)


def export_tables(all_people,raw_records,output_dir,input_stem,run_tag,video_path,checkpoint,started,timing_enabled):
    """Serialize finalized evidence independently of video rendering and model inference."""
    if timing_enabled:
        timing_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_timing.csv")
        timing_rows = []
        review_rows = []
        for person_id, person in all_people.items():
            if person["mat_time"] is None:
                if person.get("ever_moving") or person["gate"].candidates or person.get("bib") or person.get("partial_candidates"):
                    review_rows.append({
                        "runner_track_id": f"P{person_id}",
                        "candidate_bib": f"#{person['bib']}" if person["bib"] else "",
                        "bib_confirmed": person["bib_complete"], "candidate_crossing_time_sec": "",
                        "review_reason": ("僅有速度估算，沒有正式時間" if person["estimate"] else
                                          "偵測點在計時線有效範圍外" if person["gate"].candidates and all(c["reason"]=="outside_gate" for c in person["gate"].candidates) else
                                          "追蹤起於計時線後側，缺少同一人的過線前證據"
                                          if person.get("started_past_gate") else
                                          "道路內有前進軌跡，但未確認穿越計時線；需人工檢視"),
                        "evidence_box": str(list(person["box"])), "evidence_crop": "",
                    })
                continue
            timing_rows.append({
                "runner_track_id": f"P{person_id}",
                "passer_status": "bib_confirmed" if person["bib_complete"] else "unknown_bib_review",
                "bib_number": f"#{person['bib']}" if person["bib_complete"] else "",
                "bib_candidate": f"#{person['bib']}" if person["bib"] else "",
                "bib_complete": person["bib_complete"],
                "bib_vote_count": sum(n == person["bib"] for n, _ in person["bib_readings"]) if person["bib"] else 0,
                "first_mat_time_sec": f"{person['mat_time']:.2f}",
                "crossing_frame_estimate": person["mat_frame"],
                "person_box_at_crossing": str(list(person["mat_box"])),
                "crossing_point": f"[{person['mat_point'][0]:.1f},{person['mat_point'][1]:.1f}]",
                "timing_method": "gate_signed_distance_bbox_with_optional_ankle_interpolation",
                "timing_evidence": person.get("timing_source","short_gap_interpolation" if person.get("mat_bridged") else "continuous_track"),
                "outfit_descriptors": json.dumps(descriptors(person),separators=(",",":")),
            })
            if not person["bib_complete"]:
                review_rows.append({"runner_track_id": f"P{person_id}", "candidate_bib": f"#{person['bib']}" if person["bib"] else "", "bib_confirmed": False, "candidate_crossing_time_sec": f"{person['mat_time']:.2f}", "review_reason": "已記錄通過時間，但號碼未知或未達多影格一致確認", "evidence_box": str(list(person["mat_box"])), "evidence_crop": person.get("evidence_path", "")})
        candidate_numbers = {}
        for record in raw_records:
            candidate_numbers.setdefault(record["person_track_id"], set()).add(record["bib_number"])
        for row in timing_rows + review_rows:
            track_id = row["runner_track_id"]
            state = all_people[int(track_id[1:])]
            row["absolute_time"] = timestamp(started, row.get("first_mat_time_sec",row.get("candidate_crossing_time_sec")))
            est=state.get("estimate") or {}
            if "evidence_crop" in row:
                row["evidence_crop"]=state.get("evidence_path","")
                row["evidence_box"]=state.get("evidence_box",row["evidence_box"])
            issues=issue_codes(state,candidate_numbers.get(track_id,set()))
            if "review_reason" in row:
                row["review_reason"]+=" ["+issues+"]"
            row.update(join_evidence=json.dumps(state.get("join_evidence",[])),issue_codes=issues,
                       digit_support=json.dumps(digit_support(state)),joined_segments="|".join(state.get("joined_segments",[])),
                       rejected_positions=json.dumps(state["gate"].rejected),stage_counts=json.dumps(state.get("stage_counts",{})),
                       timing_grade=state.get("timing_grade","C" if est else "D"),
                       recheck_frames="|".join(map(str,state.get("recheck_frames",()))),
                       decision_method="conflict_reread" if state.get("recheck_winner") else "vote" if state["bib_complete"] else "pending",
                       candidate_conflicts="|".join(sorted(state.get("rival_numbers",()))),
                       first_seen_sec=state["first_seen"],last_seen_sec=state["last_foot"][0],
                       nearest_sec=state["closest"][1], first_read_sec=state.get("first_read",""),
                       first_provisional_sec=state.get("first_provisional",""),
                       time_confirmed_sec=state.get("confirmed_at",""),edge_tolerance=state.get("edge",False),
                       estimate_sec=est.get("seconds",""),estimate_clock=timestamp(started,est.get("seconds")),
                       fit_error_sec=est.get("fit_error_sec",""),residual_px=est.get("residual_px",""),
                       masked_error_sec=state["gate"].masked_error(),
                       crossing_candidates=json.dumps(state["gate"].candidates,default=json_numpy_value),
                       outfit_descriptors=json.dumps(descriptors(state),separators=(",",":")))
            row.update(checkpoint=checkpoint, source_file=os.path.basename(video_path),
                       raw_tracker_id=state["raw_id"], segment_start_frame=state["start_frame"],
                       outfit_crop=state.get("outfit_crop", ""), outfit_frame=state.get("outfit_frame", ""),
                       all_bib_candidates="|".join(sorted(candidate_numbers.get(track_id, ()))),
                       partial_candidates="|".join(state.get("partial_candidates", [])),
                       raw_tracker_ids="|".join(map(str,state.get("raw_ids",[state["raw_id"]]))),
                       event_id=f"{checkpoint}:{os.path.basename(video_path)}:{track_id}")
        timing_rows.sort(key=lambda row: float(row["first_mat_time_sec"]))
        first_pass = {}
        for row in timing_rows:
            bib = row["bib_number"]
            entry = ROSTER.get(bib.lstrip("#"), {})
            row.update({field: entry.get(field, "") for field in ("name", "race", "division")})
            row["source_file"] = os.path.basename(video_path)
            row["identity_key"] = bib
            row["duplicate_of"] = ""
            if bib and bib in first_pass:
                row["passer_status"] = "suspected_duplicate"
                row["duplicate_of"] = first_pass[bib]
            elif bib:
                first_pass[bib] = row["runner_track_id"]
        extra_fields=["join_evidence","issue_codes","digit_support","joined_segments","rejected_positions","stage_counts","recheck_frames","decision_method","candidate_conflicts","timing_grade","first_seen_sec","last_seen_sec","nearest_sec","first_read_sec",
                      "first_provisional_sec","time_confirmed_sec","edge_tolerance","estimate_sec","estimate_clock",
                      "fit_error_sec","residual_px","masked_error_sec","crossing_candidates"]
        with open(timing_path, "w", newline="", encoding="utf-8-sig") as f:
            fields = [
                "runner_track_id", "passer_status", "bib_number", "bib_candidate", "bib_complete", "bib_vote_count", "first_mat_time_sec", "absolute_time",
                "crossing_frame_estimate", "person_box_at_crossing", "crossing_point", "timing_method", "timing_evidence", "checkpoint", "identity_key", "duplicate_of", "name", "race", "division", "source_file", "raw_tracker_id", "segment_start_frame", "all_bib_candidates", "outfit_crop", "outfit_frame", "outfit_descriptors", "partial_candidates", "raw_tracker_ids", "event_id",
            ]
            fields.extend(extra_fields)
            timing_writer = csv.DictWriter(f, fieldnames=fields)
            timing_writer.writeheader()
            timing_writer.writerows(timing_rows)
        print(f"[輸出完成] 已儲存第一塊地墊穿越事件：{timing_path} (共 {len(timing_rows)} 筆，含待確認事件)")
        review_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_review.csv")
        with open(review_path, "w", newline="", encoding="utf-8-sig") as f:
            fields = ["runner_track_id", "candidate_bib", "bib_confirmed", "candidate_crossing_time_sec", "absolute_time", "review_reason", "evidence_box", "evidence_crop", "checkpoint", "source_file", "raw_tracker_id", "segment_start_frame", "all_bib_candidates", "outfit_crop", "outfit_frame", "partial_candidates", "raw_tracker_ids", "event_id"]
            fields.extend(extra_fields+["outfit_descriptors"])
            review_writer = csv.DictWriter(f, fieldnames=fields)
            review_writer.writeheader()
            review_writer.writerows(review_rows)
        reasons={row["runner_track_id"]:row["review_reason"] for row in review_rows}
        events=[dict(row,review_reason=reasons.get(row["runner_track_id"],"")) for row in timing_rows]
        for row in review_rows:
            if not row["candidate_crossing_time_sec"]:
                events.append(dict(row,first_mat_time_sec="",bib_candidate=row["candidate_bib"],
                    bib_number=row["candidate_bib"] if row["bib_confirmed"] else "",passer_status="unmeasured"))
        with open(os.path.join(output_dir,f"{input_stem}_{run_tag}_passage_events.csv"),"w",newline="",encoding="utf-8-sig") as stream:
            cols=list(dict.fromkeys(["event_id","checkpoint","runner_track_id","first_mat_time_sec","timing_grade"]+
                                   [k for e in events for k in e]))
            out=csv.DictWriter(stream,fieldnames=cols)
            out.writeheader()
            out.writerows(events)
        print(f"[輸出完成] 待人工檢視清單：{review_path} (共 {len(review_rows)} 筆)")

    # 保留各個獨立號碼；僅靠字串包含關係合併會把不同選手錯併。
    cleaned_summary = {}
    for row in raw_records:
        track_id = row["person_track_id"]
        if not track_id:
            continue
        pid = int(track_id[1:])
        state = all_people[pid]
        if not state["bib_complete"] or row["bib_number"] != f"#{state['bib']}":
            continue
        sample_time = row["timestamp_sec"]
        data = cleaned_summary.setdefault(pid, dict(track_id=pid, bib=state["bib"], count=0,
                                         max_conf=0.0, first_time=sample_time, last_time=sample_time))
        data.setdefault("frames",set()).add(row["frame"])
        data["rechecks"]=data.get("rechecks",0)+int(row["association_status"]=="same_track_recheck")
        data["count"] += 1
        data["max_conf"] = max(data["max_conf"], row["confidence"])
        data["first_time"] = min(data["first_time"], sample_time)
        data["last_time"] = max(data["last_time"], sample_time)

    # 寫入即時辨識流水帳 CSV
    csv_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_bib_numbers.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.DictWriter(
            f, fieldnames=["timestamp_sec", "frame", "bib_number", "confidence", "box", "person_track_id", "association_status", "detector_source"]
        )
        writer_csv.writeheader()
        writer_csv.writerows(raw_records)
    print(f"[輸出完成] 已儲存詳細識別紀錄：{csv_path} (共 {len(raw_records)} 筆紀錄)")

    # 寫入選手摘要匯總 CSV
    summary_path = os.path.join(output_dir, f"{input_stem}_{run_tag}_bib_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["追蹤ID", "確認號碼布", "不同影格數", "有效讀取次數", "獨立票數", "複讀次數", "最高辨識信心", "首次出現時間(秒)", "最後出現時間(秒)"])
        for _, data in sorted(cleaned_summary.items(), key=lambda x: -x[1]["count"]):
            writer_csv.writerow([
                f"P{data['track_id']}",
                f"#{data['bib']}",
                len(data["frames"]),data["count"],
                sum(n==data["bib"] for n,w in all_people[data["track_id"]]["bib_readings"]),data["rechecks"],
                f"{data['max_conf']*100:.1f}%",
                f"{data['first_time']:.2f}s",
                f"{data['last_time']:.2f}s",
            ])
    print(f"[輸出完成] 已儲存校正選手清單：{summary_path} (共鎖定 {len(cleaned_summary)} 位選手)")


def main():
    global USE_CONTRAST
    parser = argparse.ArgumentParser(description="馬拉松跑者追蹤、號碼布 OCR 與第一塊地墊計時")
    parser.add_argument("--station", default="P1")
    parser.add_argument("--pose-model", default="yolo11n-pose.pt")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--input", required=True, help="輸入影片路徑")
    parser.add_argument("--model", default=os.path.join(PROJECT_DIR, "bib-detector-nano.pt"), help="YOLO 號碼布模型路徑")
    parser.add_argument("--conf", type=float, default=0.08, help="YOLO 偵測信心門檻 (預設: 0.08)")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO 輸入影像尺寸 (預設: 960，保留原片尺寸)")
    parser.add_argument("--person-step",type=int,default=1)
    parser.add_argument("--person-imgsz",type=int,default=1280)
    parser.add_argument("--step", type=int, default=3, help="影片處理間隔幀數 (預設: 3)")
    parser.add_argument("--start", type=float, default=0.0, help="從第幾秒開始處理 (預設: 0.0)")
    parser.add_argument("--duration", type=float, default=0.0, help="最多處理幾秒影片 (預設: 0 = 處理至影片結束)")
    parser.add_argument("--no-video", action="store_true", help="不輸出標註影片 (僅生成 CSV)")
    parser.add_argument("--person-model", default=os.path.join(PROJECT_DIR, "yolo11n.pt"), help="跑者全身偵測模型")
    parser.add_argument("--tracker-config", default=os.path.join(PROJECT_DIR, "botsort_runner_reid.yaml"), help="BoT-SORT + ReID 設定")
    parser.add_argument("--output-dir", default=SCRIPT_DIR, help="本次輸出資料夾 (預設: 本執行檔所在資料夾)")
    parser.add_argument("--timing-x-bounds", type=parse_timing_bounds, default=None, help="計時穿越的道路 X 範圍；不限制人體偵測範圍")
    parser.add_argument("--no-timing", action="store_true", help="停用第一塊地墊計時")
    parser.add_argument(
        "--timing-line", type=parse_timing_line, default=None,
        help="第一塊地墊前緣延伸線，格式 x1,y1,x2,y2",
    )
    parser.add_argument(
        "--crossing-direction", choices=("down", "up"), default=None,
        help="跑者穿越畫面方向：down=由上往下，up=由下往上",
    )

    parser.add_argument("--no-contrast", action="store_true")
    args = parser.parse_args()
    USE_CONTRAST = not args.no_contrast
    stations = {
        "P1": ((648.0, 421.0, 970.0, 459.0), (648.0, 970.0), "down"),
        "P2": ((205.0, 590.0, 590.0, 584.0), (195.0, 595.0), "down"),
    }
    if args.station not in stations and not (args.timing_line and args.timing_x_bounds and args.crossing_direction):
        parser.error("New station requires timing line, bounds and direction")
    line, bounds, direction = stations.get(args.station, (args.timing_line,args.timing_x_bounds,args.crossing_direction))
    args.timing_line = args.timing_line or line
    args.timing_x_bounds = args.timing_x_bounds or bounds
    args.crossing_direction = args.crossing_direction or direction
    print(f"站點：{args.station} | 有效 X：{args.timing_x_bounds}")

    if not os.path.isfile(args.input):
        print(f"找不到輸入檔案：{args.input}")
        return

    if not os.path.isfile(args.model):
        print(f"找不到 YOLO 模型權重：{args.model}")
        return

    ext = os.path.splitext(args.input)[1].lower()
    timing_enabled = not args.no_timing and ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    if timing_enabled and not os.path.isfile(args.person_model):
        print(f"找不到跑者偵測模型：{args.person_model}")
        return

    print("載入 PaddleOCR 純數字辨識引擎...")
    ocr = get_ocr_engine()

    try:
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            process_image(args.input, args.model, ocr, conf=args.conf, imgsz=args.imgsz)
        else:
            process_video(
                args.input,
                args.model,
                ocr,
                conf=args.conf,
                imgsz=args.imgsz,
                frame_step=args.step, person_step=args.person_step, person_imgsz=args.person_imgsz,
                save_video=(not args.no_video),
                start_sec=args.start,
                max_duration=args.duration,
                timing_enabled=timing_enabled,
                person_model_path=args.person_model,
                timing_line=args.timing_line,
                crossing_direction=args.crossing_direction,
                tracker_config=args.tracker_config,
                timing_x_bounds=args.timing_x_bounds,
                output_dir=args.output_dir,
                checkpoint=args.station,
                pose_model_path=args.pose_model,
                pose_enabled=not args.no_pose,
            )
    finally:
        ocr.close()


if __name__ == "__main__":
    if os.environ.get("MARATHON_PROFILE"):
        # In-process profiler: "python -m cProfile" breaks the spawned OCR worker.
        import cProfile
        profiler = cProfile.Profile()
        try:
            profiler.runcall(main)
        finally:
            profiler.dump_stats(os.environ["MARATHON_PROFILE"])
    else:
        main()
