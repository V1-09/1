"""
摄像头提前预警系统 - 基于YOLO Pose的异常失衡趋势检测

职责：检测跌倒之前的异常姿态变化趋势，提前预警
状态机：NORMAL → ABNORMAL → EARLY_WARNING → HIGH_RISK → RECOVERED
注意：不负责最终跌倒确认（由毫米波雷达 fallStatus 负责）

用法：
  python fall_prediction.py --source webcam
  python fall_prediction.py --source http --url http://192.168.10.112:8889/hikcamera
  python fall_prediction.py --source rtsp --url rtsp://192.168.10.112:8554/hikcamera
  python fall_prediction.py --source http-frame --url http://127.0.0.1:3000
  python fall_prediction.py --source file --path test.mp4
  python fall_prediction.py --source images --dir D:\\elderly-ai\\data\\images\\fall\\fall-01-cam0-rgb
"""

import os
import sys
import time
import math
import json
import argparse
import requests
from collections import deque
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

_async_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='notify')

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "err_detect=ignore_err;flags=discardcorrupt"

_stderr_orig = sys.stderr
class _FilteredStderr:
    def write(self, s):
        if s and ('h264' in s or 'Invalid level' in s or 'corrupted macroblock' in s or 'error while decoding' in s or 'top block unavailable' in s or 'negative number' in s or 'out of range intra' in s):
            return
        _stderr_orig.write(s)
    def flush(self):
        _stderr_orig.flush()
sys.stderr = _FilteredStderr()

import cv2
import numpy as np
from ultralytics import YOLO

# ========== 配置 ==========
MODEL_PATH = "yolo11n-pose.pt"
CONFIDENCE = 0.45

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:3000/api/camera/alert")

FRAME_SKIP = 2
FURNITURE_CHECK_INTERVAL = 15
BUFFER_SECONDS = 3.0
MAX_BUFFER_SIZE = 90

INIT_TIME = 1.5
INIT_MIN_FRAMES = 5

# ===== 第一层：动态变化（核心）=====
WEIGHT_ANGLE_VEL = 20
WEIGHT_CENTER_VEL = 20
WEIGHT_RATIO_VEL = 12
WEIGHT_PERSISTENCE = 10

# ===== 慢速前倾独立趋势 =====
WEIGHT_SLOW_HIP_DROP = 15
WEIGHT_SLOW_KNEE_BEND = 10
WEIGHT_SLOW_COMBO_MAX = 10

SLOW_HIP_DROP_MIN = 0.05      # 2.5s 内净下降 5% 画面高开始给分
SLOW_HIP_DROP_FULL = 0.20     # 下降 20% 给满
SLOW_KNEE_BEND_MIN = 10.0     # 膝角减小 10° 开始给分
SLOW_KNEE_BEND_FULL = 45.0    # 减小 45° 给满
SLOW_TREND_WINDOW = 2.5

# ===== 第二层：静态姿态 =====
WEIGHT_POSTURE = 35

# ===== 第三层：辅助（不直接计入总分）=====
WEIGHT_GAIT = 20
GAIT_WINDOW_SECONDS = 2.5
GAIT_ANGLE_STD_LOW = 2.0
GAIT_ANGLE_STD_HIGH = 9.0
GAIT_FLIP_LOW = 2
GAIT_FLIP_HIGH = 8
GAIT_HIP_STD_LOW = 0.015
GAIT_HIP_STD_HIGH = 0.05

# posture_risk + slow 趋势总贡献上限，防重复放大
SLOW_TREND_TOTAL_CAP = 25.0

ANGLE_JUMP_MAX_DEG = 25.0

KNEE_ANGLE_STRAIGHT = 160
KNEE_ANGLE_MILD = 130
KNEE_ANGLE_DEEP = 100

ANGLE_VEL_LOW = 20
ANGLE_VEL_MID = 50
ANGLE_VEL_HIGH = 90

CENTER_Y_VEL_LOW = 0.10
CENTER_Y_VEL_MID = 0.25
CENTER_Y_VEL_HIGH = 0.45

RATIO_VEL_LOW = 0.20
RATIO_VEL_MID = 0.50
RATIO_VEL_HIGH = 0.90

RISK_ABNORMAL = 45
RISK_EARLY_WARNING = 65
RISK_HIGH_RISK = 80

MIN_ABNORMAL_FRAMES = 10
MIN_EARLY_WARNING_FRAMES = 12
MIN_HIGH_RISK_FRAMES = 20
MIN_PERSISTENCE_FRAMES = MIN_EARLY_WARNING_FRAMES

MIN_ABNORMAL_SECONDS = 0.8
MIN_EARLY_WARNING_SECONDS = 1.0
MIN_HIGH_RISK_SECONDS = 1.65

MIN_ABNORMAL_RATIO = 0.3

ANGLE_VEL_WARNING = ANGLE_VEL_MID
CENTER_Y_VEL_WARNING = CENTER_Y_VEL_MID
RATIO_VEL_WARNING = RATIO_VEL_MID

LANDING_HEIGHT_DROP = 0.25
LANDING_HOLD_FRAMES = 15
LANDING_HOLD_SECONDS = 1.25
LANDING_RATIO_THRESHOLD = 0.8

RECOVERY_SECONDS = 5.0
RECOVERY_ANGLE_DELTA = 15

EVENT_COOLDOWN = 60
HIGH_RISK_REPEAT_SECONDS = 30
TIMELINE_MAX = 300
PENDING_ALERT_SECONDS = 0.6

SCREENSHOT_ON_FALL = True
SCREENSHOT_ON_WARNING = True
SCREENSHOT_MAX_WIDTH = 480
SCREENSHOT_QUALITY = 50

SHOW_DEBUG_UI = True
CAMERA_TILT_ANGLE = 0.0


def _rotate_kpts(kpts, angle_deg, cx, cy):
    if abs(angle_deg) < 0.01 or kpts is None:
        return kpts
    rad = math.radians(-angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    out = kpts.copy()
    xs = kpts[:, 0] - cx
    ys = kpts[:, 1] - cy
    out[:, 0] = cos_a * xs - sin_a * ys + cx
    out[:, 1] = sin_a * xs + cos_a * ys + cy
    return out


def draw_legend(img):
    panel_lines = [
        ("图例", (0, 200, 255)),
        ("■ 蓝框 YOLO人体", (200, 200, 200)),
        ("● 骨架 Pose 关键点", (200, 200, 200)),
        ("", None),
        ("指标含义:", (0, 200, 255)),
        ("角度:肩-髋连线倾角", (200, 200, 200)),
        ("角速度:变化速度/s", (200, 200, 200)),
        ("下降:髋部下沉/s", (200, 200, 200)),
        ("横向化:宽高比变/s", (200, 200, 200)),
        ("异常帧:连续计数", (200, 200, 200)),
    ]
    h, w = img.shape[:2]
    line_h = 18
    pad = 6
    rows = len(panel_lines)
    panel_h = rows * line_h + pad * 2
    max_text_w = 0
    for text, _ in panel_lines:
        if not text:
            continue
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        if tw > max_text_w:
            max_text_w = tw
    panel_w = max_text_w + pad * 2 + 10
    x0 = max(0, w - panel_w - 8)
    y0 = 8
    x1 = min(w - 1, x0 + panel_w)
    y1 = min(h - 1, y0 + panel_h)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    cv2.rectangle(img, (x0, y0), (x1, y1), (80, 80, 80), 1)
    for i, (text, color) in enumerate(panel_lines):
        if not text:
            continue
        col = color if color is not None else (200, 200, 200)
        cv2.putText(img, text, (x0 + pad, y0 + pad + (i + 1) * line_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)


_btn_ctx = {
    "buttons": [],
    "hover_idx": -1,
    "press_idx": -1,
    "clicked": None,
    "enabled": False,
}
_win_scale = {}


def _hit_test(mx, my, x1, y1, x2, y2):
    return x1 <= mx <= x2 and y1 <= my <= y2


def _translate_mouse_to_image(window_name, mx, my):
    info = _win_scale.get(window_name)
    if info is None:
        return mx, my
    src_w, src_h, win_w, win_h, off_x, off_y = info
    if src_w <= 0 or src_h <= 0 or win_w <= 0 or win_h <= 0:
        return mx, my
    ix = (mx - off_x) * src_w / win_w
    iy = (my - off_y) * src_h / win_h
    return ix, iy


def _on_mouse(event, x, y, flags, param):
    ctx = _btn_ctx
    if not ctx["enabled"] or not ctx["buttons"]:
        return
    win_name = param if isinstance(param, str) else "Fall Prediction"
    ix, iy = _translate_mouse_to_image(win_name, x, y)
    if event == cv2.EVENT_MOUSEMOVE:
        ctx["hover_idx"] = -1
        for i, btn in enumerate(ctx["buttons"]):
            if _hit_test(ix, iy, btn["x1"], btn["y1"], btn["x2"], btn["y2"]):
                ctx["hover_idx"] = i
                break
    elif event == cv2.EVENT_LBUTTONDOWN:
        ctx["press_idx"] = ctx["hover_idx"]
    elif event == cv2.EVENT_LBUTTONUP:
        if ctx["press_idx"] >= 0 and ctx["press_idx"] == ctx["hover_idx"]:
            btn = ctx["buttons"][ctx["press_idx"]]
            ctx["clicked"] = btn["action"]
        ctx["press_idx"] = -1


def draw_buttons(img, buttons):
    ctx = _btn_ctx
    ctx["buttons"] = buttons
    clicked_action = ctx["clicked"]
    ctx["clicked"] = None
    for i, btn in enumerate(buttons):
        x1, y1, x2, y2 = btn["x1"], btn["y1"], btn["x2"], btn["y2"]
        if ctx["press_idx"] == i:
            fill_color = (60, 120, 220)
            border_color = (120, 180, 255)
            text_color = (255, 255, 255)
            thickness = 2
        elif ctx["hover_idx"] == i:
            fill_color = (45, 70, 100)
            border_color = (120, 180, 255)
            text_color = (255, 255, 255)
            thickness = 2
        else:
            fill_color = (30, 30, 40)
            border_color = (90, 90, 100)
            text_color = (210, 210, 210)
            thickness = 1
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), fill_color, -1)
        cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), border_color, thickness)
        (tw, th), _ = cv2.getTextSize(btn["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cx = (x1 + x2) // 2 - tw // 2
        cy = (y1 + y2) // 2 + th // 2
        cv2.putText(img, btn["label"], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)
    return clicked_action


def build_buttons(img_w, img_h, paused, show_debug):
    btn_w, btn_h = 96, 28
    gap = 6
    margin = 10
    y1 = img_h - btn_h - margin
    y2 = y1 + btn_h
    pause_label = "继续" if paused else "暂停"
    debug_label = "演示UI" if show_debug else "调试UI"
    actions = ["toggle_pause", "manual_screenshot", "toggle_debug_ui", "quit"]
    labels = [pause_label, "截图", debug_label, "退出"]
    buttons = []
    x = margin
    for label, action in zip(labels, actions):
        buttons.append({
            "x1": x, "y1": y1,
            "x2": x + btn_w, "y2": y2,
            "label": label,
            "action": action,
        })
        x += btn_w + gap
    return buttons


def ensure_mouse_callback(window_name):
    cv2.setMouseCallback(window_name, _on_mouse, param=window_name)
    _btn_ctx["enabled"] = True


_fullscreen_windows = {}
_user32 = None


def _get_real_window_client_size(window_name):
    global _user32
    if _user32 is None:
        try:
            import ctypes
            _user32 = ctypes.windll.user32
        except Exception:
            _user32 = False
    if _user32 is False:
        return None
    hwnd = _user32.FindWindowW(None, window_name)
    if not hwnd:
        return None
    import ctypes
    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
    rect = RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    return w, h


def create_resizable_window(window_name):
    if window_name not in _win_scale:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        _fullscreen_windows[window_name] = False
        _win_scale[window_name] = (640, 480, 1280, 720, 0, 0)


def imshow_fit(window_name, img):
    src_h, src_w = img.shape[:2]
    got_size = _get_real_window_client_size(window_name)
    if got_size:
        win_w, win_h = got_size
    else:
        prev = _win_scale.get(window_name)
        if prev:
            win_w, win_h = prev[2], prev[3]
        else:
            win_w, win_h = 1280, 720
    scale = min(win_w / src_w, win_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    off_x = (win_w - new_w) // 2
    off_y = (win_h - new_h) // 2
    _win_scale[window_name] = (src_w, src_h, new_w, new_h, off_x, off_y)
    if new_w == src_w and new_h == src_h and new_w == win_w and new_h == win_h:
        cv2.imshow(window_name, img)
        return
    resized = cv2.resize(img, (new_w, new_h),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if new_w != win_w or new_h != win_h:
        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
        cv2.imshow(window_name, canvas)
    else:
        cv2.imshow(window_name, resized)


def toggle_fullscreen(window_name):
    cur = _fullscreen_windows.get(window_name, False)
    new_val = not cur
    try:
        if new_val:
            ok = cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            if not ok:
                _user32 = None
                import ctypes
                u = ctypes.windll.user32
                sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
                cv2.resizeWindow(window_name, sw, sh)
                cv2.moveWindow(window_name, 0, 0)
        else:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 1280, 720)
    except Exception as e:
        print(f"  [窗口] 全屏切换失败: {e}")
        return cur
    _fullscreen_windows[window_name] = new_val
    return new_val


KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_NOSE = 0
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

# 检测家具用：保留所有要检测的类别，方便调试看命中
FURNITURE_CLASSES = {'bed', 'couch', 'sofa', 'chair', 'dining table'}

# 允许作为正常坐卧证据的家具类别
# dining table 不参与折扣：人伏案/在桌边前倾不应被当坐卧
SIT_LIE_FURNITURE_CLASSES = {'chair', 'sofa', 'couch', 'bed'}
FURNITURE_OVERLAP_THRESHOLD = 0.3
FURNITURE_RISK_DISCOUNT = 0.2

INSTANT_ANGLE_VEL = 60
INSTANT_CENTER_DROP = 0.35
INSTANT_RATIO_VEL = 0.6

STATE_NORMAL = "NORMAL"
STATE_ABNORMAL = "ABNORMAL"
STATE_EARLY_WARNING = "EARLY_WARNING"
STATE_HIGH_RISK = "HIGH_RISK"
STATE_RECOVERED = "RECOVERED"

STATE_LABELS = {
    STATE_NORMAL: "正常",
    STATE_ABNORMAL: "异常",
    STATE_EARLY_WARNING: "提前预警",
    STATE_HIGH_RISK: "高风险",
    STATE_RECOVERED: "已恢复",
}


class FrameData:
    def __init__(self, timestamp, angle, center_y, body_ratio, person_detected,
                 frame_idx=None, knee_angle=None, center_x=None,
                 left_knee_angle=None, right_knee_angle=None):
        self.timestamp = timestamp
        self.angle = angle
        self.center_y = center_y
        self.body_ratio = body_ratio
        self.person_detected = person_detected
        self.frame_idx = frame_idx
        self.knee_angle = knee_angle
        self.left_knee_angle = left_knee_angle
        self.right_knee_angle = right_knee_angle
        self.center_x = center_x

class BaselineEstimator:
    def __init__(self, init_time=INIT_TIME, min_frames=INIT_MIN_FRAMES):
        self.init_time = init_time
        self.min_frames = min_frames
        self.start_time = None
        self._now_fn = None
        self.angles = []
        self.center_ys = []
        self.body_ratios = []
        self.ready = False
        self.valid = False
        self.baseline_angle = 10.0
        self.baseline_center_y = 0.5
        self.baseline_body_ratio = 0.3
        self.baseline_height = 1.0
        self.knee_angles = []
        self.baseline_knee_angle = None

    def update(self, frame_data):
        if self.ready:
            return
        if self.start_time is None:
            self.start_time = frame_data.timestamp
        elapsed = frame_data.timestamp - self.start_time
        if frame_data.person_detected and frame_data.angle is not None \
                and frame_data.center_y is not None and frame_data.body_ratio is not None:
            is_upright_candidate = frame_data.angle < 45 and frame_data.body_ratio < 0.80
            if is_upright_candidate:
                self.angles.append(frame_data.angle)
                self.center_ys.append(frame_data.center_y)
                self.body_ratios.append(frame_data.body_ratio)
                if frame_data.knee_angle is not None:
                    self.knee_angles.append(frame_data.knee_angle)
        if elapsed >= self.init_time and len(self.angles) >= self.min_frames:
            self._compute_baseline()
            self.ready = True
            self.valid = True
        elif elapsed >= max(3.0, self.init_time * 2):
            self.ready = True
            self.valid = False
            print("\n  [INIT] 未采集到足够直立姿态，启用无基准模式（绝对姿态判定）")
        if self.ready and self.valid:
            print(f"\n  [INIT] 基准建立完成 | 角度:{self.baseline_angle:.1f}° "
                  f"中心Y:{self.baseline_center_y:.2f} 宽高比:{self.baseline_body_ratio:.2f} "
                  f"(有效采样{len(self.angles)}帧，耗时{elapsed:.1f}s)")

    def _compute_baseline(self):
        import statistics
        self.baseline_angle = statistics.median(self.angles)
        self.baseline_center_y = statistics.median(self.center_ys)
        self.baseline_body_ratio = statistics.median(self.body_ratios)
        if self.knee_angles:
            self.baseline_knee_angle = statistics.median(self.knee_angles)
        self.valid = True

    def get_progress(self):
        if self.ready:
            return 1.0
        if self.start_time is None:
            return 0.0
        now = self._now_fn() if self._now_fn else time.time()
        elapsed = now - self.start_time
        time_pct = min(1.0, elapsed / self.init_time)
        frame_pct = min(1.0, len(self.angles) / self.min_frames)
        return min(time_pct, frame_pct)


class WarningReport:
    def __init__(self, trigger_state, trigger_time, trigger_risk, details):
        self.trigger_state = trigger_state
        self.trigger_time = trigger_time
        self.trigger_risk = trigger_risk
        self.peak_angle = details.get("current_angle", 0)
        self.peak_risk = trigger_risk
        self.peak_time = trigger_time
        self.timeline = deque(maxlen=TIMELINE_MAX)
        self.timeline.append({
            "time": trigger_time,
            "angle": details.get("current_angle", 0),
            "risk": trigger_risk,
            "angle_vel": details.get("angle_velocity", 0),
            "center_y_vel": details.get("center_y_velocity", 0),
            "ratio_vel": details.get("ratio_velocity", 0),
            "persistence": details.get("persistence", 0),
            "hip_drop_trend": details.get("hip_drop_trend", 0),
            "knee_bend_trend": details.get("knee_bend_trend", 0),
            "slow_hip_risk": details.get("slow_hip_risk", 0),
            "slow_knee_risk": details.get("slow_knee_risk", 0),
            "slow_combo_bonus": details.get("slow_combo_bonus", 0),
            "gait_raw": details.get("gait_evidence", {}).get("raw", 0),
        })
        self.recovered = False
        self.recovery_time = None
        self.duration = 0
        self.end_time = None

    def update(self, timestamp, angle, risk, details):
        self.timeline.append({
            "time": timestamp,
            "angle": angle,
            "risk": risk,
            "angle_vel": details.get("angle_velocity", 0),
            "center_y_vel": details.get("center_y_velocity", 0),
            "ratio_vel": details.get("ratio_velocity", 0),
            "persistence": details.get("persistence", 0),
            "hip_drop_trend": details.get("hip_drop_trend", 0),
            "knee_bend_trend": details.get("knee_bend_trend", 0),
            "slow_hip_risk": details.get("slow_hip_risk", 0),
            "slow_knee_risk": details.get("slow_knee_risk", 0),
            "slow_combo_bonus": details.get("slow_combo_bonus", 0),
            "gait_raw": details.get("gait_evidence", {}).get("raw", 0),
        })
        if angle is not None and angle > self.peak_angle:
            self.peak_angle = angle
            self.peak_time = timestamp
        if risk > self.peak_risk:
            self.peak_risk = risk

    def mark_recovered(self, recovery_time):
        self.recovered = True
        self.recovery_time = recovery_time
        self.end_time = recovery_time
        self.duration = recovery_time - self.trigger_time

    def mark_ended(self, end_time):
        self.end_time = end_time
        self.duration = end_time - self.trigger_time

    def generate_reason(self):
        if len(self.timeline) < 2:
            return "检测到异常姿态变化"
        first = self.timeline[0]
        peak = max(self.timeline, key=lambda x: x["angle"])
        dt = peak["time"] - first["time"]
        d_angle = peak["angle"] - first["angle"]
        reasons = []
        if d_angle > 0 and dt > 0:
            vel = d_angle / dt
            if vel > ANGLE_VEL_HIGH:
                reasons.append(f"倾斜角在{dt:.1f}秒内从{first['angle']:.0f}°急速增到{peak['angle']:.0f}°（{vel:.0f}°/s）")
            elif vel > ANGLE_VEL_WARNING:
                reasons.append(f"倾斜角在{dt:.1f}秒内从{first['angle']:.0f}°快速增到{peak['angle']:.0f}°（{vel:.0f}°/s）")
            else:
                reasons.append(f"倾斜角持续升高至{peak['angle']:.0f}°")
        if peak["center_y_vel"] > CENTER_Y_VEL_WARNING:
            reasons.append(f"人体中心快速下降（{peak['center_y_vel']:.2f}/s）")
        if peak["ratio_vel"] > RATIO_VEL_WARNING:
            reasons.append(f"身体横向化加速（{peak['ratio_vel']:.2f}/s）")
        if peak["persistence"] >= MIN_PERSISTENCE_FRAMES:
            reasons.append(f"连续{peak['persistence']}帧异常趋势")

        # 慢速趋势原因
        hip_trend_peak = max(t["hip_drop_trend"] for t in self.timeline)
        knee_trend_peak = max(t["knee_bend_trend"] for t in self.timeline)
        slow_hip_peak = max(t["slow_hip_risk"] for t in self.timeline)
        slow_knee_peak = max(t["slow_knee_risk"] for t in self.timeline)
        slow_combo_peak = max(t["slow_combo_bonus"] for t in self.timeline)

        if hip_trend_peak >= SLOW_HIP_DROP_MIN and slow_hip_peak > 0:
            reasons.append(f"髋部持续下降（趋势{hip_trend_peak:.2f}，慢速分{slow_hip_peak:.0f}）")
        if knee_trend_peak >= SLOW_KNEE_BEND_MIN and slow_knee_peak > 0:
            reasons.append(f"膝角持续减小（趋势{knee_trend_peak:.0f}°，慢速分{slow_knee_peak:.0f}）")
        if slow_combo_peak > 0:
            reasons.append(f"髋降与屈膝同时出现（组合分{slow_combo_peak:.0f}）")

        gait_peak = max(t["gait_raw"] for t in self.timeline)
        if gait_peak >= 30:
            reasons.append(f"步态不稳（辅助证据{gait_peak:.0f}，不作为跌倒确认）")

        if not reasons:
            reasons.append(f"风险评分{self.peak_risk:.0f}超过阈值")
        return "，".join(reasons)

    def to_dict(self):
        def f(v):
            try:
                return round(float(v), 3)
            except (TypeError, ValueError):
                return 0
        return {
            "device": "camera-ai",
            "type": "early_warning",
            "trigger_state": self.trigger_state,
            "trigger_time": f(self.trigger_time),
            "recovered": self.recovered,
            "recovery_time": f(self.recovery_time) if self.recovery_time else None,
            "duration": f(self.duration),
            "peak_angle": f(self.peak_angle),
            "peak_risk": f(self.peak_risk),
            "reason": self.generate_reason(),
            "metrics": {
                "angle": {
                    "start": f(self.timeline[0]["angle"]) if self.timeline else 0,
                    "peak": f(self.peak_angle),
                    "velocity": f(self.timeline[-1]["angle_vel"]) if self.timeline else 0,
                },
                "center_y": {
                    "velocity": f(self.timeline[-1]["center_y_vel"]) if self.timeline else 0,
                },
                "body_ratio": {
                    "velocity": f(self.timeline[-1]["ratio_vel"]) if self.timeline else 0,
                },
                "persistence": int(self.timeline[-1]["persistence"]) if self.timeline else 0,
            },
            "timeline": [
                {
                    "t": f(t["time"]),
                    "angle": f(t["angle"]),
                    "risk": f(t["risk"]),
                    "angle_vel": f(t["angle_vel"]),
                    "center_y_vel": f(t["center_y_vel"]),
                    "ratio_vel": f(t["ratio_vel"]),
                }
                for t in self.timeline
            ],
        }


MIN_BOX_HEIGHT_RATIO = 0.03
KP_CONF_THRESHOLD = 0.15


def extract_keypoints(result, frame_h, person_index=0):
    if result.keypoints is None or result.boxes is None:
        return None, None
    if person_index < 0 or person_index >= len(result.keypoints.data) or person_index >= len(result.boxes.data):
        return None, None
    kpts = result.keypoints.data[person_index].cpu().numpy()
    box = result.boxes.data[person_index].cpu().numpy()[:4]
    box_h = box[3] - box[1]
    if frame_h <= 0 or box_h < frame_h * MIN_BOX_HEIGHT_RATIO:
        return None, None
    core_kpts = [kpts[KP_LEFT_SHOULDER], kpts[KP_RIGHT_SHOULDER],
                 kpts[KP_LEFT_HIP], kpts[KP_RIGHT_HIP]]
    if any(k[2] <= KP_CONF_THRESHOLD for k in core_kpts):
        return None, None
    return kpts, box


def select_person_index(result, frame_h, previous_box=None):
    if result.keypoints is None or result.boxes is None:
        return None
    count = min(len(result.keypoints.data), len(result.boxes.data))
    candidates = []
    for idx in range(count):
        kpts, box = extract_keypoints(result, frame_h, idx)
        if kpts is None:
            continue
        area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        core_conf = float(np.mean([
            kpts[KP_LEFT_SHOULDER][2], kpts[KP_RIGHT_SHOULDER][2],
            kpts[KP_LEFT_HIP][2], kpts[KP_RIGHT_HIP][2]
        ]))
        continuity = _iou(box[:4], previous_box) if previous_box is not None else 0.0
        score = (continuity * 3.0 + core_conf + min(area / max(1, frame_h * frame_h), 1.0) * 0.25
                 if previous_box is not None else core_conf + min(area / max(1, frame_h * frame_h), 1.0))
        candidates.append((score, idx))
    return max(candidates)[1] if candidates else None


def select_most_abnormal_person(result, frame_h):
    if result.boxes is None:
        return None
    box_count = len(result.boxes)
    if box_count == 0:
        return None
    kpt_count = len(result.keypoints.data) if result.keypoints is not None else 0
    candidates = []
    for idx in range(box_count):
        box = result.boxes.data[idx].cpu().numpy()[:4]
        area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        kpts = None
        if idx < kpt_count:
            kpts, _ = extract_keypoints(result, frame_h, idx)
        if kpts is None:
            br = calc_body_ratio(box)
            cy = (box[1] + box[3]) / 2.0 / max(1, frame_h)
            abnormal = 0.0
            if br is not None:
                abnormal += min(max(br - 0.8, 0.0) / 0.6, 1.0) * 3.0
            if cy >= 0.6:
                abnormal += min((cy - 0.6) / 0.3, 1.0) * 2.0
            score = abnormal + min(area / max(1, frame_h * frame_h), 1.0) * 0.25
            candidates.append((score, idx))
            continue
        core_conf = float(np.mean([
            kpts[KP_LEFT_SHOULDER][2], kpts[KP_RIGHT_SHOULDER][2],
            kpts[KP_LEFT_HIP][2], kpts[KP_RIGHT_HIP][2]
        ]))
        angle = calc_body_angle(kpts)
        center_y = calc_center_y(kpts, box, frame_h)
        body_ratio = calc_body_ratio(box)
        abnormal = 0.0
        if angle is not None:
            abnormal += min(angle / 45.0, 1.0) * 2.0
        if body_ratio is not None:
            abnormal += min(max(body_ratio - 0.6, 0.0) / 0.6, 1.0) * 2.0
        if center_y is not None:
            abnormal += min(max(center_y - 0.5, 0.0) / 0.4, 1.0) * 1.5
        score = abnormal + core_conf + min(area / max(1, frame_h * frame_h), 1.0) * 0.25
        candidates.append((score, idx))
    return max(candidates)[1] if candidates else None


def calc_body_angle(kpts):
    ls = kpts[KP_LEFT_SHOULDER]
    rs = kpts[KP_RIGHT_SHOULDER]
    lh = kpts[KP_LEFT_HIP]
    rh = kpts[KP_RIGHT_HIP]
    if ls[2] < KP_CONF_THRESHOLD or rs[2] < KP_CONF_THRESHOLD or lh[2] < KP_CONF_THRESHOLD or rh[2] < KP_CONF_THRESHOLD:
        return None

    def side_angle(sh, hp):
        dx = abs(sh[0] - hp[0])
        dy = abs(sh[1] - hp[1])
        if dy < 1e-6:
            return 90.0
        return math.degrees(math.atan2(dx, dy))

    left_angle = side_angle(ls, lh)
    right_angle = side_angle(rs, rh)
    return max(left_angle, right_angle)


def calc_knee_angle_details(kpts):
    def one_side(hip_idx, knee_idx, ankle_idx):
        h, k, a = kpts[hip_idx], kpts[knee_idx], kpts[ankle_idx]

        if (
            h[2] < KP_CONF_THRESHOLD
            or k[2] < KP_CONF_THRESHOLD
            or a[2] < KP_CONF_THRESHOLD
        ):
            return None

        v1 = (h[0] - k[0], h[1] - k[1])
        v2 = (a[0] - k[0], a[1] - k[1])

        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)

        if n1 < 1e-6 or n2 < 1e-6:
            return None

        cos_ = max(
            -1.0,
            min(
                1.0,
                (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            )
        )

        return math.degrees(math.acos(cos_))

    left = one_side(
        KP_LEFT_HIP,
        KP_LEFT_KNEE,
        KP_LEFT_ANKLE
    )

    right = one_side(
        KP_RIGHT_HIP,
        KP_RIGHT_KNEE,
        KP_RIGHT_ANKLE
    )

    valid_angles = [
        value for value in (left, right)
        if value is not None
    ]

    combined = (
        sum(valid_angles) / len(valid_angles)
        if valid_angles else None
    )

    return {
        "left": left,
        "right": right,
        "combined": combined
    }


def calc_knee_angle(kpts):
    return calc_knee_angle_details(kpts)["combined"]

def calc_knee_angle(kpts):
    def one_side(hip_idx, knee_idx, ankle_idx):
        h, k, a = kpts[hip_idx], kpts[knee_idx], kpts[ankle_idx]
        if h[2] < KP_CONF_THRESHOLD or k[2] < KP_CONF_THRESHOLD or a[2] < KP_CONF_THRESHOLD:
            return None
        v1 = (h[0] - k[0], h[1] - k[1])
        v2 = (a[0] - k[0], a[1] - k[1])
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return None
        cos_ = max(-1.0, min(1.0, (v1[0]*v2[0] + v1[1]*v2[1]) / (n1*n2)))
        return math.degrees(math.acos(cos_))

    left = one_side(KP_LEFT_HIP, KP_LEFT_KNEE, KP_LEFT_ANKLE)
    right = one_side(KP_RIGHT_HIP, KP_RIGHT_KNEE, KP_RIGHT_ANKLE)
    vals = [v for v in (left, right) if v is not None]
    return sum(vals) / len(vals) if vals else None


def calc_center_x(kpts, box, frame_w):
    if frame_w <= 0:
        return None
    lh = kpts[KP_LEFT_HIP]
    rh = kpts[KP_RIGHT_HIP]
    if lh[2] > KP_CONF_THRESHOLD and rh[2] > KP_CONF_THRESHOLD:
        hip_x = (lh[0] + rh[0]) / 2
    else:
        hip_x = (box[0] + box[2]) / 2
    return hip_x / frame_w


def calc_center_y(kpts, box, frame_h):
    if frame_h <= 0:
        return None
    lh = kpts[KP_LEFT_HIP]
    rh = kpts[KP_RIGHT_HIP]
    if lh[2] > KP_CONF_THRESHOLD and rh[2] > KP_CONF_THRESHOLD:
        hip_y = (lh[1] + rh[1]) / 2
    else:
        hip_y = (box[1] + box[3]) / 2
    return hip_y / frame_h


def calc_body_ratio(box):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    if h <= 0:
        return None
    return w / h


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


class FurnitureDetector:
    def __init__(self, model, interval=FURNITURE_CHECK_INTERVAL):
        self.model = model
        self.interval = max(1, interval)
        self.calls = 0
        self.furniture_boxes = []
        self.last_refresh_call = -self.interval
        self.last_refresh_ok = False

    def _refresh(self, frame):
        try:
            results = self.model(frame, verbose=False, conf=0.35)
            items = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
                    cls_name = r.names.get(cls_id)
                    if cls_name in FURNITURE_CLASSES:
                        items.append({
                            "box": box.xyxy[0].tolist(),
                            "cls": cls_name,
                        })
            self.furniture_boxes = items
            self.last_refresh_ok = True
        except Exception as exc:
            self.last_refresh_ok = False
            self.furniture_boxes = []
            print(f"  [家具检测] 本次刷新失败，本轮禁用家具辅助判断: {exc}")
        finally:
            self.last_refresh_call = self.calls

    def near_categories(self, person_box, frame):
        """返回与人体框重叠超过阈值的家具类别集合"""
        if self.calls - self.last_refresh_call >= self.interval:
            self._refresh(frame)
        self.calls += 1
        hit = set()
        for item in self.furniture_boxes:
            if _iou(person_box, item["box"]) > FURNITURE_OVERLAP_THRESHOLD:
                hit.add(item["cls"])
        return hit

    def is_near(self, person_box, frame):
        """保留兼容：仅判断是否有任意家具重叠"""
        return bool(self.near_categories(person_box, frame))


def predict_fall_instant(curr_data, prev_data, sit_lie_furniture=False):
    if prev_data is None or not prev_data.person_detected:
        return 0, 0, STATE_NORMAL, {}
    dt = curr_data.timestamp - prev_data.timestamp
    if dt <= 0:
        return 0, 0, STATE_NORMAL, {}
    if any(v is None for v in (
        curr_data.angle, prev_data.angle,
        curr_data.center_y, prev_data.center_y,
        curr_data.body_ratio, prev_data.body_ratio
    )):
        return 0, 0, STATE_NORMAL, {}

    angle_velocity = abs(curr_data.angle - prev_data.angle) / dt
    center_y_drop_speed = (curr_data.center_y - prev_data.center_y) / dt
    ratio_velocity = (curr_data.body_ratio - prev_data.body_ratio) / dt

    # 保存瞬时预测的原始速度，供测试日志使用
    instant_debug = {
        "instant_angle_velocity": round(angle_velocity, 3),
        "instant_center_y_drop_speed": round(center_y_drop_speed, 3),
        "instant_ratio_velocity": round(ratio_velocity, 3),
    }

    risk_raw = 0
    if angle_velocity > INSTANT_ANGLE_VEL:
        risk_raw += 40
    if center_y_drop_speed > INSTANT_CENTER_DROP:
        risk_raw += 45
    if ratio_velocity > INSTANT_RATIO_VEL:
        risk_raw += 15

    # 瞬时风险不在这里进行家具折扣。
    # 家具折扣统一由 process_frame 中的正常坐卧判断控制。
    risk_score = min(risk_raw, 90)
    risk_raw = min(risk_raw, 90)

    if risk_score >= RISK_EARLY_WARNING:
        return risk_raw, risk_score, STATE_EARLY_WARNING, instant_debug

    return risk_raw, risk_score, STATE_NORMAL, instant_debug


class TrendAnalyzer:
    def __init__(self, max_size=MAX_BUFFER_SIZE, max_seconds=BUFFER_SECONDS):
        self.buffer = deque(maxlen=max_size)
        self.max_seconds = max_seconds
        self._now_fn = None
        self.target_box = None
        self.risk_history = deque(maxlen=30)
        self.peak_risk_hold = 0.0
        self.peak_risk_time = 0.0

        # 家具正常坐卧判断历史，按时间戳统计最近1秒
        self.furniture_sit_history = deque(maxlen=90)

        # 坐下保护迟滞状态
        self.sit_protection_active = False
        self.sit_protection_exit_since = None

    def add(self, frame_data):
        self.buffer.append(frame_data)
        now = self._now_fn() if self._now_fn else time.time()
        while len(self.buffer) > 2 and (now - self.buffer[0].timestamp) > self.max_seconds:
            self.buffer.popleft()

    def _get_recent(self, seconds=0.5):
        now = self._now_fn() if self._now_fn else time.time()
        return [f for f in self.buffer if (now - f.timestamp) <= seconds]

    def calc_angle_velocity(self):
        recent = self._get_recent(0.5)
        if len(recent) < 2:
            frames = list(self.buffer)
            if len(frames) < 2:
                return 0, []
        else:
            frames = recent
        valid = [(f.timestamp, f.angle) for f in frames if f.angle is not None and f.person_detected]
        if len(valid) < 2:
            return 0, valid
        dt = valid[-1][0] - valid[0][0]
        if dt <= 0:
            return 0, valid
        d_angle = valid[-1][1] - valid[0][1]
        velocity = abs(d_angle) / dt
        return velocity, valid

    def calc_center_y_velocity(self):
        recent = self._get_recent(0.5)
        frames = recent if len(recent) >= 2 else list(self.buffer)
        valid = [(f.timestamp, f.center_y) for f in frames if f.center_y is not None and f.person_detected]
        if len(valid) < 2:
            return 0, valid
        dt = valid[-1][0] - valid[0][0]
        if dt <= 0:
            return 0, valid
        d_y = valid[-1][1] - valid[0][1]
        velocity = d_y / dt
        return velocity, valid

    def calc_ratio_velocity(self):
        recent = self._get_recent(0.5)
        frames = recent if len(recent) >= 2 else list(self.buffer)
        valid = [(f.timestamp, f.body_ratio) for f in frames if f.body_ratio is not None and f.person_detected]
        if len(valid) < 2:
            return 0, valid
        dt = valid[-1][0] - valid[0][0]
        if dt <= 0:
            return 0, valid
        d_ratio = valid[-1][1] - valid[0][1]
        velocity = d_ratio / dt
        return velocity, valid

    def calc_persistence(self):
        all_frames = list(self.buffer)
        if len(all_frames) < 2:
            return 0
        abnormal_count = 0
        total_valid = 0
        for i in range(1, len(all_frames)):
            curr = all_frames[i]
            prev = all_frames[i - 1]
            if not curr.person_detected or curr.angle is None:
                continue
            if not prev.person_detected or prev.angle is None:
                continue
            total_valid += 1
            dt = curr.timestamp - prev.timestamp
            if dt <= 0:
                continue
            angle_vel = abs(curr.angle - prev.angle) / dt
            center_vel = ((curr.center_y - prev.center_y) / dt
                          if curr.center_y is not None and prev.center_y is not None else 0.0)
            ratio_vel = ((curr.body_ratio - prev.body_ratio) / dt
                         if curr.body_ratio is not None and prev.body_ratio is not None else 0.0)
            is_abnormal = (angle_vel > ANGLE_VEL_LOW * 0.5) or \
                          (center_vel > CENTER_Y_VEL_LOW * 0.5) or \
                          (ratio_vel > RATIO_VEL_LOW * 0.5)
            if is_abnormal:
                abnormal_count += 1
        if total_valid == 0:
            return 0
        if abnormal_count / total_valid < MIN_ABNORMAL_RATIO:
            return 0
        return abnormal_count

    def calc_persistence_duration(self):
        frames = list(self.buffer)
        if len(frames) < 2:
            return 0.0
        abnormal_seconds = 0.0
        valid_seconds = 0.0
        for prev, curr in zip(frames, frames[1:]):
            if not (prev.person_detected and curr.person_detected):
                continue
            if any(v is None for v in (
                prev.angle, curr.angle, prev.center_y, curr.center_y,
                prev.body_ratio, curr.body_ratio
            )):
                continue
            dt = curr.timestamp - prev.timestamp
            if dt <= 0 or dt > 0.5:
                continue
            valid_seconds += dt
            angle_vel = abs(curr.angle - prev.angle) / dt
            center_vel = (curr.center_y - prev.center_y) / dt
            ratio_vel = (curr.body_ratio - prev.body_ratio) / dt
            if (angle_vel > ANGLE_VEL_LOW * 0.5 or
                    center_vel > CENTER_Y_VEL_LOW * 0.5 or
                    ratio_vel > RATIO_VEL_LOW * 0.5):
                abnormal_seconds += dt
        if valid_seconds <= 0 or abnormal_seconds / valid_seconds < MIN_ABNORMAL_RATIO:
            return 0.0
        return abnormal_seconds

    def get_current_angle(self):
        if not self.buffer:
            return None
        return self.buffer[-1].angle

    def get_current_ratio(self):
        if not self.buffer:
            return None
        return self.buffer[-1].body_ratio

    def calc_gait_instability(self):
        frames = [f for f in self.buffer if f.person_detected and f.angle is not None]
        if len(frames) < 5:
            return 0.0
        now = frames[-1].timestamp
        recent = [f for f in frames if now - f.timestamp <= GAIT_WINDOW_SECONDS]
        if len(recent) < 5:
            recent = frames[-5:]
        angles = [f.angle for f in recent]
        mean_a = sum(angles) / len(angles)
        angle_std = math.sqrt(sum((a - mean_a) ** 2 for a in angles) / len(angles))
        flips = 0
        last_dir = 0
        for i in range(1, len(angles)):
            d = angles[i] - angles[i - 1]
            if abs(d) < 1.0:
                continue
            direction = 1 if d > 0 else -1
            if last_dir != 0 and direction != last_dir:
                flips += 1
            last_dir = direction
        hip_xs = [f.center_x for f in recent if getattr(f, "center_x", None) is not None]
        hip_std = 0.0
        if len(hip_xs) >= 3:
            mean_x = sum(hip_xs) / len(hip_xs)
            hip_std = math.sqrt(sum((x - mean_x) ** 2 for x in hip_xs) / len(hip_xs))
        angle_std_risk = 0.0
        if angle_std > GAIT_ANGLE_STD_LOW:
            angle_std_risk = min(100.0, (angle_std - GAIT_ANGLE_STD_LOW) /
                                 (GAIT_ANGLE_STD_HIGH - GAIT_ANGLE_STD_LOW) * 100.0)
        flip_risk = 0.0
        if flips > GAIT_FLIP_LOW:
            flip_risk = min(100.0, (flips - GAIT_FLIP_LOW) /
                            (GAIT_FLIP_HIGH - GAIT_FLIP_LOW) * 100.0)
        hip_std_risk = 0.0
        if hip_std > GAIT_HIP_STD_LOW:
            hip_std_risk = min(100.0, (hip_std - GAIT_HIP_STD_LOW) /
                               (GAIT_HIP_STD_HIGH - GAIT_HIP_STD_LOW) * 100.0)
        raw = angle_std_risk * 0.45 + flip_risk * 0.35 + hip_std_risk * 0.20
        return min(100.0, max(0.0, raw))

    # ===== 新增：慢速趋势（前/后段中位数）=====
    def _trend_window(self, field, window_sec=SLOW_TREND_WINDOW):
        frames = [f for f in self.buffer
                  if f.person_detected and getattr(f, field, None) is not None]
        if len(frames) < 4:
            return []
        now = frames[-1].timestamp
        recent = [f for f in frames if now - f.timestamp <= window_sec]
        if len(recent) < 4:
            recent = frames[-4:]
        return recent

    def calc_hip_drop_trend(self):
        recent = self._trend_window("center_y")
        if len(recent) < 6:
            return 0.0
        # 有效窗口至少覆盖 0.8 秒，避免快速动作/关键点跳动被当成慢速趋势
        if recent[-1].timestamp - recent[0].timestamp < 0.8:
            return 0.0
        n = len(recent)
        third = max(2, n // 3)
        front = sorted(f.center_y for f in recent[:third])
        back = sorted(f.center_y for f in recent[-third:])
        front_med = front[len(front) // 2]
        back_med = back[len(back) // 2]
        return max(0.0, back_med - front_med)

    def calc_knee_bend_trend(self):
        recent = self._trend_window("knee_angle")
        if len(recent) < 6:
            return 0.0
        # 有效窗口至少覆盖 0.8 秒；不足时返回 0 表示数据无效，不是“没有弯曲趋势”
        if recent[-1].timestamp - recent[0].timestamp < 0.8:
            return 0.0
        n = len(recent)
        third = max(2, n // 3)
        front = sorted(f.knee_angle for f in recent[:third])
        back = sorted(f.knee_angle for f in recent[-third:])
        front_med = front[len(front) // 2]
        back_med = back[len(back) // 2]
        return max(0.0, front_med - back_med)


def calculate_posture_risk(analyzer, baseline):
    if not analyzer.buffer:
        return 0.0
    latest = analyzer.buffer[-1]
    if not latest.person_detected:
        return 0.0
    if not (baseline and baseline.ready and getattr(baseline, "valid", True)):
        return 0.0
    hip_drop_risk = 0.0
    if latest.center_y is not None:
        drop = latest.center_y - baseline.baseline_center_y
        if drop > 0.05:
            hip_drop_risk = min(100.0, (drop - 0.05) / 0.20 * 100.0)
    knee_bend_risk = 0.0
    if latest.knee_angle is not None and baseline.baseline_knee_angle is not None:
        bend = baseline.baseline_knee_angle - latest.knee_angle
        if bend > 10:
            knee_bend_risk = min(100.0, (bend - 10) / 40.0 * 100.0)
    now = latest.timestamp
    recent = [f for f in analyzer.buffer if now - f.timestamp <= 1.5]
    abnormal_frames = 0
    valid_frames = 0
    for f in recent:
        if not f.person_detected:
            continue
        valid_frames += 1
        hd = f.center_y is not None and (f.center_y - baseline.baseline_center_y) > 0.05
        kb = (f.knee_angle is not None and baseline.baseline_knee_angle is not None
              and (baseline.baseline_knee_angle - f.knee_angle) > 10)
        if hd or kb:
            abnormal_frames += 1
    posture_duration_risk = 0.0
    if valid_frames >= 2 and abnormal_frames / valid_frames >= 0.5:
        duration = recent[-1].timestamp - recent[0].timestamp
        posture_duration_risk = min(100.0, duration / 1.5 * 100.0)
    raw = hip_drop_risk * 0.4 + knee_bend_risk * 0.35 + posture_duration_risk * 0.25
    return min(100.0, max(0.0, raw))


def compute_risk_score(analyzer, baseline):
    angle_vel, _ = analyzer.calc_angle_velocity()
    center_vel, _ = analyzer.calc_center_y_velocity()
    ratio_vel, _ = analyzer.calc_ratio_velocity()
    persistence = analyzer.calc_persistence()
    persistence_seconds = analyzer.calc_persistence_duration()
    current_angle_value = analyzer.get_current_angle()
    current_ratio_value = analyzer.get_current_ratio()
    current_angle = current_angle_value if current_angle_value is not None else 0.0
    current_ratio = current_ratio_value if current_ratio_value is not None else 0.0

    if angle_vel <= ANGLE_VEL_LOW:
        angle_vel_risk = (angle_vel / ANGLE_VEL_LOW) * (WEIGHT_ANGLE_VEL * 0.3)
    elif angle_vel <= ANGLE_VEL_MID:
        angle_vel_risk = WEIGHT_ANGLE_VEL * 0.3 + \
                         ((angle_vel - ANGLE_VEL_LOW) / (ANGLE_VEL_MID - ANGLE_VEL_LOW)) * (WEIGHT_ANGLE_VEL * 0.4)
    else:
        angle_vel_risk = WEIGHT_ANGLE_VEL * 0.7 + \
                         min(WEIGHT_ANGLE_VEL * 0.3,
                             ((angle_vel - ANGLE_VEL_MID) / (ANGLE_VEL_HIGH - ANGLE_VEL_MID)) * (WEIGHT_ANGLE_VEL * 0.3))
    angle_vel_risk = min(WEIGHT_ANGLE_VEL, angle_vel_risk)

    if center_vel > 0:
        if center_vel <= CENTER_Y_VEL_LOW:
            center_vel_risk = (center_vel / CENTER_Y_VEL_LOW) * (WEIGHT_CENTER_VEL * 0.3)
        elif center_vel <= CENTER_Y_VEL_MID:
            center_vel_risk = WEIGHT_CENTER_VEL * 0.3 + \
                              ((center_vel - CENTER_Y_VEL_LOW) / (CENTER_Y_VEL_MID - CENTER_Y_VEL_LOW)) * (WEIGHT_CENTER_VEL * 0.4)
        else:
            center_vel_risk = WEIGHT_CENTER_VEL * 0.7 + \
                              min(WEIGHT_CENTER_VEL * 0.3,
                                  ((center_vel - CENTER_Y_VEL_MID) / (CENTER_Y_VEL_HIGH - CENTER_Y_VEL_MID)) * (WEIGHT_CENTER_VEL * 0.3))
    else:
        center_vel_risk = 0
    center_vel_risk = min(WEIGHT_CENTER_VEL, center_vel_risk)

    if ratio_vel > 0:
        if ratio_vel <= RATIO_VEL_LOW:
            ratio_vel_risk = (ratio_vel / RATIO_VEL_LOW) * (WEIGHT_RATIO_VEL * 0.3)
        elif ratio_vel <= RATIO_VEL_MID:
            ratio_vel_risk = WEIGHT_RATIO_VEL * 0.3 + \
                             ((ratio_vel - RATIO_VEL_LOW) / (RATIO_VEL_MID - RATIO_VEL_LOW)) * (WEIGHT_RATIO_VEL * 0.4)
        else:
            ratio_vel_risk = WEIGHT_RATIO_VEL * 0.7 + \
                             min(WEIGHT_RATIO_VEL * 0.3,
                                 ((ratio_vel - RATIO_VEL_MID) / (RATIO_VEL_HIGH - RATIO_VEL_MID)) * (WEIGHT_RATIO_VEL * 0.3))
    else:
        ratio_vel_risk = 0
    ratio_vel_risk = min(WEIGHT_RATIO_VEL, ratio_vel_risk)

    persistence_risk = min(
        WEIGHT_PERSISTENCE,
        (persistence_seconds / MIN_EARLY_WARNING_SECONDS) * WEIGHT_PERSISTENCE
    )

    # 姿态偏离基准加分
    angle_bonus = 0
    if baseline and baseline.ready and getattr(baseline, "valid", True):
        angle_offset = abs(current_angle - baseline.baseline_angle)
        if angle_offset > 40:
            angle_bonus = 10
        elif angle_offset > 25:
            angle_bonus = 6
    else:
        if current_angle > 60:
            angle_bonus = 3
        elif current_angle > 40:
            angle_bonus = 2

    # 静态倒地姿态
    current_center = analyzer.buffer[-1].center_y if analyzer.buffer else None
    absolute_posture_risk = 0
    if current_angle >= 45 and current_ratio >= LANDING_RATIO_THRESHOLD:
        absolute_posture_risk = 45
        if current_center is not None and current_center >= 0.60:
            absolute_posture_risk = 60
    elif current_ratio >= LANDING_RATIO_THRESHOLD and current_center is not None and current_center >= 0.72:
        absolute_posture_risk = 55
    elif current_angle >= 55 and current_center is not None and current_center >= 0.65:
        absolute_posture_risk = 45
    if current_angle >= 45:
        absolute_posture_risk = max(absolute_posture_risk, 45)
    if current_angle >= 50 and current_center is not None and current_center >= 0.55:
        absolute_posture_risk = max(absolute_posture_risk, 55)
    if baseline and baseline.ready and getattr(baseline, "valid", True):
        angle_offset = abs(current_angle - baseline.baseline_angle)
        center_drop = (current_center - baseline.baseline_center_y) if current_center is not None else 0
        if angle_offset >= 35 and center_drop >= 0.15 and current_ratio >= 0.65:
            absolute_posture_risk = max(absolute_posture_risk, 55)

    # ===== 第一层动态 + 慢速趋势 =====
    angle_vel_risk = min(WEIGHT_ANGLE_VEL, angle_vel_risk)
    center_vel_risk = min(WEIGHT_CENTER_VEL, center_vel_risk)
    ratio_vel_risk = min(WEIGHT_RATIO_VEL, ratio_vel_risk)

    hip_drop_trend = analyzer.calc_hip_drop_trend()
    knee_bend_trend = analyzer.calc_knee_bend_trend()

    hip_recent = analyzer._trend_window("center_y")
    hip_window_valid = (
        len(hip_recent) >= 6 and
        hip_recent[-1].timestamp - hip_recent[0].timestamp >= 0.8
    )
    knee_recent = analyzer._trend_window("knee_angle")
    knee_window_valid = (
        len(knee_recent) >= 6 and
        knee_recent[-1].timestamp - knee_recent[0].timestamp >= 0.8
    )

    slow_hip_risk = 0.0
    if hip_drop_trend > SLOW_HIP_DROP_MIN:
        slow_hip_risk = min(
            WEIGHT_SLOW_HIP_DROP,
            (hip_drop_trend - SLOW_HIP_DROP_MIN) /
            (SLOW_HIP_DROP_FULL - SLOW_HIP_DROP_MIN) * WEIGHT_SLOW_HIP_DROP
        )

    slow_knee_risk = 0.0
    if knee_bend_trend > SLOW_KNEE_BEND_MIN:
        slow_knee_risk = min(
            WEIGHT_SLOW_KNEE_BEND,
            (knee_bend_trend - SLOW_KNEE_BEND_MIN) /
            (SLOW_KNEE_BEND_FULL - SLOW_KNEE_BEND_MIN) * WEIGHT_SLOW_KNEE_BEND
        )
        if hip_drop_trend <= SLOW_HIP_DROP_MIN:
            slow_knee_risk *= 0.5

    slow_combo_bonus = 0.0
    if hip_drop_trend > SLOW_HIP_DROP_MIN and knee_bend_trend > SLOW_KNEE_BEND_MIN:
        hip_ratio = min(1.0, (hip_drop_trend - SLOW_HIP_DROP_MIN) /
                        (SLOW_HIP_DROP_FULL - SLOW_HIP_DROP_MIN))
        knee_ratio = min(1.0, (knee_bend_trend - SLOW_KNEE_BEND_MIN) /
                         (SLOW_KNEE_BEND_FULL - SLOW_KNEE_BEND_MIN))
        slow_combo_bonus = WEIGHT_SLOW_COMBO_MAX * min(hip_ratio, knee_ratio)

    # ===== 第二层静态 posture =====
    posture_risk_raw = calculate_posture_risk(analyzer, baseline)
    posture_risk = WEIGHT_POSTURE * (posture_risk_raw / 100.0)

    # ===== 第三层 gait 仅证据 =====
    gait_raw = analyzer.calc_gait_instability()
    gait_risk = WEIGHT_GAIT * (gait_raw / 100.0)
    gait_evidence = {
        "raw": round(gait_raw, 1),
        "risk": round(gait_risk, 1),
        "used_in_score": False,
    }

    # ===== 去重上限 =====
    slow_trend_total = slow_hip_risk + slow_knee_risk + slow_combo_bonus
    posture_and_slow = posture_risk + slow_trend_total
    if posture_and_slow > SLOW_TREND_TOTAL_CAP and posture_and_slow > 0:
        # 两者合计超上限时按比例压缩，保证 posture + slow 不超过 cap
        scale = SLOW_TREND_TOTAL_CAP / posture_and_slow
        posture_risk *= scale
        slow_hip_risk *= scale
        slow_knee_risk *= scale
        slow_combo_bonus *= scale
        slow_trend_total = slow_hip_risk + slow_knee_risk + slow_combo_bonus
        posture_and_slow = posture_risk + slow_trend_total

    total = (angle_vel_risk + center_vel_risk + ratio_vel_risk +
             slow_hip_risk + slow_knee_risk + slow_combo_bonus +
             persistence_risk + posture_risk + angle_bonus)
    total = max(total, absolute_posture_risk)
    total = min(100, max(0, total))

    analyzer.risk_history.append(total)
    smooth_risk = sum(analyzer.risk_history) / len(analyzer.risk_history)
    now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()
    if total >= analyzer.peak_risk_hold:
        analyzer.peak_risk_hold = total
        analyzer.peak_risk_time = now_ts
    elif now_ts - analyzer.peak_risk_time > 2.0:
        analyzer.peak_risk_hold = max(smooth_risk, total)
        analyzer.peak_risk_time = now_ts

    effective_risk = max(total, smooth_risk, analyzer.peak_risk_hold * 0.9)
    effective_risk = min(100.0, effective_risk)

    details = {
        "angle_velocity": round(angle_vel, 1),
        "angle_velocity_risk": round(angle_vel_risk, 1),
        "center_y_velocity": round(center_vel, 3),
        "center_y_velocity_risk": round(center_vel_risk, 1),
        "ratio_velocity": round(ratio_vel, 3),
        "ratio_velocity_risk": round(ratio_vel_risk, 1),
        "persistence": persistence,
        "persistence_seconds": round(persistence_seconds, 3),
        "persistence_risk": round(persistence_risk, 1),
        "current_angle": round(current_angle, 1),
        "current_ratio": round(current_ratio, 3),
        "current_center_y": round(current_center, 3) if current_center is not None else None,
        "absolute_posture_risk": absolute_posture_risk,
        "baseline_valid": bool(baseline and baseline.ready and getattr(baseline, "valid", True)),
        "baseline_angle": round(baseline.baseline_angle, 1) if baseline and baseline.ready and getattr(baseline, "valid", True) else None,
        "baseline_center_y": (
            round(baseline.baseline_center_y, 3)
            if baseline and baseline.ready and getattr(baseline, "valid", True)
            else None
        ),
        "posture_risk": round(posture_risk, 1),
        "posture_risk_raw": round(posture_risk_raw, 1),
        "gait_risk": round(gait_risk, 1),
        "gait_risk_raw": round(gait_raw, 1),
        "hip_drop_trend": round(hip_drop_trend, 3),
        "knee_bend_trend": round(knee_bend_trend, 1),
        "slow_hip_risk": round(slow_hip_risk, 1),
        "slow_knee_risk": round(slow_knee_risk, 1),
        "slow_combo_bonus": round(slow_combo_bonus, 1),
        "slow_trend_total": round(slow_trend_total, 1),
        "posture_and_slow": round(posture_risk + slow_trend_total, 1),
        "gait_evidence": gait_evidence,
        "knee_angle": round(analyzer.buffer[-1].knee_angle, 1) if analyzer.buffer and analyzer.buffer[-1].knee_angle is not None else None,
        "left_knee_angle": round(analyzer.buffer[-1].left_knee_angle, 1) if analyzer.buffer and analyzer.buffer[-1].left_knee_angle is not None else None,
        "right_knee_angle": round(analyzer.buffer[-1].right_knee_angle, 1) if analyzer.buffer and analyzer.buffer[-1].right_knee_angle is not None else None,
        "risk_raw": round(total, 1),
        "risk_smooth": round(smooth_risk, 1),
        "risk_peak_hold": round(analyzer.peak_risk_hold, 1),
        "total_risk": round(total, 1),
        "hip_trend_valid": hip_window_valid,
        "knee_trend_valid": knee_window_valid,
    }
    return effective_risk, details


def determine_state(risk_score, analyzer, current_state, warning_report, baseline, details, instant_prediction=False):
    persistence = analyzer.calc_persistence()
    persistence_seconds = analyzer.calc_persistence_duration()
    current_angle = analyzer.get_current_angle() or 0
    now = analyzer._now_fn() if analyzer._now_fn else time.time()

    # ===== 1. 危险特征统计 =====
    danger_feature_count = 0

    if details and details.get("angle_velocity_risk", 0) >= WEIGHT_ANGLE_VEL * 0.5:
        danger_feature_count += 1

    if details and details.get("center_y_velocity_risk", 0) >= WEIGHT_CENTER_VEL * 0.5:
        danger_feature_count += 1

    if details and details.get("ratio_velocity_risk", 0) >= WEIGHT_RATIO_VEL * 0.5:
        danger_feature_count += 1

    risk_is_high = (
        risk_score >= RISK_HIGH_RISK
        and persistence_seconds >= MIN_HIGH_RISK_SECONDS
        and danger_feature_count >= 2
    )

    # ===== 2. 落地确认 =====
    landing_pose_candidate = _check_landing_confirmed(analyzer, baseline)
    absolute_posture_risk = (details or {}).get("absolute_posture_risk", 0)

    landing_confirmed = bool(
        landing_pose_candidate
        and (
            risk_score >= RISK_ABNORMAL
            or absolute_posture_risk >= 45
        )
    )

    if details is not None:
        details["landing_pose_candidate"] = landing_pose_candidate
        details["landing_confirmed"] = landing_confirmed
        details["danger_feature_count"] = danger_feature_count

    if landing_confirmed:
        analyzer.landing_locked = True
        analyzer.landing_recovery_since = None

    # ===== 3. 落地锁定与恢复 =====
    if getattr(analyzer, "landing_locked", False):
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()

        recent = [
            f for f in analyzer.buffer
            if now_ts - f.timestamp <= 0.5
        ]

        valid = [
            f for f in recent
            if f.person_detected
            and f.angle is not None
            and f.body_ratio is not None
        ]

        upright_count = 0
        baseline_valid = bool(
            baseline
            and baseline.ready
            and getattr(baseline, "valid", True)
        )

        for f in valid:
            ok = f.angle <= 35 and f.body_ratio < 0.70

            if ok and f.center_y is not None:
                if baseline_valid:
                    ok = f.center_y <= baseline.baseline_center_y + 0.15
                else:
                    ok = f.center_y < 0.68

            if ok:
                upright_count += 1

        is_upright_now = (
            len(valid) >= 2
            and upright_count > len(valid) / 2
        )

        if is_upright_now:
            if getattr(analyzer, "landing_recovery_since", None) is None:
                analyzer.landing_recovery_since = now_ts

            elif now_ts - analyzer.landing_recovery_since >= 2.0:
                analyzer.landing_locked = False
                analyzer.landing_recovery_since = None
                analyzer.low_risk_since = None
                return STATE_RECOVERED
        else:
            analyzer.landing_recovery_since = None

        if getattr(analyzer, "landing_locked", False):
            return STATE_HIGH_RISK

    # ===== 4. 原有预警恢复判断 =====
    if current_state in (
        STATE_EARLY_WARNING,
        STATE_HIGH_RISK,
        STATE_ABNORMAL
    ):
        if warning_report:
            angle_drop = warning_report.peak_angle - current_angle

            if (
                angle_drop > RECOVERY_ANGLE_DELTA
                and current_angle < warning_report.peak_angle * 0.6
            ):
                elapsed = now - warning_report.trigger_time

                if elapsed <= RECOVERY_SECONDS:
                    analyzer.low_risk_since = None
                    return STATE_RECOVERED

                analyzer.low_risk_since = None
                return STATE_NORMAL

    # ===== 5. 高风险判断 =====
    if landing_confirmed or risk_is_high:
        analyzer.low_risk_since = None
        return STATE_HIGH_RISK

    # 高风险状态增加短暂保持，避免单帧波动导致突然降级
    if current_state == STATE_HIGH_RISK:
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()

        if getattr(analyzer, "low_risk_since", None) is None:
            analyzer.low_risk_since = now_ts

        if now_ts - analyzer.low_risk_since < 1.0:
            return STATE_HIGH_RISK

        # 持续低风险后，先降为提前预警，不直接跳到正常
        analyzer.low_risk_since = None
        return STATE_EARLY_WARNING

    # ===== 6. 慢速失衡独立通道 =====
    slow_total = (details or {}).get("slow_trend_total", 0) or 0
    hip_trend = (details or {}).get("hip_drop_trend", 0) or 0
    knee_trend = (details or {}).get("knee_bend_trend", 0) or 0
    current_ratio = (details or {}).get("current_ratio", 0) or 0

    # ===== 正常坐下保护 =====
    # 必须同时满足：靠近可坐卧家具、姿态接近正常坐姿、
    # 膝关节呈弯曲趋势，才认定为正常坐下候选。
    furniture_categories = set(
        (details or {}).get("furniture_categories", [])
    )

    has_seat_furniture = bool(
        furniture_categories & SIT_LIE_FURNITURE_CLASSES
    )

    normal_sit_pose = bool(
        (details or {}).get("normal_sit_lie_posture", False)
    )

    # ===== 正常坐下保护：双阈值迟滞 =====

    sit_pose_candidate = (
        has_seat_furniture
        and normal_sit_pose
        and knee_trend >= SLOW_KNEE_BEND_MIN
        and current_angle < 25
    )

    # 进入保护的阈值
    SIT_ENTER_RATIO = 0.65

    # 退出保护的阈值
    SIT_EXIT_RATIO = 0.72

    # 退出条件需要持续满足的时间
    SIT_EXIT_HOLD_SECONDS = 0.5

    if not sit_pose_candidate:
        # 基础坐姿条件失效，立即解除保护
        analyzer.sit_protection_active = False
        analyzer.sit_protection_exit_since = None

    elif not analyzer.sit_protection_active:
        # 尚未进入保护，必须满足进入阈值
        if current_ratio < SIT_ENTER_RATIO:
            analyzer.sit_protection_active = True
            analyzer.sit_protection_exit_since = None

    else:
        # 已经进入保护，允许比例在两个阈值之间波动
        if current_ratio >= SIT_EXIT_RATIO:
            if analyzer.sit_protection_exit_since is None:
                analyzer.sit_protection_exit_since = now

            elif now - analyzer.sit_protection_exit_since >= SIT_EXIT_HOLD_SECONDS:
                analyzer.sit_protection_active = False
                analyzer.sit_protection_exit_since = None
        else:
            analyzer.sit_protection_exit_since = None

    is_sit_or_bend = (
        sit_pose_candidate
        and analyzer.sit_protection_active
    )
    if details is not None:
        details["is_sit_or_bend"] = is_sit_or_bend
        details["has_seat_furniture"] = has_seat_furniture
        details["normal_sit_pose"] = normal_sit_pose

    slow_early = (
        slow_total >= 18.0
        and persistence_seconds >= MIN_EARLY_WARNING_SECONDS
        and (
            hip_trend >= SLOW_HIP_DROP_MIN
            or knee_trend >= SLOW_KNEE_BEND_MIN
        )
        and not is_sit_or_bend
    )

    if details is not None:
        details["slow_early_triggered"] = slow_early

    if slow_early:
        analyzer.low_risk_since = None
        return STATE_EARLY_WARNING

    # ===== 7. 快速姿态预警通道 =====
    fast_early = (
        risk_score >= RISK_EARLY_WARNING
        and (
            persistence_seconds >= MIN_EARLY_WARNING_SECONDS
            or instant_prediction
        )
        and not is_sit_or_bend
    )

    if details is not None:
        details["fast_early_triggered"] = fast_early

    if fast_early:
        analyzer.low_risk_since = None
        return STATE_EARLY_WARNING

    # ===== 正常坐下保护：解除普通异常和提前预警 =====
    if is_sit_or_bend:
        analyzer.low_risk_since = None
        return STATE_NORMAL
    
    # ===== 8. 提前预警状态保持 =====
    # 避免慢速/快速预警条件短暂消失时，
    # 状态立即从提前预警跳回异常或正常。
    if current_state == STATE_EARLY_WARNING and not is_sit_or_bend:
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()

        if getattr(analyzer, "low_risk_since", None) is None:
            analyzer.low_risk_since = now_ts

        if now_ts - analyzer.low_risk_since < 1.0:
            return STATE_EARLY_WARNING

        analyzer.low_risk_since = None

    # ===== 9. 普通异常判断 =====
    if not is_sit_or_bend:

        if baseline and baseline.ready and getattr(baseline, "valid", True):
            latest_angle = analyzer.get_current_angle()

            if latest_angle is not None:
                angle_offset = abs(latest_angle - baseline.baseline_angle)

                if (
                    latest_angle >= 25
                    or (
                        angle_offset >= 20
                        and persistence_seconds >= 0.5
                    )
                ):
                    return STATE_ABNORMAL

        if (
            risk_score >= RISK_ABNORMAL
            and (
                persistence_seconds >= MIN_ABNORMAL_SECONDS
                or instant_prediction
            )
        ):
            return STATE_ABNORMAL

    # ===== 10. 普通异常状态恢复 =====
    if current_state == STATE_ABNORMAL:
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()

        if getattr(analyzer, "low_risk_since", None) is None:
            analyzer.low_risk_since = now_ts

        if now_ts - analyzer.low_risk_since < 1.0:
            return STATE_ABNORMAL

        analyzer.low_risk_since = None
        return STATE_NORMAL

    analyzer.low_risk_since = None
    return STATE_NORMAL


def _check_landing_confirmed(analyzer, baseline):
    buffer_list = list(analyzer.buffer)
    if len(buffer_list) < 2:
        return False
    latest_time = buffer_list[-1].timestamp
    recent = [f for f in buffer_list if latest_time - f.timestamp <= LANDING_HOLD_SECONDS]
    if len(recent) < 3 or recent[-1].timestamp - recent[0].timestamp < LANDING_HOLD_SECONDS * 0.7:
        return False
    low_height_count = 0
    horizontal_count = 0
    for f in recent:
        if not f.person_detected or f.center_y is None or f.body_ratio is None:
            continue
        if baseline and baseline.ready and getattr(baseline, "valid", True):
            height_drop = f.center_y - baseline.baseline_center_y
            if height_drop > LANDING_HEIGHT_DROP:
                low_height_count += 1
        else:
            strict_ratio_threshold = max(1.0, LANDING_RATIO_THRESHOLD)
            if f.center_y > 0.7 and f.body_ratio > strict_ratio_threshold:
                low_height_count += 1
        if baseline and baseline.ready and getattr(baseline, "valid", True):
            ratio_increase = f.body_ratio - baseline.baseline_body_ratio
            if ratio_increase > 0.3 or f.body_ratio > max(1.0, LANDING_RATIO_THRESHOLD):
                horizontal_count += 1
        else:
            if f.body_ratio > max(1.0, LANDING_RATIO_THRESHOLD):
                horizontal_count += 1
    valid_frames = sum(1 for f in recent if f.person_detected)
    if valid_frames < 3:
        return False
    height_ratio = low_height_count / valid_frames
    ratio_ratio = horizontal_count / valid_frames
    return (height_ratio >= 0.7 and ratio_ratio >= 0.4) or \
           (ratio_ratio >= 0.7 and height_ratio >= 0.4)


def _to_native(obj):
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_to_native(v) for v in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def send_alert_to_backend(state, risk_score, details, report=None, screenshot=None):
    details = _to_native(details)
    _async_executor.submit(_do_send_alert, state, risk_score, details, report, screenshot)


def _do_send_alert(state, risk_score, details, report, screenshot):
    if state in (STATE_NORMAL, STATE_RECOVERED) and report is None:
        return
    if state == STATE_RECOVERED and report:
        payload = {
            "device": "camera-ai",
            "type": "warning_cancelled",
            "reason": "角度回落，判定为正常动作（如弯腰）",
            "original_state": report.trigger_state,
            "duration": round(report.duration, 2),
            "peak_angle": round(report.peak_angle, 1),
            "timestamp": datetime.now().isoformat(),
        }
        try:
            resp = requests.post(BACKEND_URL, json=payload, timeout=3)
            print(f"  [NOTIFY] 已发送预警取消到后端 (HTTP {resp.status_code})")
        except Exception as e:
            print(f"  [ERROR] 发送取消报警失败: {e}")
        return
    if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
        payload = {
            "device": "camera-ai",
            "type": "early_warning",
            "state": state,
            "level": "high" if state == STATE_HIGH_RISK else "medium",
            "risk_score": float(round(risk_score, 1)),
            "message": STATE_LABELS.get(state, "未知"),
            "details": details,
            "reason": report.generate_reason() if report else "",
            "timestamp": datetime.now().isoformat(),
            "screenshot": screenshot,
        }
        try:
            resp = requests.post(BACKEND_URL, json=payload, timeout=3)
            print(f"  [NOTIFY] 已发送 {state} 到后端 (HTTP {resp.status_code})")
        except Exception as e:
            print(f"  [ERROR] 发送报警失败: {e}")


STATE_MAP = {
    STATE_NORMAL: 'normal',
    STATE_ABNORMAL: 'abnormal',
    STATE_EARLY_WARNING: 'early_warning',
    STATE_HIGH_RISK: 'high_risk',
    STATE_RECOVERED: 'normal',
}

STATUS_URL = os.environ.get("STATUS_URL", "http://127.0.0.1:3000/api/camera/risk-update")


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def send_status_to_backend(state, risk_score, details, fps=0, detect_fps=0, baseline_ready=True):
    details = details or {}
    current_angle = _num(details.get("current_angle"))
    baseline_angle = details.get("baseline_angle")
    angle_deviation = abs(current_angle - _num(baseline_angle)) if baseline_angle is not None else 0.0
    payload = {
        "state": STATE_MAP.get(state, 'normal') if baseline_ready else 'initializing',
        "riskScore": float(round(risk_score, 1)),
        "metrics": {
            "angularVelocity": round(_num(details.get("angle_velocity")), 1),
            "centerVelocity": round(_num(details.get("center_y_velocity")), 3),
            "lateralVelocity": round(_num(details.get("ratio_velocity")), 3),
            "angleDeviation": round(angle_deviation, 1),
            "posePersistence": int(_num(details.get("persistence"))),
        },
        "fps": fps,
        "detectFps": detect_fps,
        "timestamp": datetime.now().isoformat(),
    }
    _async_executor.submit(_do_send_status, payload)


def _do_send_status(payload):
    try:
        requests.post(STATUS_URL, json=payload, timeout=3)
    except Exception:
        pass


def process_frame(model, frame, analyzer, current_state, warning_report, baseline=None, frame_idx=None,
                   furniture=None, prev_frame_data=None):
    timestamp = analyzer._now_fn() if analyzer._now_fn else time.time()
    frame_h = frame.shape[0]
    try:
        results = model(frame, conf=CONFIDENCE, verbose=False)
    except Exception as exc:
        print(f"  [YOLO-Pose] 推理失败，本帧跳过: {exc}")
        return current_state, 0, {
            "message": "姿态模型推理失败", "person_lost": True,
            "inference_error": str(exc)
        }, [], warning_report, FrameData(timestamp, None, None, None, False, frame_idx)

    person_detected = False
    angle = center_y = body_ratio = knee_angle = center_x = None
    left_knee_angle = right_knee_angle = None
    person_box = None
    keypoint_debug = None
    result0 = results[0] if results else None

    if result0 is not None:
        person_count = len(result0.boxes) if result0.boxes is not None else 0
        if person_count >= 2:
            target_idx = select_most_abnormal_person(result0, frame_h)
        else:
            target_idx = select_person_index(result0, frame_h, previous_box=getattr(analyzer, "target_box", None))
        if target_idx is not None:
            kpts, box = extract_keypoints(result0, frame_h, target_idx)
            if kpts is None:
                # 姿态关键点缺失时，不再根据人体框虚构身体倾斜角度。
                # 避免正常坐下、遮挡或检测抖动造成虚假的跌倒风险。
                analyzer.target_box = None

            if kpts is not None:
                if abs(CAMERA_TILT_ANGLE) >= 0.01:
                    frame_cx = frame.shape[1] / 2.0
                    frame_cy = frame_h / 2.0
                    kpts = _rotate_kpts(kpts, CAMERA_TILT_ANGLE, frame_cx, frame_cy)
                angle = calc_body_angle(kpts)
                center_y = calc_center_y(kpts, box, frame_h)
                body_ratio = calc_body_ratio(box)
                knee_details = calc_knee_angle_details(kpts)

                knee_angle = knee_details["combined"]
                left_knee_angle = knee_details["left"]
                right_knee_angle = knee_details["right"]

                # 仅用于膝关节诊断，不参与风险评分
                def debug_point(index):
                    return [
                        round(float(kpts[index][0]), 2),
                        round(float(kpts[index][1]), 2),
                        round(float(kpts[index][2]), 3)
                    ]

                keypoint_debug = {
                    "person_box": [
                        round(float(v), 2) for v in box[:4]
                    ] if box is not None else None,

                    "left_leg": {
                        "hip": debug_point(11),
                        "knee": debug_point(13),
                        "ankle": debug_point(15),
                        "angle": left_knee_angle
                    },

                    "right_leg": {
                        "hip": debug_point(12),
                        "knee": debug_point(14),
                        "ankle": debug_point(16),
                        "angle": right_knee_angle
                    },

                    "combined_angle": knee_angle
                }

                center_x = calc_center_x(kpts, box, frame.shape[1])
                prev_valid = (prev_frame_data is not None and prev_frame_data.person_detected
                              and prev_frame_data.angle is not None)
                if angle is not None and prev_valid:
                    d_ang = abs(angle - prev_frame_data.angle)
                    if d_ang > ANGLE_JUMP_MAX_DEG:
                        if angle > prev_frame_data.angle:
                            angle = prev_frame_data.angle + ANGLE_JUMP_MAX_DEG
                        else:
                            angle = prev_frame_data.angle - ANGLE_JUMP_MAX_DEG
                if angle is not None:
                    person_detected = True
                    person_box = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                    analyzer.target_box = person_box
                else:
                    analyzer.target_box = None
        else:
            analyzer.target_box = None

    frame_data = FrameData(
        timestamp,
        angle,
        center_y,
        body_ratio,
        person_detected,
        frame_idx,
        knee_angle=knee_angle,
        center_x=center_x,
        left_knee_angle=left_knee_angle,
        right_knee_angle=right_knee_angle
    )

    if baseline and not baseline.ready:
        baseline.update(frame_data)
        if baseline.ready:
            analyzer.buffer.clear()
        return STATE_NORMAL, 0, {
            "message": "初始化中" if not baseline.ready else "基准建立完成",
            "init_progress": baseline.get_progress(),
            "current_angle": round(angle, 1) if angle is not None else 0,
            "person_lost": not person_detected,
            "keypoint_debug": keypoint_debug,
        }, results, warning_report, frame_data

    analyzer.add(frame_data)

    if not person_detected:
        analyzer.furniture_sit_history.clear()
        if current_state in (STATE_HIGH_RISK, STATE_EARLY_WARNING):
            held_risk = max(getattr(analyzer, "last_valid_risk", RISK_ABNORMAL),
                            getattr(analyzer, "peak_risk_hold", 0))
            return current_state, held_risk, {
                "message": "人离开画面，保持告警态",
                "person_lost": True,
                "held_risk": held_risk,
                "current_angle": None,
                "keypoint_debug": keypoint_debug,
            }, results, warning_report, frame_data
        return STATE_NORMAL, 0, {
            "message": "未检测到有效人体姿态",
            "person_lost": True,
            "current_angle": None,
            "keypoint_debug": keypoint_debug,
        }, results, warning_report, frame_data

    near_furniture_categories = set()

    if person_box and furniture is not None:
        near_furniture_categories = furniture.near_categories(person_box, frame)

        # 家具检测刷新失败时，清空历史安全记录
        if not furniture.last_refresh_ok:
            analyzer.furniture_sit_history.clear()
    else:
        # 家具检测器不可用或人体框无效时，清空历史安全记录
        analyzer.furniture_sit_history.clear()

    near_furniture = bool(near_furniture_categories)
    sit_lie_furniture = bool(near_furniture_categories & SIT_LIE_FURNITURE_CLASSES)

    # 只有命中 chair/sofa/couch/bed 时，瞬时预判才折扣；
    # dining table 等不参与折扣。
    instant_score_raw, instant_score, instant_state, instant_debug = predict_fall_instant(
        frame_data, prev_frame_data, sit_lie_furniture=sit_lie_furniture
    )
    risk_score, details = compute_risk_score(analyzer, baseline)
    
    details["instant_score"] = round(float(instant_score), 1)
    details["instant_score_raw"] = round(float(instant_score_raw), 1)
    details["instant_state"] = instant_state
    details.update(instant_debug)
    details["furniture_categories"] = sorted(near_furniture_categories)

    strong_instant = instant_score_raw >= RISK_HIGH_RISK
    strong_trend = risk_score >= RISK_HIGH_RISK
    static_fall_evidence = details.get("absolute_posture_risk", 0) >= 45
    landing_evidence = _check_landing_confirmed(analyzer, baseline)

    # ===== 家具辅助判断：只有正常坐卧才允许折扣 =====

    # 1. 获取趋势数据
    hip_trend_valid = details.get("hip_trend_valid", False)
    knee_trend_valid = details.get("knee_trend_valid", False)

    hip_trend = details.get("hip_drop_trend", 0) or 0
    knee_trend = details.get("knee_bend_trend", 0) or 0

    angle_vel = details.get("angle_velocity", 0) or 0
    center_vel = details.get("center_y_velocity", 0) or 0
    ratio_vel = details.get("ratio_velocity", 0) or 0

    # 2. 趋势窗口必须有效，并且没有明显慢速失衡趋势
    no_slow_trend = (
        hip_trend_valid
        and knee_trend_valid
        and hip_trend < SLOW_HIP_DROP_MIN
        and knee_trend < SLOW_KNEE_BEND_MIN
    )

    # 3. 速度同时检查正负方向，避免快速反向运动被误判为无趋势
    no_fast_trend = (
        abs(angle_vel) < ANGLE_VEL_LOW
        and abs(center_vel) < CENTER_Y_VEL_LOW
        and abs(ratio_vel) < RATIO_VEL_LOW
    )

    # 4. 排除已经出现的跌倒证据
    no_alert_evidence = not (
        landing_evidence or static_fall_evidence
    )

    # 5. 判断当前姿态是否接近正常坐卧
    baseline_valid = details.get("baseline_valid", False)

    current_angle = details.get("current_angle")
    current_ratio = details.get("current_ratio")
    current_center_y = details.get("current_center_y")

    baseline_angle = details.get("baseline_angle")
    baseline_center_y = details.get("baseline_center_y")

    normal_sit_lie_posture = (
        baseline_valid
        and current_angle is not None
        and current_ratio is not None
        and current_center_y is not None
        and baseline_angle is not None
        and baseline_center_y is not None
        and current_angle < 35
        and abs(current_angle - baseline_angle) < 25
        and current_ratio < 0.75
        and -0.20 < (current_center_y - baseline_center_y) < 0.20
    )

    # 6. 当前帧是否满足全部安全条件
    cond_now = (
        sit_lie_furniture
        and normal_sit_lie_posture
        and no_slow_trend
        and no_fast_trend
        and no_alert_evidence
        and not strong_instant
        and not strong_trend
    )

    # 每帧都记录，包括不满足条件的帧
    analyzer.furniture_sit_history.append(
        (frame_data.timestamp, cond_now)
    )

    # 7. 统计最近1秒内的安全状态
    recent_cond = [
        (t, cond)
        for t, cond in analyzer.furniture_sit_history
        if frame_data.timestamp - t <= 1.0
    ]

    furniture_discount_applied = False

    if len(recent_cond) >= 3:
        time_span = recent_cond[-1][0] - recent_cond[0][0]

        # 必须至少覆盖0.8秒，避免短时间采样造成误判
        if time_span >= 0.8:
            safe_ratio = sum(
                1 for _, cond in recent_cond if cond
            ) / len(recent_cond)

            if cond_now and safe_ratio >= 0.7:
                risk_score *= FURNITURE_RISK_DISCOUNT
                details["furniture_discount"] = FURNITURE_RISK_DISCOUNT
                furniture_discount_applied = True

    details["normal_sit_lie_posture"] = normal_sit_lie_posture
    details["furniture_safe_ratio"] = (
        round(
            sum(1 for _, cond in recent_cond if cond) / len(recent_cond),
            2
        )
        if recent_cond else 0
    )
    details["furniture_discount_applied"] = furniture_discount_applied
    details["near_furniture"] = near_furniture

    if getattr(analyzer, "landing_locked", False):
        risk_score = max(risk_score, RISK_HIGH_RISK)
        details["landing_locked"] = True

    instant_prediction = instant_state == STATE_EARLY_WARNING and risk_score < RISK_EARLY_WARNING
    if instant_prediction:
        risk_score = max(risk_score, instant_score)
    details["instant_prediction"] = instant_prediction
    details["person_lost"] = False

    prev_state = current_state
    state = determine_state(
        risk_score, analyzer, current_state, warning_report, baseline,
        details, instant_prediction=instant_prediction
    )

    print(
        f"[STATE_TRACE] "
        f"prev={prev_state} "
        f"sit={details.get('is_sit_or_bend')} "
        f"current_ratio={details.get('current_ratio')} "
        f"landing_locked={getattr(analyzer, 'landing_locked', False)} "
        f"landing_confirmed={details.get('landing_confirmed')} "
        f"risk_high={risk_score >= RISK_HIGH_RISK} "
        f"risk={risk_score:.1f} "
        f"state={state}"
    )

    if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and prev_state not in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
        warning_report = WarningReport(state, timestamp, risk_score, details)
    elif state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
        warning_report.update(timestamp, angle, risk_score, details)
    elif state == STATE_RECOVERED and warning_report:
        warning_report.mark_recovered(timestamp)
    elif state == STATE_NORMAL and warning_report and prev_state != STATE_NORMAL:
        warning_report.mark_ended(timestamp)

    analyzer.last_valid_risk = risk_score
    details["total_risk"] = round(float(risk_score), 1)
    details["keypoint_debug"] = keypoint_debug

    return state, risk_score, details, results, warning_report, frame_data


class HttpFrameSource:
    def __init__(self, base_url, poll_interval=0.15):
        self.url = base_url.rstrip('/') + '/api/camera/latest-frame'
        self.poll_interval = poll_interval
        self._opened = True
        self._fail_count = 0

    def isOpened(self):
        return self._opened

    def read(self):
        try:
            resp = requests.get(self.url, timeout=3)
            if resp.status_code != 200:
                self._fail_count += 1
                if self._fail_count > 5:
                    self._opened = False
                time.sleep(0.2)
                return False, None
            frame = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                self._fail_count += 1
                if self._fail_count > 5:
                    self._opened = False
                return False, None
            self._fail_count = 0
            self._opened = True
            if self.poll_interval > 0:
                time.sleep(self.poll_interval)
            return True, frame
        except Exception:
            self._fail_count += 1
            if self._fail_count > 5:
                self._opened = False
            time.sleep(0.5)
            return False, None

    def release(self):
        pass


def main():
    parser = argparse.ArgumentParser(description="摄像头提前预警系统")
    parser.add_argument("--source", choices=["webcam", "rtsp", "http", "http-frame", "file", "images", "test-notify"], default="webcam")
    parser.add_argument("--url", type=str)
    parser.add_argument("--path", type=str)
    parser.add_argument("--dir", type=str)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-notify", action="store_true")
    parser.add_argument("--fps", type=float, default=30)
    args = parser.parse_args()

    print(f"加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("模型加载完成")
    det_model = YOLO("yolo11n.pt")
    print("检测模型(yolo11n)加载完成 — 用于家具避让")
    furniture = FurnitureDetector(det_model)

    if args.source == "test-notify":
        import time as _time
        print(f"\n{'='*60}")
        print("测试推送: 发送假预警到后端验证全链路")
        print(f"后端地址: {BACKEND_URL}")
        print(f"{'='*60}\n")
        payload1 = {
            "device": "camera-ai", "type": "early_warning", "state": "EARLY_WARNING",
            "level": "medium", "risk_score": 55.3, "message": "⚠️ 异常失衡预警（测试）",
            "details": {"angle_velocity": 75.2, "center_y_velocity": 0.08,
                        "ratio_velocity": 0.12, "persistence": 6, "current_angle": 35.0},
            "reason": "倾斜角在0.5秒内从5°快速增到35°（75°/s），连续6帧异常趋势",
            "timestamp": datetime.now().isoformat(),
        }
        print("[1/3] 发送 EARLY_WARNING...")
        try:
            resp = requests.post(BACKEND_URL, json=payload1, timeout=5)
            print(f"  后端响应: {resp.status_code} {resp.text[:100]}")
        except requests.exceptions.ConnectionError:
            print("  ❌ 连接失败！后端服务没启动或地址不对")
            print(f"  确认后端在运行: http://127.0.0.1:3000")
            return
        except Exception as e:
            print(f"  ❌ 发送失败: {e}")
            return
        print("\n  等待3秒...")
        _time.sleep(3)
        payload2 = {
            "device": "camera-ai", "type": "early_warning", "state": "HIGH_RISK",
            "level": "high", "risk_score": 78.5, "message": "🚨 高风险倾倒预警（测试）",
            "details": {"angle_velocity": 105.0, "center_y_velocity": 0.15,
                        "ratio_velocity": 0.25, "persistence": 12, "current_angle": 62.0},
            "reason": "倾斜角在0.5秒内从35°快速增到62°（105°/s），连续12帧异常趋势",
            "timestamp": datetime.now().isoformat(),
        }
        print("\n[2/3] 发送 HIGH_RISK...")
        try:
            resp = requests.post(BACKEND_URL, json=payload2, timeout=5)
            print(f"  后端响应: {resp.status_code} {resp.text[:100]}")
        except Exception as e:
            print(f"  ❌ 发送失败: {e}")
        print("\n  等待3秒...")
        _time.sleep(3)
        payload3 = {
            "device": "camera-ai", "type": "warning_cancelled", "state": "RECOVERED",
            "level": "low", "risk_score": 0, "message": "✅ 预警已取消（测试）",
            "reason": "角度回落，判定为正常动作（如弯腰）",
            "original_state": "HIGH_RISK", "duration": 3.0, "peak_angle": 62.0,
            "timestamp": datetime.now().isoformat(),
        }
        print("\n[3/3] 发送 RECOVERED（取消预警）...")
        try:
            resp = requests.post(BACKEND_URL, json=payload3, timeout=5)
            print(f"  后端响应: {resp.status_code} {resp.text[:100]}")
        except Exception as e:
            print(f"  ❌ 发送失败: {e}")
        print(f"\n{'='*60}")
        print("测试完成！")
        print(f"{'='*60}")
        return

    if args.source == "images":
        if not args.dir:
            print("请提供图片目录: --dir ...")
            return
        img_dir = Path(args.dir)
        images = sorted([f for f in img_dir.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')])
        if not images:
            print(f"目录中未找到图片: {args.dir}")
            return
        print(f"\n{'='*60}")
        print(f"图片序列测试: {len(images)} 张 | {args.fps}fps")
        print(f"目录: {args.dir}")
        print(f"{'='*60}\n")
        print(f"{'帧':>4} {'角度':>6} {'风险':>6} {'角速度':>8} {'下降':>8} {'横向化':>8} {'连续':>4} {'状态'}")
        print("-" * 80)
        analyzer = TrendAnalyzer()
        baseline = BaselineEstimator()
        current_state = STATE_NORMAL
        warning_report = None
        all_reports = []
        sim_time = 0
        frame_interval = 1.0 / args.fps
        analyzer._now_fn = lambda: sim_time
        baseline._now_fn = lambda: sim_time
        prev_frame_data = None
        paused = False
        show_debug = SHOW_DEBUG_UI
        window_name = "Fall Prediction - Image Test"
        for i, img_path in enumerate(images):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            state, risk_score, details, results, warning_report, frame_data = process_frame(
                model, frame, analyzer, current_state, warning_report, baseline, frame_idx=i+1,
                furniture=furniture, prev_frame_data=prev_frame_data
            )
            prev_frame_data = frame_data
            if not baseline.ready:
                progress = baseline.get_progress()
                if i % 10 == 0:
                    print(f"  [初始化] {progress*100:.0f}% | 当前角度: {details.get('current_angle', 0):.1f}°")
            sim_time += frame_interval
            state_changed = state != current_state
            if state_changed:
                if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
                    reason = warning_report.generate_reason()
                    print(f"\n  >>> {STATE_LABELS[state]} | 原因: {reason}")
                    if not args.no_notify:
                        send_alert_to_backend(state, risk_score, details, warning_report)
                elif state == STATE_RECOVERED and warning_report:
                    print(f"\n  >>> ✅已恢复（误报）| 峰值角度:{warning_report.peak_angle:.0f}° | 持续:{warning_report.duration:.1f}s")
                    all_reports.append(warning_report)
                    if not args.no_notify:
                        send_alert_to_backend(STATE_RECOVERED, 0, {}, warning_report)
                    warning_report = None
                elif state == STATE_NORMAL and current_state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
                    print(f"\n  >>> 超时恢复 | 峰值角度:{warning_report.peak_angle:.0f}° | 持续:{warning_report.duration:.1f}s")
                    all_reports.append(warning_report)
                    warning_report = None
                current_state = state
            angle = details.get("current_angle", 0) if "current_angle" in details else 0
            marker = "→" if state_changed else " "
            print(f"{i+1:4d} {angle:6.1f} {risk_score:6.1f} {details.get('angle_velocity',0):8.1f} {details.get('center_y_velocity',0):8.3f} {details.get('ratio_velocity',0):8.3f} {details.get('persistence',0):4d} {marker} {STATE_LABELS[state]}")
            if 65 <= i + 1 <= 145:
                print(
                    f"[诊断] 帧={i+1} "
                    f"原始风险={details.get('risk_raw')} "
                    f"峰值风险={details.get('risk_peak_hold')} "
                    f"家具={details.get('furniture_categories')} "
                    f"坐姿={details.get('normal_sit_pose')} "
                    f"坐下保护={details.get('is_sit_or_bend')} "
                    f"家具保护={details.get('furniture_discount_applied')} "
                    f"安全比例={details.get('furniture_safe_ratio')} "
                    f"髋趋势={details.get('hip_drop_trend')} "
                    f"膝趋势={details.get('knee_bend_trend')} "
                    f"慢速预警={details.get('slow_early_triggered')} "
                    f"快速预警={details.get('fast_early_triggered')}"
                )
            if args.show:
                annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
                if show_debug:
                    state_color = (0, 0, 255) if state not in (STATE_NORMAL, STATE_RECOVERED) else (0, 255, 0)
                    cv2.putText(annotated,
                                f"{STATE_LABELS[state]} | Risk:{risk_score:.0f} | Angle:{angle:.0f} | Frame:{i+1}/{len(images)}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
                    y_img_box = [54]

                    def draw_img_txt(text, color):
                        cv2.putText(annotated, text, (10, y_img_box[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                        y_img_box[0] += 18

                    hip_valid_txt = "有效" if details.get("hip_trend_valid") else "不足"
                    knee_valid_txt = "有效" if details.get("knee_trend_valid") else "不足"
                    draw_img_txt(
                        f"髋降趋势:{details.get('hip_drop_trend', 0):.3f}({hip_valid_txt}) "
                        f"膝弯趋势:{details.get('knee_bend_trend', 0):.0f}({knee_valid_txt})",
                        (180, 255, 180)
                    )
                    draw_img_txt(
                        f"慢速:髋{details.get('slow_hip_risk', 0):.1f} 膝{details.get('slow_knee_risk', 0):.1f} 组合{details.get('slow_combo_bonus', 0):.1f}",
                        (180, 255, 180)
                    )
                    draw_img_txt(
                        f"姿态+慢速:{details.get('posture_and_slow', 0):.1f} 步态(辅助):{details.get('gait_evidence', {}).get('raw', 0):.0f}",
                        (180, 255, 180)
                    )
                    draw_legend(annotated)
                if paused:
                    h_, w_ = annotated.shape[:2]
                    cv2.putText(annotated, "PAUSED (Space to resume, Q to quit)",
                                (w_ // 2 - 220, h_ // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                buttons = build_buttons(annotated.shape[1], annotated.shape[0], paused, show_debug)
                clicked = draw_buttons(annotated, buttons)
                create_resizable_window(window_name)
                imshow_fit(window_name, annotated)
                ensure_mouse_callback(window_name)
                if clicked == "toggle_pause":
                    paused = not paused
                    print(f"\n{'⏸ 已暂停（空格或按钮继续，Q 退出）' if paused else '▶ 继续检测'}")
                elif clicked == "toggle_debug_ui":
                    show_debug = not show_debug
                    print(f"\n🎛 切换调试UI → {'演示模式（干净）' if not show_debug else '调试模式'}")
                elif clicked == "manual_screenshot":
                    shot_path = Path("results") / f"manual_img_{i+1:04d}.jpg"
                    shot_path.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(shot_path), annotated)
                    print(f"\n📷 手动截图保存: {shot_path}")
                elif clicked == "quit":
                    cv2.destroyAllWindows()
                    print("\n系统已停止")
                    return
                key = cv2.waitKey(100) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    paused = not paused
                    if paused:
                        print("\n⏸ 已暂停（空格/按钮继续，Q 退出）")
                    else:
                        print("\n▶ 继续检测")
                elif key == ord('f'):
                    full = toggle_fullscreen(window_name)
                    print(f"\n🖥  全屏: {'开' if full else '关'}")
                while paused:
                    annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
                    if show_debug:
                        draw_legend(annotated)
                    h_, w_ = annotated.shape[:2]
                    cv2.putText(annotated, "PAUSED (Space/Resume button, Q/Quit button)",
                                (w_ // 2 - 260, h_ // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)
                    buttons = build_buttons(annotated.shape[1], annotated.shape[0], paused, show_debug)
                    clicked = draw_buttons(annotated, buttons)
                    imshow_fit(window_name, annotated)
                    ensure_mouse_callback(window_name)
                    if clicked == "toggle_pause":
                        paused = False
                        print("\n▶ 继续检测")
                    elif clicked == "toggle_debug_ui":
                        show_debug = not show_debug
                        print(f"\n🎛 切换调试UI → {'演示模式（干净）' if not show_debug else '调试模式'}")
                    elif clicked == "quit":
                        cv2.destroyAllWindows()
                        print("\n系统已停止")
                        return
                    key = cv2.waitKey(50) & 0xFF
                    if key == ord(' '):
                        paused = False
                        print("\n▶ 继续检测")
                    elif key == ord('q'):
                        cv2.destroyAllWindows()
                        print("\n系统已停止")
                        return
                    elif key == ord('f'):
                        full = toggle_fullscreen(window_name)
                        print(f"\n🖥  全屏: {'开' if full else '关'}")
        if warning_report:
            warning_report.mark_ended(sim_time)
            all_reports.append(warning_report)
        report_path = Path("results/prediction_report.json")
        report_path.parent.mkdir(exist_ok=True)
        full_report = {
            "test_dir": str(args.dir),
            "total_frames": len(images),
            "fps": args.fps,
            "warning_count": len(all_reports),
            "warnings": [r.to_dict() for r in all_reports],
            "summary": {
                "early_warnings": sum(1 for r in all_reports if r.trigger_state == STATE_EARLY_WARNING),
                "high_risk_warnings": sum(1 for r in all_reports if r.trigger_state == STATE_HIGH_RISK),
                "recovered": sum(1 for r in all_reports if r.recovered),
                "not_recovered": sum(1 for r in all_reports if not r.recovered),
            },
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        print(f"\n{'='*60}")
        print(f"测试完成")
        print(f"  预警次数: {len(all_reports)}")
        print(f"  提前预警: {full_report['summary']['early_warnings']}")
        print(f"  高风险: {full_report['summary']['high_risk_warnings']}")
        print(f"  已恢复(误报): {full_report['summary']['recovered']}")
        print(f"  未恢复(可能跌倒): {full_report['summary']['not_recovered']}")
        print(f"  报告已保存: {report_path}")
        print(f"{'='*60}")
        if args.show:
            cv2.destroyAllWindows()
        return

    if args.source == "webcam":
        cap = cv2.VideoCapture(args.camera)
        print(f"打开摄像头 #{args.camera}")
    elif args.source in ("rtsp", "http"):
        if not args.url:
            print(f"请提供 {'RTSP' if args.source == 'rtsp' else 'HTTP'} 地址: --url ...")
            return
        cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_FPS, 15)
        try:
            cap.set(cv2.CAP_PROP_FFMPEG_FLAGS, "discardcorrupt")
        except AttributeError:
            pass
        print(f"连接 {args.source.upper()}: {args.url}")
        print("传输协议: FFmpeg + TCP (更稳定)")
    elif args.source == "http-frame":
        if not args.url:
            print("请提供后端地址: --url http://127.0.0.1:3000")
            return
        cap = HttpFrameSource(args.url)
        print(f"HTTP 帧拉取: {args.url}/api/camera/latest-frame")
        print("画面源: 后端 JPEG 流（与小程序完全一致）")
    elif args.source == "file":
        if not args.path:
            print("请提供视频文件路径: --path video.mp4")
            return
        cap = cv2.VideoCapture(args.path)
        print(f"播放视频: {args.path}")

    if not cap.isOpened():
        print("视频源未就绪，等待后端推流...")
        for wait_i in range(30):
            time.sleep(2)
            if args.source == "webcam":
                cap = cv2.VideoCapture(args.camera)
            elif args.source == "http-frame":
                cap = HttpFrameSource(args.url)
            else:
                cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_FPS, 15)
                try:
                    cap.set(cv2.CAP_PROP_FFMPEG_FLAGS, "discardcorrupt")
                except AttributeError:
                    pass
            if cap.isOpened():
                print(f"✅ 连接成功（等待 {wait_i*2}s）")
                break
            print(f"  重试 {wait_i+1}/30...")
        if not cap.isOpened():
            print("❌ 无法打开视频源（已等待 60s）")
            return

    analyzer = TrendAnalyzer()
    baseline = BaselineEstimator()
    current_state = STATE_NORMAL
    warning_report = None
    fps_counter = 0
    fps_timer = time.time()
    fps = 0
    detect_fps = 0
    detect_counter = 0
    frame_idx = 0
    prev_frame_data = None
    last_event_alert_time = 0
    last_event_state = None
    pending_alert_time = 0
    person_lost_time = 0

    print("\n" + "=" * 60)
    print("摄像头提前预警系统已启动")
    print("=" * 60)
    print(f"状态: {current_state} | 风险: 0")
    print(f"跳帧检测: 每 {FRAME_SKIP} 帧检测 1 次 (约 {30//FRAME_SKIP} FPS)")
    print(f"连续帧要求: 异常{MIN_ABNORMAL_FRAMES}帧 / 预警{MIN_EARLY_WARNING_FRAMES}帧 / 高风险{MIN_HIGH_RISK_FRAMES}帧")
    print(f"事件冷却: {EVENT_COOLDOWN}s (同一次事件只报一次)")
    print(f"截图: 高风险={'开' if SCREENSHOT_ON_FALL else '关'} / 提前预警={'开' if SCREENSHOT_ON_WARNING else '关'}")
    print(f"初始化: {INIT_TIME}s 基准采集（{INIT_MIN_FRAMES}帧）")
    print("按键: 空格 暂停 | F 全屏切换 | Q 退出" if args.show else "按 Q 退出")
    print("=" * 60 + "\n")

    def frame_to_base64(frame, max_width=SCREENSHOT_MAX_WIDTH, quality=SCREENSHOT_QUALITY):
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_w, new_h = max_width, int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        import base64
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('utf-8')

    def should_send_alert(state, now):
        nonlocal last_event_alert_time, last_event_state
        if state not in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
            return False, False
        elapsed = now - last_event_alert_time
        if elapsed >= EVENT_COOLDOWN:
            return True, False
        if last_event_state == STATE_EARLY_WARNING and state == STATE_HIGH_RISK:
            return True, True
        return False, False

    try:
        last_results = None
        last_details = {"current_angle": 0}
        last_state = STATE_NORMAL
        last_risk = 0
        reconnect_count = 0
        last_status_time = 0
        paused = False
        show_debug = SHOW_DEBUG_UI
        window_name = "Fall Prediction"

        while True:
            ret, frame = cap.read()
            if not ret:
                reconnect_count += 1
                ts = datetime.now().strftime('%H:%M:%S')
                print(f"\n[{ts}] ⚠️  视频流中断，正在重连 (第 {reconnect_count} 次)...")
                cap.release()
                time.sleep(2)
                if args.source == "webcam":
                    cap = cv2.VideoCapture(args.camera)
                elif args.source == "http-frame":
                    cap = HttpFrameSource(args.url)
                else:
                    cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
                    try:
                        cap.set(cv2.CAP_PROP_FFMPEG_FLAGS, "discardcorrupt")
                    except AttributeError:
                        pass
                if cap.isOpened():
                    print(f"[{ts}] ✅ 重连成功，继续检测")
                    reconnect_count = 0
                    baseline = BaselineEstimator()
                    analyzer = TrendAnalyzer()
                    current_state = STATE_NORMAL
                    warning_report = None
                    pending_alert_time = 0
                    frame_idx = 0
                    prev_frame_data = None
                    continue
                else:
                    print(f"[{ts}] ❌ 重连失败，3 秒后再试...")
                    time.sleep(3)
                    continue
            if reconnect_count > 0:
                reconnect_count = 0
            frame_idx += 1

            if frame_idx % FRAME_SKIP == 0:
                state, risk_score, details, results, warning_report, frame_data = process_frame(
                    model, frame, analyzer, current_state, warning_report, baseline, frame_idx,
                    furniture=furniture, prev_frame_data=prev_frame_data
                )
                prev_frame_data = frame_data
                detect_counter += 1
                last_results = results
                last_details = details
                last_state = state
                last_risk = risk_score

                if state in (STATE_HIGH_RISK, STATE_EARLY_WARNING) and details.get("person_lost"):
                    if person_lost_time == 0:
                        person_lost_time = time.time()
                        print(f"\n  [保持态] 人离开画面，保持 {STATE_LABELS[state]} 30秒")
                    elif time.time() - person_lost_time > 30:
                        state = STATE_NORMAL
                        print(f"\n  [超时] 人离开画面超30秒，关闭告警态")
                        if warning_report:
                            warning_report.mark_ended(time.time())
                            if not args.no_notify:
                                send_alert_to_backend(STATE_RECOVERED, 0, {}, warning_report)
                            warning_report = None
                        last_event_alert_time = 0
                        last_event_state = None
                        person_lost_time = 0
                else:
                    person_lost_time = 0

                if state != current_state:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 状态变化: {STATE_LABELS[current_state]} → {STATE_LABELS[state]}")
                    now = time.time()
                    if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
                        should_send, is_upgrade = should_send_alert(state, now)
                        if should_send:
                            if state == STATE_EARLY_WARNING and not is_upgrade:
                                pending_alert_time = now
                                print(f"  原因: {warning_report.generate_reason()}")
                                print(f"  ⏳ 预警待发: 等待 {PENDING_ALERT_SECONDS}s 确认是否升级为高风险...")
                            else:
                                if pending_alert_time > 0:
                                    print(f"  ⏩ 跳过提前预警，直接发送高风险")
                                    pending_alert_time = 0
                                print(f"  原因: {warning_report.generate_reason()}")
                                if is_upgrade:
                                    print(f"  ⬆️ 升级告警: 提前预警 → 高风险")
                                if not args.no_notify:
                                    screenshot = None
                                    if (state == STATE_HIGH_RISK and SCREENSHOT_ON_FALL) or \
                                       (state == STATE_EARLY_WARNING and SCREENSHOT_ON_WARNING):
                                        screenshot = frame_to_base64(frame)
                                        print(f"  📷 已截图 (宽度: {SCREENSHOT_MAX_WIDTH}px, 质量: {SCREENSHOT_QUALITY}%)")
                                    send_alert_to_backend(state, risk_score, details, warning_report, screenshot)
                                last_event_alert_time = now
                                last_event_state = state
                        else:
                            remain = int(EVENT_COOLDOWN - (now - last_event_alert_time))
                            print(f"  ⏳ 事件冷却中 ({remain}s)，跳过发送")
                    elif state == STATE_RECOVERED and warning_report:
                        print(f"  ✅ 误报恢复 | 峰值角度:{warning_report.peak_angle:.0f}° | 持续:{warning_report.duration:.1f}s")
                        pending_alert_time = 0
                        if not args.no_notify:
                            send_alert_to_backend(STATE_RECOVERED, 0, {}, warning_report)
                        warning_report = None
                        last_event_alert_time = 0
                        last_event_state = None
                    elif state == STATE_NORMAL:
                        if pending_alert_time > 0:
                            print(f"  ❌ 待发预警取消（状态变为 {STATE_LABELS[state]}）")
                            pending_alert_time = 0
                        if warning_report and last_event_state in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
                            print(f"  🔕 预警结束 | 峰值角度:{warning_report.peak_angle:.0f}° | 持续:{warning_report.duration:.1f}s")
                            if not args.no_notify:
                                send_alert_to_backend(STATE_RECOVERED, 0, {}, warning_report)
                            warning_report = None
                        last_event_alert_time = 0
                        last_event_state = None
                    elif state == STATE_ABNORMAL and pending_alert_time > 0:
                        print(f"  ❌ 待发预警取消（状态变为 {STATE_LABELS[state]}）")
                        pending_alert_time = 0
                    current_state = state

                if state == STATE_HIGH_RISK and warning_report and last_event_state == STATE_HIGH_RISK:
                    now = time.time()
                    if last_event_alert_time > 0 and now - last_event_alert_time >= HIGH_RISK_REPEAT_SECONDS:
                        print(f"  🔁 高风险持续，{HIGH_RISK_REPEAT_SECONDS}s 到期复报")
                        if not args.no_notify:
                            screenshot = frame_to_base64(frame) if SCREENSHOT_ON_FALL else None
                            send_alert_to_backend(STATE_HIGH_RISK, risk_score, details, warning_report, screenshot)
                        last_event_alert_time = now

                if pending_alert_time > 0:
                    now = time.time()
                    if now - pending_alert_time >= PENDING_ALERT_SECONDS:
                        print(f"  📤 未升级为高风险，发送提前预警")
                        if not args.no_notify:
                            screenshot = None
                            if SCREENSHOT_ON_WARNING:
                                screenshot = frame_to_base64(frame)
                                print(f"  📷 已截图 (宽度: {SCREENSHOT_MAX_WIDTH}px, 质量: {SCREENSHOT_QUALITY}%)")
                            send_alert_to_backend(STATE_EARLY_WARNING, risk_score, details, warning_report, screenshot)
                        last_event_alert_time = now
                        last_event_state = STATE_EARLY_WARNING
                        pending_alert_time = 0
            else:
                state = last_state
                risk_score = last_risk
                details = last_details
                results = last_results

            fps_counter += 1
            now = time.time()
            if now - fps_timer >= 1.0:
                fps = fps_counter
                detect_fps = detect_counter
                fps_counter = 0
                detect_counter = 0
                fps_timer = now
                angle = details.get("current_angle", 0)
                if not baseline.ready:
                    init_pct = baseline.get_progress() * 100
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] 🔄 初始化中 {init_pct:3.0f}% | 角度:{angle:5.1f}° | 基准:{baseline.baseline_angle:4.1f}° | FPS:{fps}", end="\r")
                else:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] {STATE_LABELS[state]:12s} | 风险:{risk_score:5.1f} | 角度:{angle:5.1f}° | 实际FPS:{fps} | 检测FPS:{detect_fps}", end="\r")
                if now - last_status_time >= 3.0:
                    send_status_to_backend(state, risk_score, details, fps, detect_fps, baseline.ready)
                    last_status_time = now

            if args.show:
                if results is not None:
                    annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
                else:
                    annotated = frame.copy()

                if show_debug:
                    y_offset = 20

                    def draw_txt(text, color):
                        nonlocal y_offset
                        cv2.putText(annotated, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                        y_offset += 18

                    state_color = (0, 0, 255) if state not in (STATE_NORMAL, STATE_RECOVERED) else (0, 255, 0)
                    raw = details.get('risk_raw', risk_score)
                    peak = details.get('risk_peak_hold', risk_score)
                    smooth = details.get('risk_smooth', risk_score)
                    draw_txt(
                        f"{STATE_LABELS[state]} Risk:{risk_score:.0f} (raw:{raw:.0f} peak:{peak:.0f} smooth:{smooth:.0f}) Angle:{details.get('current_angle', 0):.0f}",
                        state_color
                    )
                    draw_txt(f"Baseline:{details.get('baseline_angle', 0):.1f} Persist:{details.get('persistence_seconds', 0):.2f}s", (200, 200, 200))
                    draw_txt(f"角速度:{details.get('angle_velocity', 0):.0f} °/s", (255, 255, 0))
                    draw_txt(f"下降:{details.get('center_y_velocity', 0):.3f}", (255, 255, 0))
                    draw_txt(f"横向化:{details.get('ratio_velocity', 0):.3f}", (255, 255, 0))
                    draw_txt(f"异常帧:{details.get('persistence', 0)}", (255, 255, 0))
                    # 新增慢速趋势调试
                    hip_valid_txt = "有效" if details.get("hip_trend_valid") else "不足"
                    knee_valid_txt = "有效" if details.get("knee_trend_valid") else "不足"
                    draw_txt(
                        f"髋降趋势:{details.get('hip_drop_trend', 0):.3f}({hip_valid_txt}) "
                        f"膝弯趋势:{details.get('knee_bend_trend', 0):.0f}({knee_valid_txt})",
                        (180, 255, 180)
                    )
                    draw_txt(f"慢速:髋{details.get('slow_hip_risk', 0):.1f} 膝{details.get('slow_knee_risk', 0):.1f} 组合{details.get('slow_combo_bonus', 0):.1f}", (180, 255, 180))
                    draw_txt(f"姿态+慢速:{details.get('posture_and_slow', 0):.1f} 步态(辅助):{details.get('gait_evidence', {}).get('raw', 0):.0f}", (180, 255, 180))

                    if details.get("furniture_discount_applied"):
                        draw_txt("家具折扣生效", (0, 165, 255))
                    elif details.get("near_furniture"):
                        cats = ",".join(details.get("furniture_categories", []))
                        draw_txt(f"邻近家具:{cats}(未折扣)", (0, 165, 255))
                    land_ok = details.get("landing_confirmed", False)
                    if land_ok:
                        draw_txt("落地确认", (0, 0, 255))
                    if warning_report is not None and state in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
                        reason = warning_report.generate_reason()
                        max_len = 55
                        for i in range(0, len(reason), max_len):
                            draw_txt(reason[i:i + max_len], (0, 0, 255))
                    draw_txt(f"FPS:{fps}/{detect_fps}", (200, 200, 200))
                    draw_legend(annotated)

                if paused:
                    h_, w_ = annotated.shape[:2]
                    cv2.putText(annotated, "PAUSED (Space/Resume button, Q/Quit button)",
                                (w_ // 2 - 260, h_ // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)

                buttons = build_buttons(annotated.shape[1], annotated.shape[0], paused, show_debug)
                clicked = draw_buttons(annotated, buttons)
                create_resizable_window(window_name)
                imshow_fit(window_name, annotated)
                ensure_mouse_callback(window_name)

                if clicked == "toggle_pause":
                    paused = not paused
                    print(f"\n{'⏸ 已暂停（空格/按钮继续，Q 退出）' if paused else '▶ 继续检测'}")
                elif clicked == "toggle_debug_ui":
                    show_debug = not show_debug
                    print(f"\n🎛 切换调试UI → {'演示模式（干净）' if not show_debug else '调试模式'}")
                elif clicked == "manual_screenshot":
                    shot_path = Path("results") / f"manual_cam_{frame_idx:06d}.jpg"
                    shot_path.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(shot_path), annotated)
                    print(f"\n📷 手动截图保存: {shot_path}")
                elif clicked == "quit":
                    cv2.destroyAllWindows()
                    _async_executor.shutdown(wait=True)
                    print("\n系统已停止")
                    sys.exit(0)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    paused = not paused
                    if paused:
                        print("\n⏸ 已暂停（空格/按钮继续，Q 退出）")
                    else:
                        print("\n▶ 继续检测")
                elif key == ord('f'):
                    full = toggle_fullscreen(window_name)
                    print(f"\n🖥  全屏: {'开' if full else '关'}")

                if paused:
                    while True:
                        if results is not None:
                            pause_frame = results[0].plot(conf=False, labels=False) if results else frame.copy()
                        else:
                            pause_frame = frame.copy()
                        if show_debug:
                            draw_legend(pause_frame)
                        h_, w_ = pause_frame.shape[:2]
                        cv2.putText(pause_frame, "PAUSED (Space/Resume button, Q/Quit button)",
                                    (w_ // 2 - 260, h_ // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)
                        buttons = build_buttons(pause_frame.shape[1], pause_frame.shape[0], paused, show_debug)
                        clicked = draw_buttons(pause_frame, buttons)
                        imshow_fit(window_name, pause_frame)
                        ensure_mouse_callback(window_name)
                        if clicked == "toggle_pause":
                            paused = False
                            print("\n▶ 继续检测")
                            break
                        elif clicked == "toggle_debug_ui":
                            show_debug = not show_debug
                            print(f"\n🎛 切换调试UI → {'演示模式（干净）' if not show_debug else '调试模式'}")
                        elif clicked == "manual_screenshot":
                            shot_path = Path("results") / f"manual_pause.jpg"
                            shot_path.parent.mkdir(exist_ok=True)
                            cv2.imwrite(str(shot_path), pause_frame)
                            print(f"\n📷 手动截图保存: {shot_path}")
                        elif clicked == "quit":
                            cv2.destroyAllWindows()
                            _async_executor.shutdown(wait=True)
                            print("\n系统已停止")
                            sys.exit(0)
                        key = cv2.waitKey(50) & 0xFF
                        if key == ord(' '):
                            paused = False
                            print("\n▶ 继续检测")
                            break
                        elif key == ord('q'):
                            cv2.destroyAllWindows()
                            _async_executor.shutdown(wait=True)
                            print("\n系统已停止")
                            sys.exit(0)
                        elif key == ord('f'):
                            full = toggle_fullscreen(window_name)
                            print(f"\n🖥  全屏: {'开' if full else '关'}")
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        _async_executor.shutdown(wait=True)
        print("\n系统已停止")


if __name__ == "__main__":
    main()