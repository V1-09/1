"""
摄像头提前预警系统 - 基于YOLO Pose的异常失衡趋势检测

职责：检测跌倒之前的异常姿态变化趋势，提前预警
状态机：NORMAL → ABNORMAL → EARLY_WARNING → HIGH_RISK → RECOVERED
注意：不负责最终跌倒确认（由毫米波雷达 fallStatus 负责）

用法：
  python fall_prediction.py --source webcam              # 本地摄像头
  python fall_prediction.py --source http --url http://192.168.10.112:8889/hikcamera  # HTTP视频流
  python fall_prediction.py --source rtsp --url rtsp://192.168.10.112:8554/hikcamera  # MediaMTX RTSP流（推荐）
  python fall_prediction.py --source rtsp --url rtsp://...  # RTSP流
  python fall_prediction.py --source http-frame --url http://127.0.0.1:3000  # 从后端HTTP拉帧（与小程序画面一致）
  python fall_prediction.py --source file --path test.mp4   # 视频文件测试
  python fall_prediction.py --source images --dir D:\\elderly-ai\\data\\images\\fall\\fall-01-cam0-rgb  # 图片序列测试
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

# 异步发送HTTP请求的线程池，避免阻塞AI主循环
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
CONFIDENCE = 0.45  # 平衡：过滤低置信度误检，同时保留躺卧姿态检测

# 后端回调地址（支持环境变量 BACKEND_URL 配置）
BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:3000/api/camera/alert")

# ===== 性能优化 =====
# 跳帧检测：每 N 帧跑一次 YOLO（1=逐帧, 2=隔一帧, 3=每3帧...）
FRAME_SKIP = 2

# 家具检测间隔：每 N 个检测帧才跑一次 yolo11n，其余帧复用家具框（家具不动，只需重算 IoU）
FURNITURE_CHECK_INTERVAL = 15

# 时间序列缓存：保留最近 3 秒的帧数据
BUFFER_SECONDS = 3.0
MAX_BUFFER_SIZE = 90  # 最多 90 帧（~30fps × 3s）

# ===== 第一层：人体稳定初始化（缩短等待，快速进入检测） =====
INIT_TIME = 1.5  # 前 1.5 秒只采集基准，不报警（原5秒太长）
INIT_MIN_FRAMES = 5  # 初始化最少需要 5 帧有效数据（原20帧）

# ===== 风险评分权重（变化量为主，不是绝对值） =====
# 真正跌倒时下降和横向变化更稳定，角速度容易被弯腰等动作拉高
WEIGHT_ANGLE_VEL = 20
WEIGHT_CENTER_VEL = 20
WEIGHT_RATIO_VEL = 15
WEIGHT_PERSISTENCE = 10
WEIGHT_POSTURE = 35

# ===== 步态稳定性/摆动频率（新增辅助维度）=====
WEIGHT_GAIT = 20
GAIT_WINDOW_SECONDS = 2.5
GAIT_ANGLE_STD_LOW = 2.0
GAIT_ANGLE_STD_HIGH = 9.0
GAIT_FLIP_LOW = 2
GAIT_FLIP_HIGH = 8
GAIT_HIP_STD_LOW = 0.015
GAIT_HIP_STD_HIGH = 0.05

# 关键点单帧跳变限幅（度）
ANGLE_JUMP_MAX_DEG = 25.0

# 膝角分档（度）
KNEE_ANGLE_STRAIGHT = 160
KNEE_ANGLE_MILD = 130
KNEE_ANGLE_DEEP = 100

# ===== 角速度阈值（度/秒） =====
ANGLE_VEL_LOW = 20     # 轻度变化
ANGLE_VEL_MID = 50     # 明显变化
ANGLE_VEL_HIGH = 90    # 急速倾倒

# ===== 中心下降速度阈值（归一化/秒） =====
CENTER_Y_VEL_LOW = 0.10
CENTER_Y_VEL_MID = 0.25
CENTER_Y_VEL_HIGH = 0.45

# ===== 横向化速度阈值（比率/秒） =====
RATIO_VEL_LOW = 0.20
RATIO_VEL_MID = 0.50
RATIO_VEL_HIGH = 0.90

# ===== 第三层：状态机（按持续时间分级） =====
# 检测约 12fps，10帧≈1秒，12帧≈1秒，20帧≈1.7秒
RISK_ABNORMAL = 45
RISK_EARLY_WARNING = 65
RISK_HIGH_RISK = 80

MIN_ABNORMAL_FRAMES = 10       # 异常：约 1 秒
MIN_EARLY_WARNING_FRAMES = 12  # 提前预警：约 1 秒
MIN_HIGH_RISK_FRAMES = 20      # 高风险：约 1.7 秒
MIN_PERSISTENCE_FRAMES = MIN_EARLY_WARNING_FRAMES  # 持续异常帧数阈值

# 状态门槛按实际时间计算，避免摄像头帧率变化导致固定帧数对应的时间漂移。
MIN_ABNORMAL_SECONDS = 0.8
MIN_EARLY_WARNING_SECONDS = 1.0
MIN_HIGH_RISK_SECONDS = 1.65

# 异常帧占比下限：低于该占比视为抖动噪声；高于则直接返回异常帧数
# （原 0.6 过高，断续的真实前兆会被整段丢弃，导致后续帧数门槛永远达不到）
MIN_ABNORMAL_RATIO = 0.3

# ===== 警告级阈值（介于 LOW 和 HIGH 之间，用于 generate_reason） =====
ANGLE_VEL_WARNING = ANGLE_VEL_MID
CENTER_Y_VEL_WARNING = CENTER_Y_VEL_MID
RATIO_VEL_WARNING = RATIO_VEL_MID

# ===== 第五层：落地确认 =====
# 真正跌倒后应该保持低姿态
LANDING_HEIGHT_DROP = 0.25     # 髋部绝对高度相对基准下降超过 25% 画面高
LANDING_HOLD_FRAMES = 15       # 兼容展示/统计
LANDING_HOLD_SECONDS = 1.25   # 按实际时间判断保持低姿态
LANDING_RATIO_THRESHOLD = 0.8  # 宽高比 > 0.8（横向躺倒）

# ===== 恢复检测 =====
RECOVERY_SECONDS = 5.0    # 5秒内恢复 → 误报
RECOVERY_ANGLE_DELTA = 15  # 角度回落到比峰值低 15° → 恢复

# ===== 事件冷却（防止预警风暴） =====
EVENT_COOLDOWN = 60       # 全局事件冷却 60 秒（恢复后立即重置）
# 高风险持续时的定期复报间隔（人一直躺在地上时定期提醒，而非每 10 秒刷屏）
HIGH_RISK_REPEAT_SECONDS = 30

# ===== 预警时间线长度上限 =====
# 长时间高危时 timeline 会无限增长，导致 to_dict 生成的 JSON 过大
TIMELINE_MAX = 300

# ===== 待发预警延迟（急速跌倒时跳过提前预警，直接发高风险） =====
# EARLY_WARNING 触发后不立即发送，等待此秒数：
#   - 期间升级到 HIGH_RISK → 跳过提前预警，直接发高风险
#   - 超时仍未升级 → 发送提前预警
PENDING_ALERT_SECONDS = 0.6

# ===== 截图控制 =====
SCREENSHOT_ON_FALL = True         # 高风险跌倒截图
SCREENSHOT_ON_WARNING = True      # 提前预警也截图（老师要求：所有摄像头预警都要保留证据）
SCREENSHOT_MAX_WIDTH = 480
SCREENSHOT_QUALITY = 50

# ========== 画面调试 UI 总开关 ==========
# True  = 调试模式：画面左侧所有指标 + 家具/落地/预警原因 + 右上角图例，开发测试用
# False = 答辩演示模式：画面只保留 YOLO 原生蓝框 + 彩色骨架点，干净整洁
SHOW_DEBUG_UI = True

# ========== 摄像头倾斜补偿（角度，度）==========
# 不改动预览画面，只矫正算法内部计算用的关键点坐标
# 摄像头物理向左歪 → 填正数（如 8.0）；向右歪 → 填负数（如 -6.0）；摆正保持 0.0
# 效果：摄像头歪的时候，人明明站直，算法不会误算出很大倾斜角度
CAMERA_TILT_ANGLE = 0.0


def _rotate_kpts(kpts, angle_deg, cx, cy):
    """绕画面中心旋转关键点坐标，补偿摄像头倾斜。
    输入: kpts.shape=(N,3)  [x, y, conf]
    angle_deg: 摄像头物理歪斜角（正=左歪）。内部反方向旋转关键点。
    画面显示不改动，只返回矫正后的关键点数组。
    """
    if abs(angle_deg) < 0.01 or kpts is None:
        return kpts
    rad = math.radians(-angle_deg)  # 反方向旋转
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    out = kpts.copy()
    xs = kpts[:, 0] - cx
    ys = kpts[:, 1] - cy
    out[:, 0] = cos_a * xs - sin_a * ys + cx
    out[:, 1] = sin_a * xs + cos_a * ys + cy
    return out


def draw_legend(img):
    """在右上角画图例面板（更紧凑）。"""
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


# ========== 画面假按钮系统（鼠标点击交互）==========
# 按钮坐标以"原始图片坐标"存储（annotated 原图尺寸），
# 鼠标事件返回"窗口客户区坐标"，两者通过 _scale_map 做反向映射。
_btn_ctx = {
    "buttons": [],        # image-space 按钮列表
    "hover_idx": -1,
    "press_idx": -1,
    "clicked": None,
    "enabled": False,
}

# 每个窗口的尺寸/缩放信息：
#   _win_scale[name] = (src_w, src_h, win_w, win_h, off_x, off_y)
#   src_* = 原始 annotated 图片尺寸
#   win_* = 显示窗口的真实客户区尺寸
#   off_* = letterbox 居中偏移（目前无 letterbox，全为 0）
_win_scale = {}


def _hit_test(mx, my, x1, y1, x2, y2):
    return x1 <= mx <= x2 and y1 <= my <= y2


def _translate_mouse_to_image(window_name, mx, my):
    """把窗口客户区坐标 → 原始图片坐标。"""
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
    """OpenCV setMouseCallback 回调。
    x/y 是窗口客户区坐标 —— 必须映射回图片坐标才能命中按钮。
    param 由 ensure_mouse_callback 传入，是窗口名字符串。
    """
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
    """在图片上绘制按钮（坐标系就是 img 的像素坐标）。"""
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
    """根据画面尺寸动态生成左下角按钮列表。"""
    btn_w, btn_h = 96, 28
    gap = 6
    margin = 10
    y1 = img_h - btn_h - margin
    y2 = y1 + btn_h

    # 按钮文字根据运行时状态动态切换（去掉 emoji：OpenCV Hershey 字体不支持 emoji，
    # 会全部渲染成问号方块 ❓❓❓❓ —— 这是底层限制）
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
    """给指定窗口绑定鼠标回调。每窗口独立绑定，param 透传窗口名。"""
    cv2.setMouseCallback(window_name, _on_mouse, param=window_name)
    _btn_ctx["enabled"] = True


# ========== 全屏 / 窗口自适应 ==========
_fullscreen_windows = {}

# OpenCV 4.5+ 的 getWindowImageRect 在 Windows 上返回的是"上一张显示的图片尺寸"，
# 不是窗口真实客户区。所以我们自己用 ctypes 拿真实值。
_user32 = None


def _get_real_window_client_size(window_name):
    """用 Windows API 拿到 OpenCV 窗口的真实客户区宽高。"""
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
    """创建可自由拉伸的窗口（WINDOW_NORMAL），默认 1280x720。只在首次调用时 resizeWindow，
    之后用户拖拽的尺寸由 Windows 保留，不强制拉回。
    """
    if window_name not in _win_scale:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        _fullscreen_windows[window_name] = False
        _win_scale[window_name] = (640, 480, 1280, 720, 0, 0)


def imshow_fit(window_name, img):
    """把 img 按原始宽高比缩放，居中贴到窗口真实客户区（letterbox 留边）。
    绝不拉伸变形。留的黑边以后可用来放监控日志/告警时间线。
    返回 (off_x, off_y) —— 图片在窗口内的居中偏移（给按钮坐标映射用）。
    """
    src_h, src_w = img.shape[:2]

    # 1) 用 Windows API 拿真实窗口尺寸；拿不到就信存储值或硬兜底
    got_size = _get_real_window_client_size(window_name)
    if got_size:
        win_w, win_h = got_size
    else:
        prev = _win_scale.get(window_name)
        if prev:
            win_w, win_h = prev[2], prev[3]
        else:
            win_w, win_h = 1280, 720

    # 2) 等比缩放（选较小比例，保证完整显示）
    scale = min(win_w / src_w, win_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    off_x = (win_w - new_w) // 2
    off_y = (win_h - new_h) // 2

    # 3) 更新坐标映射表（带居中偏移，鼠标/按钮都走这里）
    _win_scale[window_name] = (src_w, src_h, new_w, new_h, off_x, off_y)

    # 4) 等尺寸直接显示
    if new_w == src_w and new_h == src_h and new_w == win_w and new_h == win_h:
        cv2.imshow(window_name, img)
        return

    # 5) 先缩放到目标比例，再居中贴到黑底画布上
    resized = cv2.resize(img, (new_w, new_h),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if new_w != win_w or new_h != win_h:
        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
        cv2.imshow(window_name, canvas)
    else:
        cv2.imshow(window_name, resized)


def toggle_fullscreen(window_name):
    """F 键切换全屏 / 正常窗口。"""
    cur = _fullscreen_windows.get(window_name, False)
    new_val = not cur
    try:
        if new_val:
            ok = cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            if not ok:
                _user32 = None  # 强制重建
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


# ========== 关键点索引（COCO 17点）==========
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_NOSE = 0
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

# ========== 场景避让：家具检测 ==========
# 当人体框与家具重叠时，降低风险评分（弯腰、坐下、躺床的误报抑制）
FURNITURE_CLASSES = {'bed', 'couch', 'sofa', 'chair', 'dining table'}
FURNITURE_OVERLAP_THRESHOLD = 0.3  # 人体框与家具框IoU > 0.3 时触发避让
FURNITURE_RISK_DISCOUNT = 0.2  # 风险评分乘以 0.2（即打8折→降至20%）

# 零延迟瞬时预判阈值（双帧突变触发）
INSTANT_ANGLE_VEL = 60    # 角速度 > 60°/s
INSTANT_CENTER_DROP = 0.35  # 重心下降速度 > 0.35/s
INSTANT_RATIO_VEL = 0.6

# ========== 状态机 ==========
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


# ========== 帧数据结构 ==========
class FrameData:
    def __init__(self, timestamp, angle, center_y, body_ratio, person_detected,
                 frame_idx=None, knee_angle=None, center_x=None):
        self.timestamp = timestamp
        self.angle = angle
        self.center_y = center_y
        self.body_ratio = body_ratio
        self.person_detected = person_detected
        self.frame_idx = frame_idx
        self.knee_angle = knee_angle
        self.center_x = center_x


# ========== 第一层：基准估计器（人体稳定初始化）==========
class BaselineEstimator:
    """采集初始几秒的数据，建立人体正常姿态基准
    解决：摄像头刚打开时第一帧姿态异常就报警的问题
    """
    def __init__(self, init_time=INIT_TIME, min_frames=INIT_MIN_FRAMES):
        self.init_time = init_time
        self.min_frames = min_frames
        self.start_time = None
        self._now_fn = None  # 可注入时间源（图片序列模式用模拟时间）
        self.angles = []
        self.center_ys = []
        self.body_ratios = []
        self.ready = False
        self.valid = False  # 是否真正采集到了可信的直立/非倒地基准
        self.baseline_angle = 10.0   # 默认基准
        self.baseline_center_y = 0.5
        self.baseline_body_ratio = 0.3
        self.baseline_height = 1.0   # 归一化身高基准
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
            # 初始化只采集相对直立的姿态，避免视频开头已经躺倒时把倒地姿态当成基准。
            # 角度是躯干相对垂直方向的夹角；宽高比越大越横向。
            is_upright_candidate = frame_data.angle < 45 and frame_data.body_ratio < 0.80
            if is_upright_candidate:
                self.angles.append(frame_data.angle)
                self.center_ys.append(frame_data.center_y)
                self.body_ratios.append(frame_data.body_ratio)
                if frame_data.knee_angle is not None:
                    self.knee_angles.append(frame_data.knee_angle)

        # 正常采集到足够直立样本后建立可信基准。
        if elapsed >= self.init_time and len(self.angles) >= self.min_frames:
            self._compute_baseline()
            self.ready = True
            self.valid = True
        # 如果开场一直没有直立样本，最多等待 5 秒；随后使用保守默认值，
        # 但明确标记基准无效，后续必须依靠绝对姿态/落地特征判断，不能把倒地姿态写入基准。
        elif elapsed >= max(3.0, self.init_time * 2):
            self.ready = True
            self.valid = False
            print("\n  [INIT] 未采集到足够直立姿态，启用无基准模式（绝对姿态判定）")

        if self.ready and self.valid:
            print(f"\n  [INIT] 基准建立完成 | 角度:{self.baseline_angle:.1f}° "
                  f"中心Y:{self.baseline_center_y:.2f} 宽高比:{self.baseline_body_ratio:.2f} "
                  f"(有效采样{len(self.angles)}帧，耗时{elapsed:.1f}s)")

    def _compute_baseline(self):
        """取中位数作为基准，比平均值更抗干扰"""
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


# ========== 预警报告 ==========
class WarningReport:
    """记录一次完整预警事件的上下文"""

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
        })
        self.recovered = False
        self.recovery_time = None
        self.duration = 0
        self.end_time = None

    def update(self, timestamp, angle, risk, details):
        """每帧更新"""
        self.timeline.append({
            "time": timestamp,
            "angle": angle,
            "risk": risk,
            "angle_vel": details.get("angle_velocity", 0),
            "center_y_vel": details.get("center_y_velocity", 0),
            "ratio_vel": details.get("ratio_velocity", 0),
            "persistence": details.get("persistence", 0),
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
        """生成预警原因描述"""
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

        if not reasons:
            reasons.append(f"风险评分{self.peak_risk:.0f}超过阈值")

        return "，".join(reasons)

    def to_dict(self):
        """生成完整报告"""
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


# ========== 核心指标计算 ==========

# 检测框最小高度占画面高度的比例，低于此值视为非人物体（如水杯、遥控器）
# 用相对阈值而不是固定像素，避免远距离目标（1080p 下 5~6 米处框高约 40px）被过滤
MIN_BOX_HEIGHT_RATIO = 0.03

# 关键点最低置信度：低于此值的关键点视为无效
KP_CONF_THRESHOLD = 0.15


def extract_keypoints(result, frame_h, person_index=0):
    if result.keypoints is None or result.boxes is None:
        return None, None
    if person_index < 0 or person_index >= len(result.keypoints.data) or person_index >= len(result.boxes.data):
        return None, None

    kpts = result.keypoints.data[person_index].cpu().numpy()
    box = result.boxes.data[person_index].cpu().numpy()[:4]

    # 检测框最小高度过滤（相对画面高度）
    box_h = box[3] - box[1]
    if frame_h <= 0 or box_h < frame_h * MIN_BOX_HEIGHT_RATIO:
        return None, None

    # 身体倾角依赖双肩、双髋四个点；不完整时不伪造角度参与趋势计算。
    core_kpts = [kpts[KP_LEFT_SHOULDER], kpts[KP_RIGHT_SHOULDER],
                 kpts[KP_LEFT_HIP], kpts[KP_RIGHT_HIP]]
    if any(k[2] <= KP_CONF_THRESHOLD for k in core_kpts):
        return None, None

    return kpts, box


def select_person_index(result, frame_h, previous_box=None):
    """从多人检测结果中选择目标：优先保持与上一目标的空间连续性。"""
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
        # 已锁定目标时优先连续性；首次出现时偏向清晰、较大的目标。
        score = (continuity * 3.0 + core_conf + min(area / max(1, frame_h * frame_h), 1.0) * 0.25
                 if previous_box is not None else core_conf + min(area / max(1, frame_h * frame_h), 1.0))
        candidates.append((score, idx))
    return max(candidates)[1] if candidates else None

def select_most_abnormal_person(result, frame_h):
    """多人场景：优先选姿态最异常的人；关键点丢失但框横向/靠下时也纳入候选。"""
    if result.boxes is None:
        return None
    box_count = len(result.boxes)
    if box_count == 0:
        return None

    # 可用的关键点数量可能少于框数量
    kpt_count = len(result.keypoints.data) if result.keypoints is not None else 0
    candidates = []

    for idx in range(box_count):
        box = result.boxes.data[idx].cpu().numpy()[:4]
        area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))

        kpts = None
        if idx < kpt_count:
            kpts, _ = extract_keypoints(result, frame_h, idx)

        if kpts is None:
            # 关键点丢失兜底：框横向或靠下，仍可能是倒地的人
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
    """髋部在整幅画面中的绝对归一化高度（0=画面顶部，1=画面底部）

    注意：必须用绝对高度而不是"框内相对位置"。人倒下时检测框自身会从竖长变横宽，
    框内相对位置几乎不变，无法反映重心真实的下降。
    """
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


# ========== 场景避让：家具重叠检测 ==========

def _iou(box_a, box_b):
    """计算两个bbox的IoU"""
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
    """家具检测（带缓存）：每 FURNITURE_CHECK_INTERVAL 个检测帧才跑一次 YOLO，
    其余帧复用上次的家具框，只重算 IoU。
    家具在画面中基本不动，没必要每个检测帧都做一次完整前向。
    """

    def __init__(self, model, interval=FURNITURE_CHECK_INTERVAL):
        self.model = model
        self.interval = max(1, interval)
        self.calls = 0
        self.furniture_boxes = []
        self.last_refresh_call = -self.interval
        self.last_refresh_ok = False

    def _refresh(self, frame):
        # 空检测结果也是有效缓存，不能因 boxes=[] 而每帧重复推理。
        try:
            results = self.model(frame, verbose=False, conf=0.35)
            boxes = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls.item()) if hasattr(box.cls, "item") else int(box.cls)
                    if r.names.get(cls_id) in FURNITURE_CLASSES:
                        boxes.append(box.xyxy[0].tolist())
            self.furniture_boxes = boxes
            self.last_refresh_ok = True
        except Exception as exc:
            # 推理失败时保留上次结果，但仍按间隔重试，避免逐帧报错。
            self.last_refresh_ok = False
            print(f"  [家具检测] 本次刷新失败，暂用缓存: {exc}")
        finally:
            self.last_refresh_call = self.calls

    def is_near(self, person_box, frame):
        if self.calls - self.last_refresh_call >= self.interval:
            self._refresh(frame)
        self.calls += 1
        return any(_iou(person_box, f_box) > FURNITURE_OVERLAP_THRESHOLD
                   for f_box in self.furniture_boxes)


def predict_fall_instant(curr_data, prev_data, near_furniture=False):
    """
    零延迟前置预判逻辑（基于相邻两个检测帧的变化率）
    返回: (risk_score, state_label)
    """
    if prev_data is None or not prev_data.person_detected:
        return 0, STATE_NORMAL

    # 用两个检测帧的真实时间差；跳帧检测下间隔是 FRAME_SKIP/fps 而不是 1/fps
    dt = curr_data.timestamp - prev_data.timestamp
    if dt <= 0:
        return 0, STATE_NORMAL

    if any(v is None for v in (
        curr_data.angle, prev_data.angle,
        curr_data.center_y, prev_data.center_y,
        curr_data.body_ratio, prev_data.body_ratio
    )):
        return 0, STATE_NORMAL

    angle_velocity = abs(curr_data.angle - prev_data.angle) / dt
    center_y_drop_speed = (curr_data.center_y - prev_data.center_y) / dt
    ratio_velocity = (curr_data.body_ratio - prev_data.body_ratio) / dt

    risk_score = 0
    if angle_velocity > INSTANT_ANGLE_VEL:
        risk_score += 40
    if center_y_drop_speed > INSTANT_CENTER_DROP:
        risk_score += 45
    if ratio_velocity > INSTANT_RATIO_VEL:
        risk_score += 15

    if near_furniture:
        risk_score *= FURNITURE_RISK_DISCOUNT

    risk_score = min(risk_score, 90)
    if risk_score >= RISK_EARLY_WARNING:
        return risk_score, STATE_EARLY_WARNING

    return risk_score, STATE_NORMAL


# ========== 时间序列分析 ==========

class TrendAnalyzer:
    def __init__(self, max_size=MAX_BUFFER_SIZE, max_seconds=BUFFER_SECONDS):
        self.buffer = deque(maxlen=max_size)
        self.max_seconds = max_seconds
        self._now_fn = None
        self.target_box = None
        self.risk_history = deque(maxlen=30)
        self.peak_risk_hold = 0.0
        self.peak_risk_time = 0.0

    def add(self, frame_data):
        self.buffer.append(frame_data)
        now = self._now_fn() if self._now_fn else time.time()
        while len(self.buffer) > 2 and (now - self.buffer[0].timestamp) > self.max_seconds:
            self.buffer.popleft()

    def _get_recent(self, seconds=0.5):
        now = self._now_fn() if self._now_fn else time.time()
        recent = [f for f in self.buffer if (now - f.timestamp) <= seconds]
        return recent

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
        """计算异常帧数（滑动窗口占比模式）
        3 秒窗口内异常帧占比 >= MIN_ABNORMAL_RATIO 时返回异常帧数；
        低于该占比视为抖动噪声返回 0
        避免断续抖动（如反复弯腰整理床铺）被漏判 —— 真实跌倒前兆往往就是断续的
        """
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
        """返回异常变化累计持续秒数；按时间间隔累计，不依赖固定摄像头 FPS。"""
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
            # 超长间隔通常意味着卡帧/断流，不把它算作持续异常时间。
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
        """步态不稳：窗口内角度标准差/方向翻转次数 + 髋部横向抖动。
        颤颤巍巍走路角度幅度小但反复左右晃，用方差和翻转次数捕捉。
        返回 0-100，仅作辅助异常，不直接拉高风险。
        """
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


# ========== 风险评分引擎（第二层：变化量为主）==========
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
    if not (hip_drop_risk > 0 and knee_bend_risk > 0):
        raw *= 0.3
    return min(100.0, max(0.0, raw))

def compute_risk_score(analyzer, baseline):
    """
    基于变化量的风险评分，不是看绝对值
    核心思想：坐着角度60°也正常，关键是变化速度和幅度
    """
    angle_vel, _ = analyzer.calc_angle_velocity()
    center_vel, _ = analyzer.calc_center_y_velocity()
    ratio_vel, _ = analyzer.calc_ratio_velocity()
    persistence = analyzer.calc_persistence()
    persistence_seconds = analyzer.calc_persistence_duration()
    current_angle_value = analyzer.get_current_angle()
    current_ratio_value = analyzer.get_current_ratio()
    current_angle = current_angle_value if current_angle_value is not None else 0.0
    current_ratio = current_ratio_value if current_ratio_value is not None else 0.0

    # === 角速度（权重 30%）===
    # 用变化速度而不是绝对角度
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

    # === 中心下降速度（权重 35%）===
    # 只算下降（center_y 增大），上升不计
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

    # === 横向化速度（权重 20%）===
    # 身体变宽（w/h变大）= 躺倒趋势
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

    # === 持续性（权重 15%）===
    # 连续异常帧越多，风险越高
    persistence_risk = min(
        WEIGHT_PERSISTENCE,
        (persistence_seconds / MIN_EARLY_WARNING_SECONDS) * WEIGHT_PERSISTENCE
    )

    # === 额外加分：绝对角度偏离基准太多 ===
    # 如果初始化完成了，用基准来比较（单独作为加分项，不污染持续性权重）
    angle_bonus = 0
    if baseline and baseline.ready and getattr(baseline, "valid", True):
        angle_offset = abs(current_angle - baseline.baseline_angle)
        if angle_offset > 40:
            angle_bonus = 10
        elif angle_offset > 25:
            angle_bonus = 6
    else:
        # 没有基准时，大角度也给点分但不多
        if current_angle > 60:
            angle_bonus = 3
        elif current_angle > 40:
            angle_bonus = 2

    # === 静态倒地姿态风险 ===
    # 变化量只适合捕捉“正在倒下”；人已经躺稳后速度会归零，因此必须补充绝对姿态项。
    # 使用多个姿态线索组合，避免仅凭画面位置或单一角度误报。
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

    # 角度托底放在原有逻辑之后，用 max，避免被覆盖
    if current_angle >= 45:
        absolute_posture_risk = max(absolute_posture_risk, 45)
    if current_angle >= 50 and current_center is not None and current_center >= 0.55:
        absolute_posture_risk = max(absolute_posture_risk, 55)

    # 可信基准存在时，明显偏离基准且身体横向化，也作为静态风险证据。
    if baseline and baseline.ready and getattr(baseline, "valid", True):
        angle_offset = abs(current_angle - baseline.baseline_angle)
        center_drop = (current_center - baseline.baseline_center_y) if current_center is not None else 0
        if angle_offset >= 35 and center_drop >= 0.15 and current_ratio >= 0.65:
            absolute_posture_risk = max(absolute_posture_risk, 55)

    posture_risk_raw = calculate_posture_risk(analyzer, baseline)
    posture_risk = WEIGHT_POSTURE * (posture_risk_raw / 100.0)
    gait_raw = analyzer.calc_gait_instability()
    gait_risk = WEIGHT_GAIT * (gait_raw / 100.0)
    total = (angle_vel_risk + center_vel_risk + ratio_vel_risk +
             persistence_risk + posture_risk + gait_risk + angle_bonus)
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
        "posture_risk": round(posture_risk, 1),
        "posture_risk_raw": round(posture_risk_raw, 1),
        "gait_risk": round(gait_risk, 1),
        "gait_risk_raw": round(gait_raw, 1),
        "knee_angle": round(analyzer.buffer[-1].knee_angle, 1) if analyzer.buffer and analyzer.buffer[-1].knee_angle is not None else None,
        "risk_raw": round(total, 1),
        "risk_smooth": round(smooth_risk, 1),
        "risk_peak_hold": round(analyzer.peak_risk_hold, 1),
        "total_risk": round(total, 1),
    }

    return effective_risk, details


def determine_state(risk_score, analyzer, current_state, warning_report, baseline, details, instant_prediction=False):
    """
    第三层：状态机 + 高风险双条件限制 + 落地确认
    instant_prediction: 本帧由零延迟双帧突变预判触发，可跳过"持续帧数"门槛
    """
    persistence = analyzer.calc_persistence()
    persistence_seconds = analyzer.calc_persistence_duration()
    current_angle = analyzer.get_current_angle() or 0
    now = analyzer._now_fn() if analyzer._now_fn else time.time()

    # ===== 高风险双条件检查 =====
    # 不能只靠一个指标拉爆，至少2个维度同时异常
    danger_feature_count = 0
    if details and details.get("angle_velocity_risk", 0) >= WEIGHT_ANGLE_VEL * 0.5:
        danger_feature_count += 1
    if details and details.get("center_y_velocity_risk", 0) >= WEIGHT_CENTER_VEL * 0.5:
        danger_feature_count += 1
    if details and details.get("ratio_velocity_risk", 0) >= WEIGHT_RATIO_VEL * 0.5:
        danger_feature_count += 1

    # 高风险三重条件：风险分 + 持续帧数 + 至少2个指标异常
    risk_is_high = (risk_score >= RISK_HIGH_RISK
                    and persistence_seconds >= MIN_HIGH_RISK_SECONDS
                    and danger_feature_count >= 2)

    # 每帧独立检查落地姿态，不能等风险分先达到高风险才检查；
    # 否则静止倒地因速度归零，永远没有机会进入落地确认。
    landing_pose_candidate = _check_landing_confirmed(analyzer, baseline)
    # 落地姿态不能仅凭几何比例直接锁定高风险，至少还要有异常风险分
    # 或足够强的静态姿态证据，降低蹲坐、矮凳坐姿造成的误锁。
    absolute_posture_risk = (details or {}).get("absolute_posture_risk", 0)
    landing_confirmed = bool(
        landing_pose_candidate and
        (risk_score >= RISK_ABNORMAL or absolute_posture_risk >= 45)
    )
    if details is not None:
        details["landing_pose_candidate"] = landing_pose_candidate
        details["landing_confirmed"] = landing_confirmed
        details["danger_feature_count"] = danger_feature_count

    if landing_confirmed:
        analyzer.landing_locked = True
        analyzer.landing_recovery_since = None

    if getattr(analyzer, "landing_locked", False):
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()
        recent = [f for f in analyzer.buffer if now_ts - f.timestamp <= 0.5]
        valid = [f for f in recent if f.person_detected and f.angle is not None and f.body_ratio is not None]
        upright_count = 0
        baseline_valid = bool(baseline and baseline.ready and getattr(baseline, "valid", True))
        for f in valid:
            ok = f.angle <= 35 and f.body_ratio < 0.70
            if ok and f.center_y is not None:
                if baseline_valid:
                    ok = f.center_y <= baseline.baseline_center_y + 0.15
                else:
                    ok = f.center_y < 0.68
            if ok:
                upright_count += 1
        is_upright_now = len(valid) >= 2 and upright_count > len(valid) / 2
        if is_upright_now:
            if getattr(analyzer, "landing_recovery_since", None) is None:
                analyzer.landing_recovery_since = now_ts
            elif now_ts - analyzer.landing_recovery_since >= 2.0:
                analyzer.landing_locked = False
                analyzer.landing_recovery_since = None
                return STATE_RECOVERED
        else:
            analyzer.landing_recovery_since = None
        if getattr(analyzer, "landing_locked", False):
            return STATE_HIGH_RISK

    # ===== 普通预警恢复检测（仅适用于尚未确认落地的事件） =====
    if current_state in (STATE_EARLY_WARNING, STATE_HIGH_RISK, STATE_ABNORMAL):
        if warning_report:
            angle_drop = warning_report.peak_angle - current_angle
            if angle_drop > RECOVERY_ANGLE_DELTA and current_angle < warning_report.peak_angle * 0.6:
                elapsed = now - warning_report.trigger_time
                if elapsed <= RECOVERY_SECONDS:
                    return STATE_RECOVERED
                return STATE_NORMAL

    # ===== 状态机 =====
    if landing_confirmed:
        return STATE_HIGH_RISK
    if risk_is_high:
        return STATE_HIGH_RISK

    # 提前预警：风险 >= 65 且（连续 >= 12 帧 或 双帧突变预判触发）
    if risk_score >= RISK_EARLY_WARNING and \
            (persistence_seconds >= MIN_EARLY_WARNING_SECONDS or instant_prediction):
        return STATE_EARLY_WARNING

    # 角度持续明显偏离基准：直接进异常，不依赖瞬时总分
    # 规则：绝对角度 >= 25° 直接进异常；或相对基准偏移 >= 20° 且持续 0.5 秒
    if baseline and baseline.ready and getattr(baseline, "valid", True):
        latest_angle = analyzer.get_current_angle()
        if latest_angle is not None:
            angle_offset = abs(latest_angle - baseline.baseline_angle)
            if latest_angle >= 25 or (angle_offset >= 20 and persistence_seconds >= 0.5):
                return STATE_ABNORMAL

    # 异常：风险 >= 45 且（连续 >= 10 帧 或 双帧突变预判触发）
    if risk_score >= RISK_ABNORMAL and \
            (persistence_seconds >= MIN_ABNORMAL_SECONDS or instant_prediction):
        return STATE_ABNORMAL

    # 已在预警/异常态时，不因单帧掉分直接回正常；
    # 要求连续低风险约 1 秒才回退，避免预警-正常闪回。
    if current_state in (STATE_EARLY_WARNING, STATE_HIGH_RISK, STATE_ABNORMAL):
        now_ts = analyzer._now_fn() if analyzer._now_fn else time.time()
        if getattr(analyzer, "low_risk_since", None) is None:
            analyzer.low_risk_since = now_ts
        if now_ts - analyzer.low_risk_since >= 1.0:
            analyzer.low_risk_since = None
            return STATE_NORMAL
        return current_state
    else:
        analyzer.low_risk_since = None

    return STATE_NORMAL


def _check_landing_confirmed(analyzer, baseline):
    """
    第五层：落地确认
    真正跌倒后应该保持低姿态：
    1. 髋部高度明显下降（相对于基准）
    2. 身体横向化（宽高比变大）
    3. 连续多帧保持这个状态
    """
    buffer_list = list(analyzer.buffer)
    if len(buffer_list) < 2:
        return False

    # 取最近 LANDING_HOLD_SECONDS 秒的数据，避免帧率变化影响落地判定。
    latest_time = buffer_list[-1].timestamp
    recent = [f for f in buffer_list if latest_time - f.timestamp <= LANDING_HOLD_SECONDS]
    if len(recent) < 3 or recent[-1].timestamp - recent[0].timestamp < LANDING_HOLD_SECONDS * 0.7:
        return False

    # 统计满足落地条件的帧数
    low_height_count = 0
    horizontal_count = 0

    for f in recent:
        if not f.person_detected or f.center_y is None or f.body_ratio is None:
            continue

        # 低高度判定：髋部绝对高度相对基准明显下降
        # center_y 是整幅画面的归一化高度（0=顶部, 1=底部），值越大=位置越低
        if baseline and baseline.ready and getattr(baseline, "valid", True):
            height_drop = f.center_y - baseline.baseline_center_y
            if height_drop > LANDING_HEIGHT_DROP:
                low_height_count += 1
        else:
            # 无基准时，center_y 的绝对值受摄像头俯仰角和构图影响很大。
            # 不单独用 center_y 判低高度，必须同时出现明显横向化证据。
            strict_ratio_threshold = max(1.0, LANDING_RATIO_THRESHOLD)
            if f.center_y > 0.7 and f.body_ratio > strict_ratio_threshold:
                low_height_count += 1

        # 横向化判定：有基准时允许相对宽高比变化；无基准时采用更严格阈值。
        if baseline and baseline.ready and getattr(baseline, "valid", True):
            ratio_increase = f.body_ratio - baseline.baseline_body_ratio
            if ratio_increase > 0.3 or f.body_ratio > max(1.0, LANDING_RATIO_THRESHOLD):
                horizontal_count += 1
        else:
            if f.body_ratio > max(1.0, LANDING_RATIO_THRESHOLD):
                horizontal_count += 1

    # 需要 70% 以上的帧满足条件
    valid_frames = sum(1 for f in recent if f.person_detected)
    if valid_frames < 3:
        return False

    height_ratio = low_height_count / valid_frames
    ratio_ratio = horizontal_count / valid_frames

    # 两个条件至少满足一个，且另一个也有一定迹象
    return (height_ratio >= 0.7 and ratio_ratio >= 0.4) or \
           (ratio_ratio >= 0.7 and height_ratio >= 0.4)


# ========== 后端通知 ==========

def _to_native(obj):
    """递归转换 numpy 类型为 Python 原生类型"""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_to_native(v) for v in obj]
    elif isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def send_alert_to_backend(state, risk_score, details, report=None, screenshot=None):
    """发送预警到 Node.js 后端（异步，不阻塞AI主循环）"""
    details = _to_native(details)
    _async_executor.submit(_do_send_alert, state, risk_score, details, report, screenshot)


def _do_send_alert(state, risk_score, details, report, screenshot):
    """实际执行HTTP发送（在子线程中运行）"""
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


# 状态映射：Python 内部状态 → 小程序期望的 state 字符串
STATE_MAP = {
    STATE_NORMAL: 'normal',
    STATE_ABNORMAL: 'abnormal',
    STATE_EARLY_WARNING: 'early_warning',
    STATE_HIGH_RISK: 'high_risk',
    STATE_RECOVERED: 'normal',
}

STATUS_URL = os.environ.get("STATUS_URL", "http://127.0.0.1:3000/api/camera/risk-update")

def _num(value, default=0.0):
    """把 details 里的值安全转成 float（None / 缺失 / 非法值都回落到 default）"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def send_status_to_backend(state, risk_score, details, fps=0, detect_fps=0, baseline_ready=True):
    """定期发送风险状态到后端（异步，不阻塞AI主循环）

    metrics 字段名必须与小程序 pages/monitor 的消费端保持一致：
    angularVelocity / centerVelocity / lateralVelocity / angleDeviation / posePersistence
    """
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
    """实际执行状态发送（在子线程中运行）"""
    try:
        requests.post(STATUS_URL, json=payload, timeout=3)
    except Exception:
        pass  # 静默失败，不影响主循环


# ========== 主处理循环 ==========

def process_frame(model, frame, analyzer, current_state, warning_report, baseline=None, frame_idx=None,
                   furniture=None, prev_frame_data=None):
    """处理单帧；无效姿态不进入趋势缓存，初始化样本也不进入正式趋势缓存。"""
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
    person_box = None
    result0 = results[0] if results else None

    if result0 is not None:
        person_count = len(result0.boxes) if result0.boxes is not None else 0
        if person_count >= 2:
            target_idx = select_most_abnormal_person(result0, frame_h)
        else:
            target_idx = select_person_index(
                result0, frame_h,
                previous_box=getattr(analyzer, "target_box", None)
            )
        if target_idx is not None:
            kpts, box = extract_keypoints(result0, frame_h, target_idx)
            if kpts is None and result0.boxes is not None and target_idx < len(result0.boxes):
                # 关键点不足但框仍在：用框做姿态兜底，避免倒地人直接变成“未检测到”
                box = result0.boxes.data[target_idx].cpu().numpy()[:4]
                br = calc_body_ratio(box)
                cy = (box[1] + box[3]) / 2.0 / max(1, frame_h)
                if br is not None and (br > 0.9 or cy > 0.65):
                    angle = 55.0
                    body_ratio = br
                    center_y = cy
                    knee_angle = None
                    center_x = (box[0] + box[2]) / 2.0 / max(1, frame.shape[1])
                    person_detected = True
                    person_box = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                    analyzer.target_box = person_box

            if kpts is not None:
                if abs(CAMERA_TILT_ANGLE) >= 0.01:
                    frame_cx = frame.shape[1] / 2.0
                    frame_cy = frame_h / 2.0
                    kpts = _rotate_kpts(kpts, CAMERA_TILT_ANGLE, frame_cx, frame_cy)

                angle = calc_body_angle(kpts)
                center_y = calc_center_y(kpts, box, frame_h)
                body_ratio = calc_body_ratio(box)
                knee_angle = calc_knee_angle(kpts)
                center_x = calc_center_x(kpts, box, frame.shape[1])

                # 单帧关键点跳变限幅，防止一帧乱跳导致 Risk 100 假尖峰
                prev_valid = (prev_frame_data is not None and prev_frame_data.person_detected
                              and prev_frame_data.angle is not None)
                if angle is not None and prev_valid:
                    d_ang = abs(angle - prev_frame_data.angle)
                    if d_ang > ANGLE_JUMP_MAX_DEG:
                        if angle > prev_frame_data.angle:
                            angle = prev_frame_data.angle + ANGLE_JUMP_MAX_DEG
                        else:
                            angle = prev_frame_data.angle - ANGLE_JUMP_MAX_DEG

                # 只有核心角度有效时才视为有效人体姿态，避免 angle=0 污染趋势。
                if angle is not None:
                    person_detected = True
                    person_box = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                    analyzer.target_box = person_box
                else:
                    analyzer.target_box = None
        else:
            analyzer.target_box = None

    frame_data = FrameData(timestamp, angle, center_y, body_ratio, person_detected,
                           frame_idx, knee_angle=knee_angle, center_x=center_x)

    # 初始化样本只用于建立基准，不写入正式趋势窗口。
    if baseline and not baseline.ready:
        baseline.update(frame_data)
        if baseline.ready:
            analyzer.buffer.clear()
        return STATE_NORMAL, 0, {
            "message": "初始化中" if not baseline.ready else "基准建立完成",
            "init_progress": baseline.get_progress(),
            "current_angle": round(angle, 1) if angle is not None else 0,
            "person_lost": not person_detected,
        }, results, warning_report, frame_data

    analyzer.add(frame_data)

    if not person_detected:
        if current_state in (STATE_HIGH_RISK, STATE_EARLY_WARNING):
            held_risk = max(getattr(analyzer, "last_valid_risk", RISK_ABNORMAL),
                            getattr(analyzer, "peak_risk_hold", 0))
            return current_state, held_risk, {
                "message": "人离开画面，保持告警态",
                "person_lost": True,
                "held_risk": held_risk,
                "current_angle": None,
            }, results, warning_report, frame_data
        return STATE_NORMAL, 0, {
            "message": "未检测到有效人体姿态",
            "person_lost": True,
            "current_angle": None,
        }, results, warning_report, frame_data

    near_furniture = False
    if person_box and furniture is not None:
        near_furniture = furniture.is_near(person_box, frame)

    instant_score, instant_state = predict_fall_instant(frame_data, prev_frame_data, near_furniture)
    risk_score, details = compute_risk_score(analyzer, baseline)

    # 家具避让仅用于抑制一般场景动作；强烈、同步的跌倒征兆不应被家具标签直接压低。
    strong_instant = instant_score >= RISK_HIGH_RISK
    strong_trend = risk_score >= RISK_HIGH_RISK
    # 已具备静态倒地姿态证据时，不应用家具折扣；家具只能抑制普通坐卧/弯腰趋势。
    static_fall_evidence = details.get("absolute_posture_risk", 0) >= 45
    landing_evidence = _check_landing_confirmed(analyzer, baseline)
    if near_furniture and not (strong_instant or strong_trend or static_fall_evidence or landing_evidence):
        risk_score *= FURNITURE_RISK_DISCOUNT
        details["furniture_discount"] = FURNITURE_RISK_DISCOUNT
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

    if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and prev_state not in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
        warning_report = WarningReport(state, timestamp, risk_score, details)
    elif state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
        warning_report.update(timestamp, angle, risk_score, details)
    elif state == STATE_RECOVERED and warning_report:
        warning_report.mark_recovered(timestamp)
    elif state == STATE_NORMAL and warning_report and prev_state != STATE_NORMAL:
        warning_report.mark_ended(timestamp)

    # 页面/后端读取的 total_risk 必须与最终 risk_score 一致
    # （包括家具折扣、即时预判和 landing_locked 强制抬分之后）。
    analyzer.last_valid_risk = risk_score
    details["total_risk"] = round(float(risk_score), 1)

    return state, risk_score, details, results, warning_report, frame_data


class HttpFrameSource:
    """从后端 HTTP 接口拉取 JPEG 帧（与小程序看到的画面完全一致）"""
    def __init__(self, base_url, poll_interval=0.15):
        self.url = base_url.rstrip('/') + '/api/camera/latest-frame'
        self.poll_interval = poll_interval  # 拉帧间隔，按后端实际推流帧率调整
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
            frame = cv2.imdecode(
                np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                self._fail_count += 1
                if self._fail_count > 5:
                    self._opened = False
                return False, None
            self._fail_count = 0
            self._opened = True
            if self.poll_interval > 0:
                time.sleep(self.poll_interval)  # 对齐后端推流帧率，避免空转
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
    parser.add_argument("--url", type=str, help="RTSP/HTTP 流地址")
    parser.add_argument("--path", type=str, help="视频文件路径")
    parser.add_argument("--dir", type=str, help="图片序列目录（images模式）")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号")
    parser.add_argument("--show", action="store_true", help="显示实时画面")
    parser.add_argument("--no-notify", action="store_true", help="不发送后端通知")
    parser.add_argument("--fps", type=float, default=30, help="模拟帧率（images模式）")
    args = parser.parse_args()

    print(f"加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("模型加载完成")

    # 加载 YOLO11n 检测模型（用于家具避让场景识别）
    det_model = YOLO("yolo11n.pt")
    print("检测模型(yolo11n)加载完成 — 用于家具避让")
    # 家具检测带缓存，每 FURNITURE_CHECK_INTERVAL 个检测帧才真正跑一次模型
    furniture = FurnitureDetector(det_model)

    # ====== 测试推送模式 ======
    if args.source == "test-notify":
        import time as _time
        print(f"\n{'='*60}")
        print("测试推送: 发送假预警到后端验证全链路")
        print(f"后端地址: {BACKEND_URL}")
        print(f"{'='*60}\n")

        # 1. 发送 EARLY_WARNING
        payload1 = {
            "device": "camera-ai",
            "type": "early_warning",
            "state": "EARLY_WARNING",
            "level": "medium",
            "risk_score": 55.3,
            "message": "⚠️ 异常失衡预警（测试）",
            "details": {
                "angle_velocity": 75.2,
                "center_y_velocity": 0.08,
                "ratio_velocity": 0.12,
                "persistence": 6,
                "current_angle": 35.0,
            },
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

        # 2. 发送 HIGH_RISK
        payload2 = {
            "device": "camera-ai",
            "type": "early_warning",
            "state": "HIGH_RISK",
            "level": "high",
            "risk_score": 78.5,
            "message": "🚨 高风险倾倒预警（测试）",
            "details": {
                "angle_velocity": 105.0,
                "center_y_velocity": 0.15,
                "ratio_velocity": 0.25,
                "persistence": 12,
                "current_angle": 62.0,
            },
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

        # 3. 发送 RECOVERED
        payload3 = {
            "device": "camera-ai",
            "type": "warning_cancelled",
            "state": "RECOVERED",
            "level": "low",
            "risk_score": 0,
            "message": "✅ 预警已取消（测试）",
            "reason": "角度回落，判定为正常动作（如弯腰）",
            "original_state": "HIGH_RISK",
            "duration": 3.0,
            "peak_angle": 62.0,
            "timestamp": datetime.now().isoformat(),
        }
        print("\n[3/3] 发送 RECOVERED（取消预警）...")
        try:
            resp = requests.post(BACKEND_URL, json=payload3, timeout=5)
            print(f"  后端响应: {resp.status_code} {resp.text[:100]}")
        except Exception as e:
            print(f"  ❌ 发送失败: {e}")

        print(f"\n{'='*60}")
        print("测试完成！检查：")
        print("  1. 小程序是否弹出了 ⚠️异常失衡预警 弹窗")
        print("  2. 3秒后是否弹出了 🚨高风险倾倒预警 弹窗")
        print("  3. 再3秒后预警是否取消")
        print("  4. 告警页是否新增了2条记录")
        print(f"{'='*60}")
        return

    # ====== 图片序列模式 ======
    if args.source == "images":
        if not args.dir:
            print("请提供图片目录: --dir D:\\elderly-ai\\data\\images\\fall\\fall-01-cam0-rgb")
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
        baseline._now_fn = lambda: sim_time  # baseline 也用模拟时间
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

            # 初始化阶段显示进度
            if not baseline.ready:
                progress = baseline.get_progress()
                if i % 10 == 0:
                    print(f"  [初始化] {progress*100:.0f}% | 当前角度: {details.get('current_angle', 0):.1f}°")

            sim_time += frame_interval

            # 状态变化时高亮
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

            # 输出每帧
            angle = details.get("current_angle", 0) if "current_angle" in details else 0
            marker = "→" if state_changed else " "
            print(f"{i+1:4d} {angle:6.1f} {risk_score:6.1f} {details.get('angle_velocity',0):8.1f} {details.get('center_y_velocity',0):8.3f} {details.get('ratio_velocity',0):8.3f} {details.get('persistence',0):4d} {marker} {STATE_LABELS[state]}")

            # 显示画面
            if args.show:
                annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
                if show_debug:
                    state_color = (0, 0, 255) if state not in (STATE_NORMAL, STATE_RECOVERED) else (0, 255, 0)
                    cv2.putText(annotated,
                                f"{STATE_LABELS[state]} | Risk:{risk_score:.0f} | Angle:{angle:.0f} | Frame:{i+1}/{len(images)}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)
                    draw_legend(annotated)

                if paused:
                    h_, w_ = annotated.shape[:2]
                    cv2.putText(annotated, "PAUSED (Space to resume, Q to quit)",
                                (w_ // 2 - 220, h_ // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

                # ========== 假按钮（鼠标交互）==========
                buttons = build_buttons(annotated.shape[1], annotated.shape[0], paused, show_debug)
                clicked = draw_buttons(annotated, buttons)

                # 第一次显示前创建可拉伸窗口
                create_resizable_window(window_name)
                imshow_fit(window_name, annotated)
                ensure_mouse_callback(window_name)

                # 处理本帧按钮点击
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
                    # 暂停时继续刷新画面（按钮 hover 仍能交互）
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

        # 如果最后还有未关闭的预警
        if warning_report:
            warning_report.mark_ended(sim_time)
            all_reports.append(warning_report)

        # 生成报告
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

    # ====== 视频/摄像头模式 ======

    if args.source == "webcam":
        cap = cv2.VideoCapture(args.camera)
        print(f"打开摄像头 #{args.camera}")
    elif args.source in ("rtsp", "http"):
        if not args.url:
            print(f"请提供 {'RTSP' if args.source == 'rtsp' else 'HTTP'} 地址: --url ...")
            return
        # 使用 FFmpeg + TCP 传输，更稳定，减少超时断开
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
        # 等待 MediaMTX 流就绪（后端推流可能还没启动）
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
    baseline = BaselineEstimator()  # 第一层：基准估计器
    current_state = STATE_NORMAL
    warning_report = None
    fps_counter = 0
    fps_timer = time.time()
    fps = 0
    detect_fps = 0
    detect_counter = 0
    frame_idx = 0
    prev_frame_data = None

    # ===== 事件级冷却（全局唯一时间戳，不分状态） =====
    # 同一场跌倒事件只发一次通知，避免预警风暴
    last_event_alert_time = 0
    last_event_state = None   # 上一次通知的状态（用于升级判断）
    pending_alert_time = 0   # 待发预警的触发时间戳，>0 表示有提前预警待发
    person_lost_time = 0    # 新增：人离开画面的时间戳，用于保持态超时关闭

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
        """将帧压缩为 base64 jpg 字符串"""
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / w
            new_w, new_h = max_width, int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        import base64
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('utf-8')

    def should_send_alert(state, now):
        """判断是否应该发送告警（事件级去重 + 升级补发 + 二次跌倒重入）
        返回: (should_send, is_upgrade)
          - should_send: 是否发送
          - is_upgrade: 是否为升级告警（高风险补发）
        """
        nonlocal last_event_alert_time, last_event_state

        # 不在预警状态，不发
        if state not in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
            return False, False

        elapsed = now - last_event_alert_time

        # 冷却期外 → 新事件，发
        if elapsed >= EVENT_COOLDOWN:
            return True, False

        # 冷却期内，但从 EARLY_WARNING 升级到 HIGH_RISK → 补发高风险
        if last_event_state == STATE_EARLY_WARNING and state == STATE_HIGH_RISK:
            return True, True

        # 冷却期内，同级别或降级 → 不发
        # （HIGH_RISK 持续期间的定期复报由主循环的 HIGH_RISK_REPEAT_SECONDS 单独处理）
        return False, False

    try:
        last_results = None
        last_details = {"current_angle": 0}
        last_state = STATE_NORMAL
        last_risk = 0
        reconnect_count = 0
        last_status_time = 0  # 上次发送状态到后端的时间
        paused = False       # 空格暂停状态
        show_debug = SHOW_DEBUG_UI  # 运行时可切换的调试UI开关（拷自模块级配置）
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
                    # 重连后重置基准，避免因画面变化导致误判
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

            # ===== 跳帧检测：每隔 FRAME_SKIP 帧才跑一次 YOLO =====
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

                # 新增：人离开画面保持态超时检查（30秒后强制关闭告警）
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

                # 状态变化处理
                if state != current_state:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 状态变化: {STATE_LABELS[current_state]} → {STATE_LABELS[state]}")

                    now = time.time()

                    # 预警触发（事件级冷却 + 升级补发）
                    if state in (STATE_EARLY_WARNING, STATE_HIGH_RISK) and warning_report:
                        should_send, is_upgrade = should_send_alert(state, now)

                        if should_send:
                            if state == STATE_EARLY_WARNING and not is_upgrade:
                                # 延迟发送提前预警，等待是否升级为高风险
                                pending_alert_time = now
                                print(f"  原因: {warning_report.generate_reason()}")
                                print(f"  ⏳ 预警待发: 等待 {PENDING_ALERT_SECONDS}s 确认是否升级为高风险...")
                            else:
                                # 高风险直接发送，取消待发预警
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

                    # 误报恢复
                    elif state == STATE_RECOVERED and warning_report:
                        print(f"  ✅ 误报恢复 | 峰值角度:{warning_report.peak_angle:.0f}° | 持续:{warning_report.duration:.1f}s")
                        pending_alert_time = 0
                        if not args.no_notify:
                            send_alert_to_backend(STATE_RECOVERED, 0, {}, warning_report)
                        warning_report = None
                        # 事件结束，重置冷却，保证短时间内二次跌倒能正常报警
                        last_event_alert_time = 0
                        last_event_state = None

                    elif state == STATE_NORMAL:
                        if pending_alert_time > 0:
                            print(f"  ❌ 待发预警取消（状态变为 {STATE_LABELS[state]}）")
                            pending_alert_time = 0

                        # 超过 RECOVERY_SECONDS 直接回到 NORMAL 时，determine_state 不会给出 RECOVERED，
                        # 这里补发一次取消通知，否则后端/小程序的预警状态会一直挂着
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

                # 高风险持续复报（不受"状态是否变化"限制，否则人一直躺地上时只报一次）
                if state == STATE_HIGH_RISK and warning_report and last_event_state == STATE_HIGH_RISK:
                    now = time.time()
                    if last_event_alert_time > 0 and now - last_event_alert_time >= HIGH_RISK_REPEAT_SECONDS:
                        print(f"  🔁 高风险持续，{HIGH_RISK_REPEAT_SECONDS}s 到期复报")
                        if not args.no_notify:
                            screenshot = frame_to_base64(frame) if SCREENSHOT_ON_FALL else None
                            send_alert_to_backend(STATE_HIGH_RISK, risk_score, details, warning_report, screenshot)
                        last_event_alert_time = now

                # 待发预警检查（每次检测帧都检查，不限状态变化）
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
                # 跳帧时不检测，状态保持不变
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

                # 每 3 秒发送状态到后端，让小程序知道 AI 在线
                if now - last_status_time >= 3.0:
                    send_status_to_backend(state, risk_score, details, fps, detect_fps, baseline.ready)
                    last_status_time = now

            if args.show:
                if results is not None:
                    annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
                else:
                    annotated = frame.copy()

                # ========== 调试 UI 总开关 ==========
                if show_debug:
                    y_offset = 20

                    def draw_txt(text, color):
                        nonlocal y_offset
                        cv2.putText(annotated, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                        y_offset += 18

                    # 状态、总分、身体角度
                    state_color = (0, 0, 255) if state not in (STATE_NORMAL, STATE_RECOVERED) else (0, 255, 0)
                    raw = details.get('risk_raw', risk_score)
                    peak = details.get('risk_peak_hold', risk_score)
                    smooth = details.get('risk_smooth', risk_score)
                    draw_txt(
                        f"{STATE_LABELS[state]} Risk:{risk_score:.0f} (raw:{raw:.0f} peak:{peak:.0f} smooth:{smooth:.0f}) Angle:{details.get('current_angle', 0):.0f}",
                        state_color
                        )
                    
                    draw_txt(f"Baseline:{details.get('baseline_angle', 0):.1f} Persist:{details.get('persistence_seconds', 0):.2f}s", (200, 200, 200))

                    # 各项速度指标
                    draw_txt(f"角速度:{details.get('angle_velocity', 0):.0f} °/s", (255, 255, 0))
                    draw_txt(f"下降:{details.get('center_y_velocity', 0):.3f}", (255, 255, 0))
                    draw_txt(f"横向化:{details.get('ratio_velocity', 0):.3f}", (255, 255, 0))
                    draw_txt(f"异常帧:{details.get('persistence', 0)}", (255, 255, 0))

                    # 家具避让标记
                    near_furn = details.get("near_furniture", False)
                    if near_furn:
                        draw_txt("家具避让生效", (0, 165, 255))

                    # 落地确认标记
                    land_ok = details.get("landing_confirmed", False)
                    if land_ok:
                        draw_txt("落地确认", (0, 0, 255))

                    # 预警原因，如果存在预警报告
                    if warning_report is not None and state in (STATE_EARLY_WARNING, STATE_HIGH_RISK):
                        reason = warning_report.generate_reason()
                        max_len = 55
                        for i in range(0, len(reason), max_len):
                            draw_txt(reason[i:i + max_len], (0, 0, 255))

                    draw_txt(f"FPS:{fps}/{detect_fps}", (200, 200, 200))

                    # 右上角图例说明
                    draw_legend(annotated)

                # 暂停水印（调试/演示两种模式下都显示，避免用户以为程序卡死）
                if paused:
                    h_, w_ = annotated.shape[:2]
                    cv2.putText(annotated, "PAUSED (Space/Resume button, Q/Quit button)",
                                (w_ // 2 - 260, h_ // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2)

                # ========== 假按钮（鼠标交互）==========
                buttons = build_buttons(annotated.shape[1], annotated.shape[0], paused, show_debug)
                clicked = draw_buttons(annotated, buttons)

                # 每帧确保窗口存在 + 鼠标回调已绑定
                create_resizable_window(window_name)
                imshow_fit(window_name, annotated)
                ensure_mouse_callback(window_name)

                # 处理本帧按钮点击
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

                # ========== 按键处理 ==========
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

                # 暂停时只处理键盘/按钮输入，跳过后续检测帧处理
                if paused:
                    while True:
                        # 暂停帧：重绘上一帧 annotated + 按钮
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
        # 等待队列里的状态/告警通知发完，避免退出时丢失最后一条告警
        _async_executor.shutdown(wait=True)
        print("\n系统已停止")


if __name__ == "__main__":
    main()
