import os, uuid, json, tempfile, subprocess
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string
import cv2
import imageio_ffmpeg
from ultralytics import YOLO

from fall_prediction import (
    TrendAnalyzer, BaselineEstimator, FurnitureDetector,
    process_frame, STATE_LABELS, STATE_NORMAL,
    STATE_EARLY_WARNING, STATE_HIGH_RISK, STATE_RECOVERED,
    MIN_ABNORMAL_SECONDS, MIN_EARLY_WARNING_SECONDS, MIN_HIGH_RISK_SECONDS,
    _to_native,
)

app = Flask(__name__)
UPLOAD_DIR = Path("uploads"); UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = Path("results/web"); RESULT_DIR.mkdir(parents=True, exist_ok=True)

pose_model = YOLO("yolo11n-pose.pt")
det_model = YOLO("yolo11n.pt")
furniture = FurnitureDetector(det_model)


def analyze_video(video_path, fps=30):
    cap = cv2.VideoCapture(str(video_path))
    analyzer = TrendAnalyzer()
    baseline = BaselineEstimator()
    state = STATE_NORMAL
    report = None
    prev = None
    frames_log = []
    knee_debug_frames = []
    i = 0

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = fps

    # 离线视频必须使用视频时间，而不是模型推理所消耗的真实时间。
    # process_frame、TrendAnalyzer、BaselineEstimator 均通过这两个时间源取时间。
    sim_time = 0.0
    frame_interval = 1.0 / float(src_fps)
    analyzer._now_fn = lambda: sim_time
    baseline._now_fn = lambda: sim_time

    tmp_avi = RESULT_DIR / f"{uuid.uuid4().hex}_tmp.avi"
    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = RESULT_DIR / out_name
    writer = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        i += 1
        # 先推进到当前帧对应的视频时间，再交给算法处理。
        # 第一帧时间为 1/FPS，后续帧间隔严格等于视频帧间隔。
        sim_time += frame_interval
        state, risk, details, results, report, fd = process_frame(
            pose_model, frame, analyzer, state, report, baseline,
            frame_idx=i, furniture=furniture, prev_frame_data=prev
        )
        prev = fd

        # 仅记录视频第15秒前后1秒的膝关节诊断数据
        if 14.5 <= sim_time <= 15.5:
            knee_debug_frames.append({
                "frame": i,
                "time_sec": round(sim_time, 3),
                "person_detected": bool(fd.person_detected),
                "keypoint_debug": details.get("keypoint_debug"),
                "left_knee_angle": details.get("left_knee_angle"),
                "right_knee_angle": details.get("right_knee_angle"),
                "combined_knee_angle": details.get("knee_angle")
            })
            
        annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
        state_color = (0, 0, 255) if state not in (STATE_NORMAL, STATE_RECOVERED) else (0, 255, 0)
        angle_txt = f"{details.get('current_angle', 0):.0f}" if not details.get("person_lost") else "N/A"
        cv2.putText(annotated,
                    f"{STATE_LABELS.get(state, state)} | Risk:{risk:.0f} | Angle:{angle_txt}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

        if writer is None:
            h, w = annotated.shape[:2]
            writer = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*'MJPG'), src_fps, (w, h))
        writer.write(annotated)

        frames_log.append({
            "frame": i,
            "state": STATE_LABELS.get(state, state),
            "risk": round(float(risk), 1),
            "risk_raw": details.get("risk_raw"),
            "risk_smooth": details.get("risk_smooth"),
            "risk_peak_hold": details.get("risk_peak_hold"),
            "angle": details.get("current_angle", 0),
            "angle_vel": details.get("angle_velocity", 0),
            "center_vel": details.get("center_y_velocity", 0),
            "ratio_vel": details.get("ratio_velocity", 0),

            # 瞬时预测原始速度
            "instant_angle_velocity": details.get("instant_angle_velocity", 0),
            "instant_center_y_drop_speed": details.get("instant_center_y_drop_speed", 0),
            "instant_ratio_velocity": details.get("instant_ratio_velocity", 0),

            "persistence": details.get("persistence", 0),
            "person_detected": details.get("person_lost") is False,
            "knee_angle": details.get("knee_angle"),
            "left_knee_angle": details.get("left_knee_angle"),
            "right_knee_angle": details.get("right_knee_angle"),
            "posture_risk": details.get("posture_risk"),
            "posture_risk_raw": details.get("posture_risk_raw"),
            "absolute_posture_risk": details.get("absolute_posture_risk"),
            "current_center_y": details.get("current_center_y"),
            "baseline_valid": details.get("baseline_valid"),
            "gait_risk": details.get("gait_risk"),
            "gait_risk_raw": details.get("gait_risk_raw"),
            "person_lost": details.get("person_lost", False),
            "is_sit_or_bend": details.get("is_sit_or_bend"),
            "has_seat_furniture": details.get("has_seat_furniture"),
            "normal_sit_pose": details.get("normal_sit_pose"),
            "current_ratio": details.get("current_ratio"),
            "current_angle": details.get("current_angle"),
            "normal_sit_lie_posture": details.get("normal_sit_lie_posture"),
            "slow_trend_total": details.get("slow_trend_total"),
            "landing_confirmed": details.get("landing_confirmed"),
            "danger_feature_count": details.get("danger_feature_count"),
            "furniture_discount_applied": details.get("furniture_discount_applied"),
            "furniture_safe_ratio": details.get("furniture_safe_ratio"),
            "slow_early_triggered": details.get("slow_early_triggered"),
            "fast_early_triggered": details.get("fast_early_triggered"),
            "hip_drop_trend": details.get("hip_drop_trend"),
            "knee_bend_trend": details.get("knee_bend_trend"),
            "furniture_categories": details.get("furniture_categories"),
        })


    cap.release()
    if writer is not None:
        writer.release()

    # 用 FFmpeg 把临时 AVI 转成浏览器能播的 H.264 MP4
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(tmp_avi),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_avi.unlink(missing_ok=True)

    summary = {
        "total_frames": i,
        "warnings": [f for f in frames_log if f["state"] in ("提前预警", "高风险")],
        "max_risk": max((f["risk"] for f in frames_log), default=0),
        "states_seen": sorted(set(f["state"] for f in frames_log)),
    }
    # 单独保存第15秒附近的膝关节诊断数据
    debug_name = f"knee_debug_{uuid.uuid4().hex}.json"
    debug_path = RESULT_DIR / debug_name

    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(
            _to_native(knee_debug_frames),
            f,
            ensure_ascii=False,
            indent=2
        )

    return {
        "frames": frames_log,
        "summary": summary,
        "video_url": f"/results/{out_name}",
        "knee_debug_url": f"/results/{debug_name}"
    }


def analyze_image(img_path):
    frame = cv2.imread(str(img_path))
    analyzer = TrendAnalyzer()
    baseline = BaselineEstimator()
    state, risk, details, results, report, fd = process_frame(
        pose_model, frame, analyzer, STATE_NORMAL, None, baseline,
        frame_idx=1, furniture=furniture, prev_frame_data=None
    )
    annotated = results[0].plot(conf=False, labels=False) if results else frame.copy()
    out_name = f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(RESULT_DIR / out_name), annotated)
    return {
        "state": STATE_LABELS.get(state, state),
        "risk": round(float(risk), 1),
        "details": details,
        "annotated_url": f"/results/{out_name}",
    }


PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>跌倒预测分析</title></head>
<body>
<h2>上传视频或图片，跑跌倒预测算法</h2>
<form id="f">
  <input type="file" name="file" accept="video/*,image/*" required>
  <button type="submit">上传并分析</button>
</form>
<p id="summary">等待上传...</p>
<p>
  <a id="debugLink" style="display:none;" download>
    下载15秒膝关节诊断数据
  </a>
</p>
<img id="img" style="max-width:100%;display:none;margin-top:10px;">
<video id="v" controls style="max-width:100%;display:none;margin-top:10px;"></video>
<pre id="out" style="max-height:300px;overflow:auto;font-size:12px;"></pre>
<script>
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  document.getElementById('summary').textContent = '分析中...';
  document.getElementById('v').style.display = 'none';
  document.getElementById('img').style.display = 'none';
  const r = await fetch('/analyze', {method:'POST', body:fd});
  const j = await r.json();
  if (j.knee_debug_url) {
    const link = document.getElementById('debugLink');
    link.href = j.knee_debug_url;
    link.style.display = 'inline';
  }
  if (j.video_url) {
    const v = document.getElementById('v');
    v.src = j.video_url;
    v.style.display = 'block';
  }
  if (j.annotated_url) {
    const img = document.getElementById('img');
    img.src = j.annotated_url;
    img.style.display = 'block';
  }
  if (j.summary) {
    document.getElementById('summary').textContent =
      `总帧数 ${j.summary.total_frames}，最高风险 ${j.summary.max_risk}，` +
      `预警帧 ${j.summary.warnings.length}，出现状态：${j.summary.states_seen.join('、')}`;
  } else if (j.state) {
    document.getElementById('summary').textContent = `状态 ${j.state}，风险 ${j.risk}`;
  } else {
    document.getElementById('summary').textContent = '分析完成';
  }
  document.getElementById('out').textContent = JSON.stringify(j, null, 2);
};
</script>
</body></html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "no file"}), 400
    ext = Path(f.filename).suffix.lower()
    tmp = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    f.save(tmp)
    try:
        if ext in (".jpg", ".jpeg", ".png", ".bmp"):
            result = analyze_image(tmp)
        elif ext in (".mp4", ".avi", ".mov", ".mkv"):
            result = analyze_video(tmp)
        else:
            return jsonify({"error": "unsupported type"}), 400
        return jsonify(_to_native(result))
    finally:
        tmp.unlink(missing_ok=True)


@app.route("/results/<path:name>")
def results(name):
    return send_from_directory(RESULT_DIR, name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
