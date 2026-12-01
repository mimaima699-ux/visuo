"""Read-only GEN3 tactile dashboard served on the local loopback interface."""

from __future__ import annotations

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from statistics import median
import threading
import time
import webbrowser

from .paxini_gen3_contacts import (
    DEFAULT_MODULE_INDICES,
    Gen3ContactDetector,
)
from .paxini_gen3_high_speed import (
    FINGER_MODULE_COUNT,
    FINGER_MODULE_WINDOW_BYTES,
    Gen3HighSpeedBoard,
    REG_RESULTANT_FORCE_BASE,
    RESULTANT_FORCE_BYTES,
    decode_resultant_force,
)


LIVE_ON_THRESHOLD_N = 0.1
LIVE_OFF_THRESHOLD_N = 0.0
BASELINE_FRAMES = 5
RESULTANT_LABELS = ("合力 Fx", "合力 Fy", "合力 Fz", "测点 Fz 和")
AXIS_LABELS = ("Fx", "Fy", "Fz")


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PX-6AX GEN3 触觉实时监视</title>
<style>
  :root { color-scheme: dark; font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: #101723; color: #e7eef8; }
  * { box-sizing: border-box; }
  body { max-width: 1320px; margin: 0 auto; padding: 28px 22px 48px; }
  h1 { margin: 0 0 7px; font-size: 1.75rem; letter-spacing: .01em; }
  h2 { font-size: 1.15rem; margin: 0; }
  p { color: #aebbd0; line-height: 1.55; }
  header { display: flex; justify-content: space-between; gap: 20px; align-items: flex-start; flex-wrap: wrap; }
  #status { border-radius: 999px; background: #2b3646; padding: 8px 14px; max-width: 100%;
    overflow-wrap: anywhere; font-size: .92rem; }
  #status.live { background: #153c32; color: #9be7bf; }
  #status.error { background: #512a30; color: #ffc2c7; }
  .notice { margin: 18px 0; padding: 12px 15px; border-left: 3px solid #e6ae65;
    background: #292734; color: #f5dbad; border-radius: 5px; }
  #zero { background: #3a495c; color: #e7eef8; border: 1px solid #61748e;
    border-radius: 6px; padding: 6px 10px; margin: 8px 8px 0 0; cursor: pointer; }
  #zero:disabled { opacity: .5; cursor: default; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 18px; }
  .card, .panel { background: #1a2433; border: 1px solid #304155; border-radius: 14px;
    box-shadow: 0 12px 30px #080d1733; padding: 20px; }
  .card-header { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .subtitle { color: #9daec5; margin-top: 4px; font-size: .87rem; }
  .contact { border: 1px solid #58687c; color: #bac6d6; padding: 6px 11px;
    border-radius: 999px; white-space: nowrap; font-size: .9rem; }
  .contact.on { border-color: #48bf86; background: #194133; color: #9af2be; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(86px, 1fr)); gap: 8px; margin: 16px 0 8px; }
  .metric { background: #111a27; border-radius: 9px; padding: 12px 8px; text-align: center; min-width: 0; }
  .metric small { display: block; color: #98aac1; margin-bottom: 6px; }
  .metric strong { font-variant-numeric: tabular-nums; font-size: 1.12rem; }
  .metric em { font-size: .73rem; font-style: normal; color: #9daec5; margin-left: 3px; }
  .section-label { font-size: .9rem; color: #c9d5e5; margin: 0 0 8px; }
  canvas { width: 100%; display: block; }
  .heatmap { height: 220px; border: 1px solid #33445a; background: #101723; border-radius: 6px; }
  .hint { font-size: .82rem; margin: 8px 0 0; }
  .signal-source { min-height: 1.3em; margin-bottom: 14px; }
  .last-contact { min-height: 1.3em; }
  .panel { margin-top: 18px; }
  #chart { height: 440px; }
  .heat-scale { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px;
    margin-top: 10px; color: #b4c1d2; font-size: .82rem; }
  .heat-swatch { display: inline-block; width: 11px; height: 11px;
    border: 1px solid #65768b; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }
  .legend { display: flex; gap: 22px; flex-wrap: wrap; margin-top: 10px; color: #b4c1d2; font-size: .88rem; }
  .key { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 6px; }
  footer { color: #879ab2; margin-top: 18px; font-size: .85rem; }
  @media (max-width: 600px) { body { padding: 18px 12px; } .metrics { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
<header>
  <div><h1>PX-6AX GEN3 实时触觉监视</h1>
    <p>本地只读采样 · 浏览器显示缓存数据 · 合力和测点数据来自不同寄存器读取时刻</p></div>
  <div id="status">正在连接采样程序...</div>
</header>
<div class="notice">
  <div id="threshold-notice">正在读取接触阈值……</div>
  <button id="zero" type="button" disabled>设为空载零点</button>
  <span id="zero-status" aria-live="polite">保持两块触面空载后设置。</span>
</div>
<main id="cards" class="cards"></main>
<section class="panel"><h2>相对零点的最大力变化（N）</h2>
  <canvas id="chart" aria-label="各模块最大力变化近期曲线"></canvas>
  <div id="legend" class="legend"></div>
</section>
<footer>热图按测点编号顺序排列，每行最多 15 个。格子位置不代表传感器实际物理位置。</footer>
<script>
const colors = ["#5dd0f2", "#f4b56a", "#ad8ff3", "#65d79f"];
const heatColors = ["#17283d", "#36c9ff", "#ffb648", "#ff697d"];
const heatLabels = ["0", "0.1", "0.2", "≥ 0.3 N"];
let currentIds = [];
const statusEl = document.getElementById("status");
const cardsEl = document.getElementById("cards");
const legendEl = document.getElementById("legend");
const zeroButton = document.getElementById("zero");
const zeroStatus = document.getElementById("zero-status");
let zeroBusy = false;
let zeroError = "";

function canvasSize(canvas) {
  const bounds = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(bounds.width * ratio));
  canvas.height = Math.max(1, Math.round(bounds.height * ratio));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return [ctx, bounds.width, bounds.height];
}

function setStatus(kind, message) {
  statusEl.className = kind;
  statusEl.textContent = message;
}

function makeCards(ids) {
  currentIds = ids.slice();
  cardsEl.replaceChildren();
  legendEl.replaceChildren();
  ids.forEach((id, order) => {
    const card = document.createElement("article");
    card.className = "card";
    card.dataset.module = id;
    card.innerHTML = `<div class="card-header"><div><h2 class="title"></h2><div class="subtitle">合力 Fx / Fy / Fz 与测点 Fz 总和</div></div><span class="contact">等待数据</span></div>
      <div class="metrics"><div class="metric"><small>合力 Fx</small><strong data-key="fx">--</strong><em>N</em></div>
      <div class="metric"><small>合力 Fy</small><strong data-key="fy">--</strong><em>N</em></div>
      <div class="metric"><small>合力 Fz</small><strong data-key="fz">--</strong><em>N</em></div>
      <div class="metric"><small>测点 Fz 和</small><strong data-key="sum">--</strong><em>N</em></div>
      <div class="metric"><small>最大变化</small><strong data-key="change">--</strong><em>N</em></div></div>
      <p class="hint signal-source"></p>
      <p class="hint last-contact"></p>
      <div class="section-label">各测点的最大力变化（编号顺序，非物理布局）</div>
      <canvas class="heatmap" aria-label="各测点与空载零点的最大力差"></canvas>
      <div class="heat-scale"></div>
      <p class="hint point-count"></p>`;
    const scale = card.querySelector(".heat-scale");
    heatColors.forEach((color, index) => {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.className = "heat-swatch";
      swatch.style.background = color;
      item.append(swatch, document.createTextNode(heatLabels[index]));
      scale.append(item);
    });
    card.querySelector(".title").textContent = `模块 ${id}`;
    cardsEl.append(card);
    const legend = document.createElement("span");
    const key = document.createElement("i");
    key.className = "key";
    key.style.background = colors[order % colors.length];
    legend.append(key, document.createTextNode(`模块 ${id}`));
    legendEl.append(legend);
  });
}

function drawHeatmap(canvas, values) {
  const [ctx, width, height] = canvasSize(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!values || !values.length) return;
  const cols = Math.min(15, values.length);
  const rows = Math.ceil(values.length / cols);
  const gap = 2;
  const cellW = (width - gap * (cols + 1)) / cols;
  const cellH = (height - gap * (rows + 1)) / rows;
  values.forEach((value, index) => {
    const level = Math.min(heatColors.length - 1, Math.round(value * 10));
    ctx.fillStyle = heatColors[level];
    ctx.fillRect(gap + (index % cols) * (cellW + gap),
      gap + Math.floor(index / cols) * (cellH + gap), cellW, cellH);
  });
}

function drawChart(history, ids) {
  const [ctx, width, height] = canvasSize(document.getElementById("chart"));
  ctx.clearRect(0, 0, width, height);
  const left = 57, top = 18, right = 14, bottom = 30;
  const plotW = Math.max(1, width - left - right), plotH = Math.max(1, height - top - bottom);
  let peak = 0.2;
  for (const row of history) for (const id of ids) peak = Math.max(peak, row.changes_n[String(id)] || 0);
  // Aim for about ten readable intervals and use familiar decimal tick sizes.
  const targetStep = Math.max(0.02, peak / 12);
  const magnitude = 10 ** Math.floor(Math.log10(targetStep));
  const multiplier = [1, 2, 5, 10].find(value => value * magnitude >= targetStep - 1e-9);
  const step = multiplier * magnitude;
  const intervals = Math.ceil(peak / step - 1e-9);
  const max = intervals * step;
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  ctx.font = "12px system-ui";
  ctx.strokeStyle = "#34465b";
  ctx.fillStyle = "#9cadc3";
  ctx.lineWidth = 1;
  for (let tick = 0; tick <= intervals; tick++) {
    const y = top + plotH * (1 - tick / intervals);
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(left + plotW, y); ctx.stroke();
    ctx.fillText((step * tick).toFixed(decimals), 4, y + 4);
  }
  if (history.length < 2) return;
  const first = history[0].timestamp_unix_s;
  const span = Math.max(.001, history[history.length - 1].timestamp_unix_s - first);
  ids.forEach((id, order) => {
    ctx.strokeStyle = colors[order % colors.length];
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((row, i) => {
      const x = left + ((row.timestamp_unix_s - first) / span) * plotW;
      const y = top + (1 - (row.changes_n[String(id)] || 0) / max) * plotH;
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.stroke();
  });
  ctx.fillStyle = "#9cadc3";
  ctx.fillText(`${span.toFixed(1)} s`, left + plotW - 36, height - 6);
}

function render(data) {
  const ids = data.module_indices || [];
  if (data.thresholds) document.getElementById("threshold-notice").textContent =
    `合力、单个测点或测点 Fz 总和相对零点变化达到 ${data.thresholds.on_n.toFixed(2)} N 即报接触。连续 ${data.thresholds.off_frames} 帧回到释放阈值 ${data.thresholds.off_n.toFixed(2)} N 以内时释放。原始读数步进 0.1 N。`;
  zeroButton.disabled = zeroBusy || !data.can_zero;
  if (!zeroBusy) zeroStatus.textContent = zeroError || (data.zeroed
    ? "已设置软件零点" : "保持两块触面空载约 1 秒后设置。");
  if (JSON.stringify(ids) !== JSON.stringify(currentIds)) makeCards(ids);
  if (data.status === "error") setStatus("error", `采样错误：${data.error}`);
  else if (data.status === "live") setStatus("live", `正在采样 · ${data.port} · 第 ${data.sequence} 帧`);
  else setStatus("", `正在连接 ${data.port}...`);
  if (data.sample && data.status === "live") {
    for (const id of ids) {
      const card = cardsEl.querySelector(`[data-module="${id}"]`);
      const module = data.sample.modules[String(id)];
      if (!card || !module) continue;
      card.querySelector(".title").textContent = `模块 ${id} · ${module.name}`;
      const force = module.resultant_force_n;
      const readings = {fx: force[0], fy: force[1], fz: force[2], sum: module.taxel_fz_sum_n};
      for (const [key, value] of Object.entries(readings))
        card.querySelector(`[data-key="${key}"]`).textContent = value.toFixed(1);
      card.querySelector('[data-key="change"]').textContent = module.contact_signal_n.toFixed(1);
      card.querySelector(".signal-source").textContent = module.contact_signal_n > 0
        ? `最大变化来自${module.contact_signal_source}` : "各分量与零点一致";
      const badge = card.querySelector(".contact");
      badge.className = module.contact ? "contact on" : "contact";
      badge.textContent = module.contact ? "接触（暂定）" : "未接触（暂定）";
      const event = module.last_contact;
      card.querySelector(".last-contact").textContent = event
        ? `最近触发 ${new Date(event.timestamp_unix_s * 1000).toLocaleTimeString()} · ${event.source} ${event.change_n.toFixed(1)} N`
        : "";
      const pointChanges = module.taxel_change_n;
      const pointMax = Math.max(0, ...pointChanges);
      card.querySelector(".point-count").textContent = pointMax > 0
        ? `${pointChanges.length} 个测点 · 最大 ${pointMax.toFixed(1)} N`
        : "所有测点与零点一致。上方合力来自独立读数。";
      drawHeatmap(card.querySelector(".heatmap"), pointChanges);
    }
  } else {
    for (const card of cardsEl.children) {
      card.querySelector(".contact").textContent = data.status === "error" ? "采样中断" : "等待数据";
      card.querySelector(".contact").className = "contact";
      for (const metric of card.querySelectorAll(".metric strong")) metric.textContent = "--";
      card.querySelector(".point-count").textContent = "";
      card.querySelector(".signal-source").textContent = "";
      card.querySelector(".last-contact").textContent = "";
      drawHeatmap(card.querySelector(".heatmap"), []);
    }
  }
  drawChart(data.history || [], ids);
}

async function refresh() {
  try {
    const response = await fetch("/api/state", {cache: "no-store"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  } catch (error) {
    setStatus("error", `无法连接本地采样服务：${error.message}`);
  }
}
zeroButton.addEventListener("click", async () => {
  zeroBusy = true;
  zeroButton.disabled = true;
  try {
    const response = await fetch("/api/zero", {method: "POST", headers: {"X-Set-Baseline": "1"}});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    zeroError = "";
  } catch (error) {
    zeroError = `设置零点失败：${error.message}`;
  } finally {
    zeroBusy = false;
  }
});
async function poll() {
  await refresh();
  setTimeout(poll, 200);
}
poll();
</script>
</body>
</html>
"""


class Gen3LiveMonitor:
    """Sample one board in a worker; HTTP clients only read a cached state."""

    def __init__(self, board: Gen3HighSpeedBoard, *,
                 module_indices: tuple[int, ...] = DEFAULT_MODULE_INDICES,
                 history_length: int = 120,
                 on_threshold_n: float = LIVE_ON_THRESHOLD_N,
                 off_threshold_n: float = LIVE_OFF_THRESHOLD_N):
        if (not module_indices or len(set(module_indices)) != len(module_indices)
                or any(type(index) is not int or not 0 <= index < FINGER_MODULE_COUNT
                       for index in module_indices)):
            raise ValueError("module_indices must contain distinct finger modules 0..19")
        if history_length < 2:
            raise ValueError("history_length must be at least 2")
        self.board = board
        self.module_indices = tuple(module_indices)
        self.history = deque(maxlen=history_length)
        self.on_threshold_n = on_threshold_n
        self.off_threshold_n = off_threshold_n
        self.detector = self._new_detector()
        self.baseline: dict[int, tuple[float, ...]] = {}
        self.recent_readings: deque[dict[int, list[float]]] = deque(maxlen=BASELINE_FRAMES)
        self.last_contacts: dict[int, dict] = {}
        self.point_counts: dict[int, int] | None = None
        self.names: dict[int, str] = {}
        self.lock = threading.Lock()
        self.status = "connecting"
        self.error: str | None = None
        self.sample: dict | None = None
        self.sequence = 0

    def _new_detector(self) -> Gen3ContactDetector:
        return Gen3ContactDetector(
            self.module_indices, on_threshold_n=self.on_threshold_n,
            off_threshold_n=self.off_threshold_n, on_frames=1, off_frames=2,
        )

    def set_baseline(self) -> bool:
        with self.lock:
            if self.status != "live" or len(self.recent_readings) < BASELINE_FRAMES:
                return False
            self.baseline = {
                index: tuple(median(channel) for channel in
                             zip(*(frame[index] for frame in self.recent_readings)))
                for index in self.module_indices
            }
            self.detector = self._new_detector()
            self.sample = None
            self.history.clear()
            self.last_contacts.clear()
            return True

    def _load_metadata(self) -> None:
        snapshot = self.board.read_snapshot()
        if snapshot.get("protocol") != "GEN3-high-speed-uart":
            raise ValueError("device did not return GEN3 high-speed metadata")
        modules = {item["index"]: item for item in snapshot["modules"]}
        if any(index not in modules for index in self.module_indices):
            raise ValueError(f"expected modules {list(self.module_indices)}; "
                             f"active modules are {snapshot['module_indices']}")
        counts = {index: modules[index]["point_count"] for index in self.module_indices}
        if any(type(count) is not int or count < 1 or count * 3 > FINGER_MODULE_WINDOW_BYTES
               for count in counts.values()):
            raise ValueError("device reports an invalid distributed-force point count")
        self.names = {index: modules[index]["name"] for index in self.module_indices}
        self.point_counts = counts

    def poll_once(self) -> dict:
        """Perform one read-only sample and publish it atomically."""
        if self.point_counts is None:
            self._load_metadata()
        assert self.point_counts is not None
        modules = {}
        readings = {}
        for index in self.module_indices:
            # Separate register reads are intentionally reported as separate measurements.
            raw_force = self.board.read_register(
                REG_RESULTANT_FORCE_BASE + index * RESULTANT_FORCE_BYTES,
                RESULTANT_FORCE_BYTES,
            )
            force = list(decode_resultant_force(raw_force))
            points = self.board.read_distributed_forces(index, self.point_counts[index])
            if all(point[2] == 25.5 for point in points):
                raise ValueError(f"module {index} taxel Fz values are all saturated (25.5 N)")
            fz = [point[2] for point in points]
            total = round(sum(fz), 4)
            readings[index] = force + [total]
            for point in points:
                readings[index].extend(point)
            modules[str(index)] = {
                "name": self.names[index],
                "resultant_force_n": force,
                "taxel_fz_n": fz,
                "taxel_fz_sum_n": total,
            }
        now = time.time()
        sample = {"timestamp_unix_s": now, "modules": modules}
        with self.lock:
            changes = {}
            for index, values in readings.items():
                baseline = self.baseline.get(index, (0.0,) * len(values))
                deltas = [round(abs(value - reference), 4)
                          for value, reference in zip(values, baseline)]
                channel = max(range(len(deltas)), key=deltas.__getitem__)
                if channel < len(RESULTANT_LABELS):
                    source = RESULTANT_LABELS[channel]
                else:
                    point, axis = divmod(channel - len(RESULTANT_LABELS), 3)
                    source = f"测点 {point + 1} {AXIS_LABELS[axis]}"
                module = modules[str(index)]
                module["taxel_change_n"] = [
                    max(deltas[start:start + 3])
                    for start in range(len(RESULTANT_LABELS), len(deltas), 3)
                ]
                module["contact_signal_n"] = changes[str(index)] = deltas[channel]
                module["contact_signal_source"] = source
            previous_contacts = self.detector.contacts.copy()
            contacts = self.detector.update(list(changes.values()))
            for index, previous, contact in zip(self.module_indices, previous_contacts, contacts):
                module = modules[str(index)]
                if contact and not previous:
                    self.last_contacts[index] = {
                        "timestamp_unix_s": now,
                        "source": module["contact_signal_source"],
                        "change_n": module["contact_signal_n"],
                    }
                module["contact"] = contact
                module["last_contact"] = self.last_contacts.get(index)
            self.recent_readings.append(readings)
            self.sample = sample
            self.history.append({
                "timestamp_unix_s": now,
                "sums_n": {index: module["taxel_fz_sum_n"] for index, module in modules.items()},
                "changes_n": changes,
            })
            self.sequence += 1
            self.status = "live"
            self.error = None
        return sample

    def poll_safely(self) -> None:
        """Publish hardware failures without terminating the web server."""
        try:
            self.poll_once()
        except Exception as exc:
            with self.lock:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                self.sample = None
                self.history.clear()
                self.recent_readings.clear()
                self.baseline.clear()
                self.last_contacts.clear()
                self.detector = self._new_detector()
            self.point_counts = None

    def state(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "error": self.error,
                "port": self.board.port,
                "module_indices": list(self.module_indices),
                "thresholds": {
                    "on_n": self.on_threshold_n, "off_n": self.off_threshold_n,
                    "on_frames": self.detector.on_frames, "off_frames": self.detector.off_frames,
                },
                "sequence": self.sequence,
                "can_zero": self.status == "live" and len(self.recent_readings) == BASELINE_FRAMES,
                "zeroed": bool(self.baseline),
                "sample": self.sample,
                "history": list(self.history),
            }

    def run_sampler(self, stop: threading.Event, interval_s: float) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        while not stop.is_set():
            started = time.monotonic()
            self.poll_safely()
            stop.wait(max(0, interval_s - (time.monotonic() - started)))


def make_handler(monitor: Gen3LiveMonitor) -> type[BaseHTTPRequestHandler]:
    """Serve cached samples and apply a software baseline on request."""

    class DashboardHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/api/zero":
                self.send_error(404)
                return
            port = self.server.server_port
            if (self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}")
                    or self.headers.get("X-Set-Baseline") != "1"):
                self.send_error(403)
                return
            if not monitor.set_baseline():
                self.send_error(409, "No recent samples")
                return
            self.send_response(204)
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/":
                body = INDEX_HTML.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif self.path == "/api/state":
                body = json.dumps(monitor.state(), ensure_ascii=False,
                                  allow_nan=False).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return DashboardHandler


def run_live_dashboard(port: str = "COM5", *, http_port: int = 8765,
                       module_indices: tuple[int, ...] = DEFAULT_MODULE_INDICES,
                       interval_s: float = 0.2, open_browser: bool = True,
                       on_threshold_n: float = LIVE_ON_THRESHOLD_N,
                       off_threshold_n: float = LIVE_OFF_THRESHOLD_N) -> None:
    """Serve a local dashboard until Ctrl+C; the serial worker only sends reads."""
    if not 1 <= http_port <= 65535:
        raise ValueError("http_port must be in 1..65535")
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    monitor = Gen3LiveMonitor(
        Gen3HighSpeedBoard(port), module_indices=module_indices,
        on_threshold_n=on_threshold_n, off_threshold_n=off_threshold_n,
    )
    stop = threading.Event()
    with ThreadingHTTPServer(("127.0.0.1", http_port), make_handler(monitor)) as server:
        worker = threading.Thread(target=monitor.run_sampler, args=(stop, interval_s),
                                  daemon=True, name="gen3-read-only-sampler")
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"GEN3 tactile dashboard: {url} (Ctrl+C to stop)")
        try:
            if open_browser:
                webbrowser.open(url)
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            worker.join(timeout=5)

