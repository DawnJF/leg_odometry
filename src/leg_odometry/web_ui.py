from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np

from .types import OdometryState


def parse_web_ui(value: str | None) -> tuple[str, int] | None:
    if not value:
        return None
    if ":" in value:
        host, port = value.rsplit(":", 1)
        return host, int(port)
    return value, 8080


def _state_to_json(state: OdometryState) -> dict[str, Any]:
    return {
        "stamp": float(state.stamp),
        "position": state.position.astype(float).tolist(),
        "velocity": state.velocity.astype(float).tolist(),
        "quat": state.quat.astype(float).tolist(),
        "contact": state.contact.astype(bool).tolist(),
        "contact_probability": state.contact_probability.astype(float).tolist(),
        "slip_probability": state.slip_probability.astype(float).tolist(),
        "foot_position": state.foot_position.astype(float).tolist(),
        "position_std": state.position_std.astype(float).tolist(),
    }


class _SseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        web_ui = self.server.web_ui  # type: ignore[attr-defined]
        if self.path in ("/", "/index.html"):
            payload = web_ui.index_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            client_queue: queue.Queue[str | None] = queue.Queue(maxsize=128)
            history = web_ui._add_client(client_queue)
            try:
                self.wfile.write(b"retry: 3000\n\n")
                for item in history:
                    self.wfile.write(item.encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        item = client_queue.get(timeout=1.0)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        break
                    self.wfile.write(item.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                web_ui._remove_client(client_queue)
            return

        self.send_error(404)


class WebUiServer:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.index_html = _INDEX_HTML
        self._clients: list[queue.Queue[str | None]] = []
        self._history: list[str] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer((host, port), _SseHandler)
        self.port = self._server.server_address[1]
        self._server.web_ui = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}/"

    def _add_client(self, q: queue.Queue[str | None]) -> list[str]:
        with self._lock:
            history = self._history.copy()
            self._clients.append(q)
        return history

    def _remove_client(self, q: queue.Queue[str | None]) -> None:
        with self._lock:
            try:
                self._clients.remove(q)
            except ValueError:
                pass

    def broadcast(self, state: OdometryState) -> None:
        payload = "data: " + json.dumps(_state_to_json(state), ensure_ascii=False) + "\n\n"
        with self._lock:
            self._history.append(payload)
            for client in list(self._clients):
                try:
                    client.put_nowait(payload)
                except queue.Full:
                    pass

    def close(self) -> None:
        with self._lock:
            for client in self._clients:
                try:
                    client.put_nowait(None)
                except queue.Full:
                    pass
            self._clients.clear()
        self._server.shutdown()
        self._thread.join(timeout=2.0)
        self._server.server_close()


_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>G1 腿部里程计 3D 实时路径</title>
<style>
html, body { margin: 0; height: 100%; overflow: hidden; background: #0b0f19; color: #e2e8f0; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
#canvas { display: block; touch-action: none; cursor: crosshair; }
#panel { position: fixed; top: 12px; left: 12px; background: rgba(11, 15, 25, 0.9); padding: 12px; border-radius: 8px; backdrop-filter: blur(4px); max-width: 360px; user-select: none; }
#panel h1 { margin: 0 0 8px; font-size: 14px; }
#panel p { margin: 4px 0; font-size: 12px; color: #94a3b8; }
#status { color: #38bdf8; }
#pose { color: #e2e8f0; }
button { background: #334155; border: 0; color: #e2e8f0; padding: 6px 10px; border-radius: 4px; cursor: pointer; font-size: 12px; margin-right: 6px; }
button:hover { background: #475569; }
</style>
</head>
<body>
<canvas id="canvas"></canvas>
<div id="panel">
  <h1>G1 3D 实时路径</h1>
  <p id="status">连接中...</p>
  <p>左键旋转 · 右键/Shift+左键平移 · 滚轮缩放</p>
  <p id="pose">—</p>
  <button id="reset">重置视角</button>
  <button id="clear">清除轨迹</button>
</div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const poseEl = document.getElementById('pose');

const dpr = window.devicePixelRatio || 1;
let width = 0, height = 0;

const path = [];
let feet = [];
let contact = [false, false];
let slip = [0, 0];
let latestQuat = [1, 0, 0, 0];

const target = { x: 0, y: 0, z: 0 };
let distance = 6;
let azimuth = -Math.PI / 4;
let elevation = Math.PI / 5;
let focal = 900;
let autoFollow = true;

let dragging = false;
let dragMode = 'rotate';
let lastX = 0, lastY = 0;

function resize() {
  width = window.innerWidth;
  height = window.innerHeight;
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function add(a, b) { return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z }; }
function sub(a, b) { return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }; }
function mul(a, s) { return { x: a.x * s, y: a.y * s, z: a.z * s }; }
function dot(a, b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
function cross(a, b) { return { x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x }; }
function len(a) { return Math.sqrt(dot(a, a)); }
function norm(a) { const l = len(a); return l > 1e-12 ? mul(a, 1 / l) : { x: 0, y: 0, z: 0 }; }

function getCamera() {
  const ca = Math.cos(azimuth), sa = Math.sin(azimuth);
  const ce = Math.cos(elevation), se = Math.sin(elevation);
  const dir = { x: ce * sa, y: ce * ca, z: se };
  const forward = { x: -dir.x, y: -dir.y, z: -dir.z };
  const worldUp = { x: 0, y: 0, z: 1 };
  let right = cross(worldUp, forward);
  right = norm(right);
  const up = cross(forward, right);
  const eye = add(target, mul(dir, distance));
  return { eye, forward, right, up };
}

function project(p, cam) {
  const t = sub(p, cam.eye);
  const cx = dot(t, cam.right);
  const cy = dot(t, cam.up);
  const cz = dot(t, cam.forward);
  if (cz <= 0.05) return null;
  return { x: width / 2 + cx * focal / cz, y: height / 2 - cy * focal / cz, z: cz };
}

function drawSeg(a, b, cam, color, widthPx = 1) {
  const pa = project(a, cam);
  const pb = project(b, cam);
  if (!pa || !pb) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = widthPx;
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  ctx.lineTo(pb.x, pb.y);
  ctx.stroke();
}

function niceStep(worldStep) {
  if (worldStep <= 0) return 1;
  const exponent = Math.floor(Math.log10(worldStep));
  const frac = worldStep / Math.pow(10, exponent);
  let base;
  if (frac <= 1) base = 1;
  else if (frac <= 2) base = 2;
  else if (frac <= 5) base = 5;
  else base = 10;
  return base * Math.pow(10, exponent);
}

function gridStep() {
  const pxPerMeter = focal / distance;
  return niceStep(120 / pxPerMeter);
}

function majorStep(step) {
  let m = 1;
  while (m * step < distance * 0.4 && m < 10) m++;
  return Math.max(1, Math.floor(m / 2)) * step;
}

function drawGround(cam) {
  const step = gridStep();
  const extent = Math.max(step, distance * 1.1);
  const corners = [
    { x: -extent, y: -extent, z: 0 },
    { x:  extent, y: -extent, z: 0 },
    { x:  extent, y:  extent, z: 0 },
    { x: -extent, y:  extent, z: 0 }
  ];
  const projected = corners.map(c => project(c, cam));
  if (projected.some(p => !p)) return;
  ctx.beginPath();
  ctx.moveTo(projected[0].x, projected[0].y);
  for (let i = 1; i < projected.length; i++) ctx.lineTo(projected[i].x, projected[i].y);
  ctx.closePath();
  ctx.fillStyle = 'rgba(30, 41, 59, 0.22)';
  ctx.fill();
}

function drawGrid(cam) {
  const step = gridStep();
  const extent = Math.max(step, distance * 1.1);
  const n = Math.ceil(extent / step);
  const major = majorStep(step);

  ctx.lineWidth = 1;
  for (let i = -n; i <= n; i++) {
    const v = i * step;
    const isMajor = Math.abs(v % major) < 1e-6 || Math.abs(Math.abs(v % major) - major) < 1e-6;
    const alpha = isMajor ? 0.30 : 0.12;
    drawSeg({ x: -extent, y: v, z: 0 }, { x: extent, y: v, z: 0 }, cam, `rgba(100,116,139,${alpha})`);
    drawSeg({ x: v, y: -extent, z: 0 }, { x: v, y: extent, z: 0 }, cam, `rgba(100,116,139,${alpha})`);
  }

  const zExtent = Math.max(major, distance * 0.6);
  const zn = Math.ceil(zExtent / major);
  for (let i = -zn; i <= zn; i++) {
    if (i === 0) continue;
    const v = i * major;
    drawSeg({ x: -extent, y: 0, z: v }, { x: extent, y: 0, z: v }, cam, 'rgba(100,116,139,0.10)');
    drawSeg({ x: 0, y: -extent, z: v }, { x: 0, y: extent, z: v }, cam, 'rgba(100,116,139,0.10)');
  }

  drawSeg({ x: -extent, y: 0, z: 0 }, { x: extent, y: 0, z: 0 }, cam, 'rgba(239,68,68,0.85)', 2);
  drawSeg({ x: 0, y: -extent, z: 0 }, { x: 0, y: extent, z: 0 }, cam, 'rgba(34,197,94,0.85)', 2);
  drawSeg({ x: 0, y: 0, z: -zExtent }, { x: 0, y: 0, z: zExtent }, cam, 'rgba(59,130,246,0.85)', 2);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  for (let i = -n; i <= n; i++) {
    if (i === 0) continue;
    const v = i * step;
    const px = project({ x: v, y: 0, z: 0 }, cam);
    const py = project({ x: 0, y: v, z: 0 }, cam);
    const txt = v.toFixed(decimals) + 'm';
    if (px) ctx.fillText(txt, px.x + 4, px.y);
    if (py) ctx.fillText(txt, py.x + 4, py.y);
  }
  for (let i = -zn; i <= zn; i++) {
    if (i === 0) continue;
    const v = i * major;
    const pz = project({ x: 0, y: 0, z: v }, cam);
    if (pz) ctx.fillText(v.toFixed(Math.max(0, -Math.floor(Math.log10(major)))) + 'm', pz.x + 4, pz.y);
  }
}

function interpColor(a, b, s) {
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * s)},${Math.round(a[1] + (b[1] - a[1]) * s)},${Math.round(a[2] + (b[2] - a[2]) * s)})`;
}

function gradientColor(t) {
  const oldColor = [30, 58, 138];
  const midColor = [34, 211, 238];
  const newColor = [244, 63, 94];
  if (t < 0.5) return interpColor(oldColor, midColor, t * 2);
  return interpColor(midColor, newColor, (t - 0.5) * 2);
}

function drawPath(cam) {
  const n = path.length;
  if (n < 2) return;
  for (let i = 1; i < n; i++) {
    const a = project(path[i - 1], cam);
    const b = project(path[i], cam);
    if (!a || !b) continue;
    const t = i / (n - 1);
    ctx.strokeStyle = gradientColor(t);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
}

function quatRotate(q, v) {
  const [w, x, y, z] = q;
  const qv = { x, y, z };
  const t = cross(qv, v);
  const u = { x: t.x + w * v.x, y: t.y + w * v.y, z: t.z + w * v.z };
  const c = cross(qv, u);
  return { x: v.x + 2 * c.x, y: v.y + 2 * c.y, z: v.z + 2 * c.z };
}

function drawArrow(cam, origin, dir, length, color) {
  const tip = add(origin, mul(dir, length));
  drawSeg(origin, tip, cam, color, 3);
  const headLen = length * 0.25;
  let r = cross({ x: 0, y: 0, z: 1 }, dir);
  if (len(r) < 1e-3) r = cross({ x: 1, y: 0, z: 0 }, dir);
  r = norm(r);
  const u = norm(cross(dir, r));
  const back = mul(dir, -headLen);
  const wing1 = add(tip, add(back, mul(r, headLen * 0.45)));
  const wing2 = add(tip, add(back, mul(r, -headLen * 0.45)));
  const wing3 = add(tip, add(back, mul(u, headLen * 0.45)));
  const wing4 = add(tip, add(back, mul(u, -headLen * 0.45)));
  drawSeg(tip, wing1, cam, color, 2);
  drawSeg(tip, wing2, cam, color, 2);
  drawSeg(tip, wing3, cam, color, 2);
  drawSeg(tip, wing4, cam, color, 2);
}

function drawCurrent(cam) {
  if (path.length === 0) return;
  const pos = path[path.length - 1];
  const forward = quatRotate(latestQuat, { x: 1, y: 0, z: 0 });
  const up = quatRotate(latestQuat, { x: 0, y: 0, z: 1 });
  drawArrow(cam, pos, forward, 0.45, '#facc15');
  drawSeg(pos, add(pos, mul(up, 0.25)), cam, '#a78bfa', 2);
}

function drawFeet(cam) {
  for (let i = 0; i < feet.length; i++) {
    const f = feet[i];
    const s = project(f, cam);
    if (!s) continue;
    ctx.beginPath();
    ctx.arc(s.x, s.y, 5, 0, Math.PI * 2);
    if (contact[i]) {
      ctx.fillStyle = '#22c55e';
      ctx.fill();
    } else {
      ctx.strokeStyle = '#94a3b8';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    if (slip[i] > 0.5) {
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }
}

function draw() {
  ctx.clearRect(0, 0, width, height);
  const cam = getCamera();
  drawGround(cam);
  drawGrid(cam);
  drawPath(cam);
  drawCurrent(cam);
  drawFeet(cam);
  requestAnimationFrame(draw);
}

function updatePose(s) {
  const [x, y, z] = s.position;
  const [vx, vy, vz] = s.velocity;
  poseEl.textContent = `x ${x.toFixed(3)}  y ${y.toFixed(3)}  z ${z.toFixed(3)} m | vx ${vx.toFixed(2)} vy ${vy.toFixed(2)} vz ${vz.toFixed(2)} m/s`;
}

function onWheel(e) {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 0.88 : 1.12;
  distance *= factor;
  distance = Math.max(0.05, Math.min(distance, 2000));
}

function onPointerDown(e) {
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  if (e.button === 2 || e.shiftKey) dragMode = 'pan';
  else dragMode = 'rotate';
  canvas.setPointerCapture(e.pointerId);
}

function onPointerMove(e) {
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  if (dragMode === 'rotate') {
    azimuth -= dx * 0.006;
    elevation += dy * 0.006;
    elevation = Math.max(-Math.PI / 2 + 0.05, Math.min(Math.PI / 2 - 0.05, elevation));
  } else {
    const cam = getCamera();
    const wx = dx * distance / focal;
    const wy = dy * distance / focal;
    target.x += cam.right.x * wx + cam.up.x * wy;
    target.y += cam.right.y * wx + cam.up.y * wy;
    target.z += cam.right.z * wx + cam.up.z * wy;
    autoFollow = false;
  }
  lastX = e.clientX;
  lastY = e.clientY;
}

function onPointerUp(e) {
  dragging = false;
  if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
}

canvas.addEventListener('wheel', onWheel, { passive: false });
canvas.addEventListener('pointerdown', onPointerDown);
canvas.addEventListener('pointermove', onPointerMove);
canvas.addEventListener('pointerup', onPointerUp);
canvas.addEventListener('pointercancel', onPointerUp);
canvas.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('resize', resize);

document.getElementById('reset').addEventListener('click', () => {
  distance = 6;
  azimuth = -Math.PI / 4;
  elevation = Math.PI / 5;
  autoFollow = true;
  if (path.length > 0) {
    const p = path[path.length - 1];
    target.x = p.x; target.y = p.y; target.z = p.z;
  }
});

document.getElementById('clear').addEventListener('click', () => {
  path.length = 0;
});

function connect() {
  const es = new EventSource('/stream');
  es.onopen = () => { statusEl.textContent = '已连接 · 3D 视图保留全部历史轨迹'; };
  es.onerror = () => { statusEl.textContent = '连接中断，尝试重连...'; };
  es.onmessage = (e) => {
    const s = JSON.parse(e.data);
    path.push({ x: s.position[0], y: s.position[1], z: s.position[2] });
    latestQuat = s.quat || [1, 0, 0, 0];
    feet = (s.foot_position || []).map(p => ({ x: p[0], y: p[1], z: p[2] }));
    contact = s.contact || [false, false];
    slip = s.slip_probability || [0, 0];
    updatePose(s);
    if (autoFollow) {
      const p = path[path.length - 1];
      target.x = p.x; target.y = p.y; target.z = p.z;
    }
  };
}

resize();
draw();
connect();
</script>
</body>
</html>
"""
