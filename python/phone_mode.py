"""Phone HTTP adapter. All chassis operations run in main.py's control loop."""
from concurrent.futures import Future, TimeoutError
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import json
import math
import socket
import time
from uuid import uuid4

from camera_preview import CameraStream, PreviewHandler, PreviewService, preview_status
from autonomy import AutonomousTasks
from motion_control import Command
from navigation import NavigationError
from voice_semantics import VoiceError, VoiceSemantics


DUAL_PAGE = """<!doctype html>
<html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AstraPlusCar 双摄像头</title>
<style>
body{margin:0;background:#111;color:#eee;font:16px system-ui,sans-serif}
main{max-width:1500px;margin:auto;padding:1rem}
header{display:flex;gap:1rem;align-items:baseline;flex-wrap:wrap}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,32rem),1fr));gap:1rem}
section{background:#1b2028;border-radius:.6rem;padding:.75rem}
h2{margin:.2rem 0 .6rem;font-size:1.05rem}
img{display:block;width:100%;height:auto;background:#000;border-radius:.3rem}
.video{position:relative}
.video img{display:block;width:100%;height:auto}
.video canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.status{font-size:.85rem;color:#9ab;margin:.4rem 0}
.status.live{color:#7ee0a1}
a{color:#9df}
</style>
<main>
<header><h1 style="font-size:1.3rem">AstraPlusCar 双摄像头</h1>
<span class="status" id="summary">读取车辆状态中…</span></header>
<div class="grid">
<section>
<h2>Astra+ 前向摄像头 · YOLO11 人物识别</h2>
<div class="video">
<img id="astra-image" src="/api/v1/camera/stream.mjpg?source=astra&amp;fps=15" alt="Astra+ 实时画面">
<canvas id="astra-overlay" width="1280" height="720"></canvas>
</div>
<p class="status" id="astra-status">等待画面…</p>
<p class="status" id="astra-detection">人物识别：读取中…</p>
<p><a href="/api/v1/camera/frame.jpg?source=astra" target="_blank" rel="noopener">保存当前帧</a></p>
</section>
<section>
<h2>Orange Pi USB 辅助摄像头</h2>
<img src="/api/v1/camera/stream.mjpg?source=orange_pi&amp;fps=15" alt="Orange Pi USB 实时画面">
<p class="status" id="orange_pi-status">等待画面…</p>
<p class="status">该路仅显示视频，不运行人物识别。</p>
<p><a href="/api/v1/camera/frame.jpg?source=orange_pi" target="_blank" rel="noopener">保存当前帧</a></p>
</section>
</div>
<p class="status">只读预览；每路限 15 FPS，车辆控制不受影响。人物框来自 Astra+ 前向画面的 YOLO11n 检测结果。</p>
</main>
<script>
const canvas = document.getElementById('astra-overlay');
const context = canvas.getContext('2d');
function clearBoxes() {
  context.clearRect(0, 0, canvas.width, canvas.height);
}
function drawBoxes(boxes) {
  clearBoxes();
  context.font = 'bold 20px system-ui, sans-serif';
  context.lineWidth = 4;
  for (const entry of boxes || []) {
    const box = entry.box || [];
    if (box.length !== 4) continue;
    const x1 = box[0] * canvas.width;
    const y1 = box[1] * canvas.height;
    const x2 = box[2] * canvas.width;
    const y2 = box[3] * canvas.height;
    const label = entry.label + ' ' + Math.round(entry.confidence * 100) + '%';
    context.strokeStyle = '#48EAB0';
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const textWidth = context.measureText(label).width;
    const textY = Math.max(0, y1 - 30);
    context.fillStyle = 'rgba(0, 0, 0, 0.75)';
    context.fillRect(x1, textY, textWidth + 12, 30);
    context.fillStyle = '#48EAB0';
    context.fillText(label, x1 + 6, textY + 22);
  }
}
async function refreshStatus() {
  try {
    const response = await fetch('/api/v1/status', {cache: 'no-store'});
    if (!response.ok) throw new Error('状态接口 ' + response.status);
    const data = await response.json();
    for (const name of ['astra', 'orange_pi']) {
      const camera = data.cameras ? data.cameras[name] : (name === 'astra' ? data.camera : null);
      const label = document.getElementById(name + '-status');
      if (!camera) { label.textContent = '状态未知'; continue; }
      label.textContent = camera.status === 'live'
        ? 'LIVE · ' + camera.age_ms + ' ms 前'
        : camera.status;
      label.className = 'status ' + camera.status;
    }
    document.getElementById('summary').textContent =
      '车辆模式：' + data.mode + ' · 模型：' + (data.modelReady ? '在线' : '离线') +
      ' · 控制：' + (data.controlBusy ? '使用中' : '空闲');
  } catch (error) {
    document.getElementById('summary').textContent = '状态更新失败：' + error.message;
  }
}
async function refreshDetection() {
  try {
    const response = await fetch('/api/v1/detection', {cache: 'no-store'});
    if (!response.ok) throw new Error('识别接口 ' + response.status);
    const data = await response.json();
    const label = document.getElementById('astra-detection');
    if (!data.available) {
      clearBoxes();
      label.textContent = '人物识别：未配置';
      label.className = 'status';
      return;
    }
    if (!data.ready) {
      clearBoxes();
      label.textContent = '人物识别：暂不可用';
      label.className = 'status';
      return;
    }
    const boxes = data.boxes || [];
    drawBoxes(boxes);
    if (boxes.length) {
      const messages = Object.values(data.messages || {});
      label.textContent = '人物识别：' + (messages[0] || ('检测到 ' + boxes.length + ' 人'));
      label.className = 'status live';
    } else {
      label.textContent = '人物识别：未检测到人员';
      label.className = 'status';
    }
  } catch (error) {
    clearBoxes();
    document.getElementById('astra-detection').textContent = '人物识别：连接中断';
  }
}
refreshStatus();
setInterval(refreshStatus, 1000);
refreshDetection();
setInterval(refreshDetection, 250);
</script></html>""".encode('utf-8')


class PhoneError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


class PhoneControl:
    KEYS = frozenset(('q', 'w', 'e', 'a', 's', 'd', 'z', 'up', 'down', 'left', 'right'))
    LEASE_SECONDS = 0.6

    def __init__(self, inbox, navigator=None, simulation=False):
        self.inbox = inbox
        self.queue = Queue(maxsize=32)
        self.urgent = Queue(maxsize=8)
        self.lock = Lock()
        self.session = None
        self.last_seq = -1
        self.seen = {}
        self.active_id = None
        self.lease_until = 0.0
        self.boot_id = uuid4().hex
        self.arbiter = None
        self.autonomy = AutonomousTasks(navigator)
        self.simulation = simulation
        self.stop_cutoff = 0.0

    def open_session(self, data=None):
        with self.lock:
            epoch = (data or {}).get('controlEpoch', 0)
            if type(epoch) is not int or epoch != self.autonomy.control_epoch:
                raise PhoneError(409, 'control_epoch_expired', 'Emergency stop changed control epoch')
            if self.autonomy.busy or (self.session is not None and self.active_id is not None):
                raise PhoneError(409, 'control_busy', 'Another active control session exists')
            self.session = uuid4().hex
            self.last_seq = -1
            self.seen = {}
            self.active_id = None
            return {'sessionId': self.session, 'bootId': self.boot_id,
                    'leaseMs': round(self.LEASE_SECONDS * 1000)}

    def submit(self, kind, data):
        future = Future()
        try:
            (self.urgent if kind in ('stop', 'autonomy_stop', 'reset_fault') else self.queue).put_nowait((kind, data, future, time.monotonic()))
        except Full:
            raise PhoneError(503, 'control_busy', 'Control queue is full')
        try:
            return future.result(timeout=2)
        except TimeoutError:
            if kind not in ('stop', 'autonomy_stop'):
                future.cancel()
            raise PhoneError(503, 'control_timeout', 'Control loop did not respond')

    def _session(self, data):
        if not isinstance(data, dict) or not isinstance(data.get('sessionId'), str) or data['sessionId'] != self.session:
            raise PhoneError(409, 'session_expired', 'Start a new control session')

    def _try_clear_motion_fault(self, arbiter):
        if getattr(arbiter.ctrl, 'motion_fault', False) is True and hasattr(arbiter.ctrl, 'clear_motion_fault'):
            try:
                arbiter.ctrl.clear_motion_fault()
            except Exception:
                pass
        return getattr(arbiter.ctrl, 'motion_fault', False) is True

    def _process(self, kind, data, arbiter):
        with self.lock:
            if kind not in ('stop', 'autonomy_stop', 'reset_fault', 'localization_reset') and getattr(arbiter.ctrl, 'motion_fault', False) is True:
                raise PhoneError(503, 'motion_fault', '底盘保护锁定，请检查驱动状态')
            if kind == 'reset_fault':
                self.session = self.active_id = None
                self.lease_until = 0
                self.seen = {}
                try:
                    self.autonomy.cancel(arbiter)
                    arbiter.handle(Command('space', 'phone'))
                except Exception:
                    pass
                if hasattr(arbiter.ctrl, 'clear_motion_fault'):
                    try:
                        arbiter.ctrl.clear_motion_fault()
                    except Exception as exc:
                        raise PhoneError(503, 'motion_fault', f'底盘通信自检失败，无法解除锁定: {exc}')
                return {'motionFault': False}
            if kind == 'localization_reset':
                if 'bootId' in data and data['bootId'] != self.boot_id:
                    raise PhoneError(409, 'boot_expired', 'Vehicle restarted or bootId is invalid')
                if 'controlEpoch' in data and (type(data['controlEpoch']) is not int or
                                                data['controlEpoch'] != self.autonomy.control_epoch):
                    raise PhoneError(409, 'control_epoch_expired', 'Control epoch changed')
                seed = None
                hint = data.get('positionHint')
                if 'positionHint' in data:
                    if (not isinstance(hint, dict) or
                            not all(type(hint.get(k)) in (int, float) and math.isfinite(hint[k]) for k in ('x', 'y')) or
                            any(k in data for k in ('x', 'y', 'yawDeg'))):
                        raise PhoneError(400, 'invalid_pose', 'Provide finite positionHint x and y without yaw')
                    seed = (float(hint['x']), float(hint['y']))
                if any(k in data for k in ('x', 'y', 'yawDeg')):
                    if not all(type(data.get(k)) in (int, float) and math.isfinite(data[k]) for k in ('x', 'y', 'yawDeg')):
                        raise PhoneError(400, 'invalid_pose', 'x, y and yawDeg must all be finite numbers')
                    seed = (float(data['x']), float(data['y']), math.radians(float(data['yawDeg'])))
                navigator = self.autonomy.navigator
                if navigator is None or getattr(navigator, 'reset_localization', None) is None:
                    raise PhoneError(503, 'localization_unavailable', 'Localization reset is unavailable')
                if hint is not None and not navigator.grid.in_bounds(navigator.grid.cell(*seed)):
                    raise PhoneError(400, 'invalid_pose', 'Position hint is outside the map')
                self.stop_cutoff = time.monotonic()
                self.autonomy.control_epoch += 1
                self.autonomy.cancel(arbiter)
                self.session = self.active_id = None
                self.lease_until = 0
                self.seen = {}
                arbiter.handle(Command('space', 'phone'))
                navigator.reset_localization(seed)
                return {'reset': True, 'controlEpoch': self.autonomy.control_epoch}
            if kind == 'autonomy_stop' and data.get('force') is True:
                stop_id = data.get('stopId')
                if isinstance(stop_id, str) and stop_id in self.autonomy.stop_results:
                    result = dict(self.autonomy.stop_results[stop_id])
                    result['motionFault'] = self._try_clear_motion_fault(arbiter)
                    return result
                self.stop_cutoff = time.monotonic()
                self.session = self.active_id = None
                self.lease_until = 0
                self.seen = {}
            if kind.startswith('autonomy_'):
                result = self.autonomy.process(kind.removeprefix('autonomy_'), data, self.boot_id, arbiter,
                                               self.active_id is not None or arbiter.active_motion is not None or
                                               arbiter.deadline is not None)
                if kind == 'autonomy_start':
                    self.session = None
                    self.seen = {}
                elif kind == 'autonomy_stop' and data.get('force') is True:
                    result['motionFault'] = self._try_clear_motion_fault(arbiter)
                return result
            if self.autonomy.busy:
                raise PhoneError(409, 'control_busy', 'Automatic task owns the chassis')
            self._session(data)
            now = time.monotonic()
            if kind == 'stop':
                self.session = None
                self.active_id = None
                self.lease_until = 0
                self.seen = {}
                arbiter.handle(Command('space', 'phone'))
                motion_fault = self._try_clear_motion_fault(arbiter)
                return {'accepted': True, 'speed': arbiter.speed, 'motionFault': motion_fault}
            if kind == 'renew':
                if data.get('commandId') != self.active_id or now >= self.lease_until:
                    raise PhoneError(409, 'lease_expired', 'Movement lease expired')
                self.lease_until = now + self.LEASE_SECONDS
                return {'accepted': True, 'speed': arbiter.speed}
            seq = data.get('seq')
            command_id = data.get('commandId')
            if not isinstance(seq, int) or isinstance(seq, bool) or not isinstance(command_id, str) or not command_id or len(command_id) > 80:
                raise PhoneError(400, 'invalid_command', 'seq and commandId are required')
            if command_id in self.seen:
                return self.seen[command_id]
            if seq <= self.last_seq:
                raise PhoneError(409, 'stale_command', 'Command sequence is stale')
            if kind == 'command':
                key = data.get('key')
                if key not in self.KEYS:
                    raise PhoneError(400, 'invalid_command', 'Unknown control key')
                arbiter.handle(Command(key, 'phone'))
                if key in (*arbiter.MOTION_ACTIONS, 'z') and (arbiter.active_motion is not None or arbiter.deadline is not None):
                    self.active_id = command_id
                    self.lease_until = now + self.LEASE_SECONDS
                elif arbiter.active_motion is None:
                    self.active_id = None
                    self.lease_until = 0
                    if key in (*arbiter.MOTION_ACTIONS, 'z') and getattr(arbiter, 'motion_filter', None) is not None:
                        raise PhoneError(409, 'motion_blocked', '运动方向被安全控制阻止')
            elif kind == 'speed':
                speed = data.get('speed')
                if not isinstance(speed, int) or isinstance(speed, bool) or not 0 <= speed <= 100:
                    raise PhoneError(400, 'invalid_speed', 'speed must be 0..100')
                arbiter.set_speed(speed)
                if arbiter.active_motion is None:
                    self.active_id = None
                    self.lease_until = 0
            else:
                raise PhoneError(404, 'unknown_route', 'Unknown control operation')
            self.last_seq = seq
            result = {'accepted': True, 'speed': arbiter.speed, 'commandId': command_id}
            self.seen[command_id] = result
            if len(self.seen) > 64:
                self.seen.pop(next(iter(self.seen)))
            return result

    def tick(self, arbiter):
        self.arbiter = arbiter
        if hasattr(arbiter, "check_motion"):
            arbiter.check_motion()
        for source in (self.urgent, self.queue):
            if source is self.queue:
                self._check_lease(arbiter)
            for _ in range(8):
                try:
                    kind, data, future, issued_at = source.get_nowait()
                except Empty:
                    break
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    if kind not in ('stop', 'autonomy_stop', 'reset_fault') and (issued_at <= self.stop_cutoff or time.monotonic() - issued_at > 0.5):
                        raise PhoneError(503, 'stale_request', 'Control request waited too long')
                    future.set_result(self._process(kind, data, arbiter))
                except Exception as exc:
                    future.set_exception(exc)
        self._check_lease(arbiter)
        with self.lock:
            self.autonomy.tick(arbiter)

    def handle_external(self, command, arbiter):
        with self.lock:
            if self.autonomy.busy:
                if command.key in ('space', 'esc'):
                    self.autonomy.cancel(arbiter)
                    return command.key == 'esc'
                elif command.key != 'p':
                    return False
            return arbiter.handle(command)

    def _check_lease(self, arbiter):
        with self.lock:
            if self.active_id and (time.monotonic() >= self.lease_until or
                                   (arbiter.active_motion is None and arbiter.deadline is None)):
                arbiter.handle(Command('space', 'phone'))
                self.session = None
                self.active_id = None
                self.lease_until = 0

    def status(self):
        with self.lock:
            motion_fault = getattr(self.arbiter.ctrl, 'motion_fault', False) is True if self.arbiter else False
            payload = {'bootId': self.boot_id, 'mode': 'phone',
                       'speed': self.autonomy.speed if self.autonomy.busy else (self.arbiter.speed if self.arbiter else 40),
                       'moving': self.active_id is not None or self.autonomy.moving,
                       'controlBusy': self.active_id is not None or self.autonomy.busy,
                       'motionFault': motion_fault,
                       **self.autonomy.status()}
            if motion_fault:
                payload['motionFaultReason'] = getattr(self.arbiter.ctrl, 'motion_fault_reason', None)
            if self.simulation:
                payload['simulation'] = True
            return payload

    def detection_status(self):
        navigator = getattr(self.autonomy, 'navigator', None)
        detector = getattr(navigator, 'detector', None) if navigator is not None else None
        snapshot = getattr(detector, 'snapshot', None)
        if not callable(snapshot):
            return {'available': False, 'ready': False, 'age_ms': None,
                    'boxes': [], 'messages': {}}
        try:
            return snapshot()
        except Exception:
            return {'available': False, 'ready': False, 'age_ms': None,
                    'boxes': [], 'messages': {}}


class PhoneHandler(PreviewHandler):
    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _error(self, exc):
        if isinstance(exc, (PhoneError, VoiceError, NavigationError)):
            self._json(exc.status, {'ok': False, 'code': exc.code, 'message': exc.message})
        else:
            self._json(503, {'ok': False, 'code': 'service_unavailable', 'message': str(exc)})

    def _html(self, page):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(page)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(page)

    def _source(self, source):
        if source not in ('astra', 'orange_pi'):
            raise PhoneError(400, 'invalid_source', 'Unknown camera source')
        stream = self.server.camera_streams.get(source)
        if stream is None or preview_status(stream)['camera']['status'] != 'live':
            raise PhoneError(503, 'camera_not_ready', 'No fresh frame for this camera')
        return stream

    def _query_stream(self, query):
        sources = parse_qs(query, keep_blank_values=True).get('source', ['astra'])
        if len(sources) != 1:
            raise PhoneError(400, 'invalid_source', 'Specify one camera source')
        return self._source(sources[0])

    def do_GET(self):
        route = urlsplit(self.path)
        path = route.path
        if path in ('/', '/preview') and getattr(self.server, 'dual_camera', False):
            self._html(DUAL_PAGE)
            return
        if path == '/api/v1/status':
            payload = preview_status(self.server.stream, self.server.lidar)
            if self.server.dual_camera:
                payload['cameras'] = {
                    source: preview_status(stream)['camera'] if stream else {
                        'status': 'unavailable', 'frame_time': None, 'age_ms': None}
                    for source, stream in self.server.camera_streams.items()}
            payload.update(self.server.control.status())
            self._json(200, payload)
        elif path == '/api/v1/detection':
            self._json(200, self.server.control.detection_status())
        elif path == '/api/v1/camera/frame.jpg':
            try:
                stream = self._query_stream(route.query)
            except PhoneError as exc:
                self._error(exc)
                return
            # Headers and JPEG are written separately; disable Nagle as on the
            # MJPEG path so delayed ACKs do not hold a small JPEG tail.
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connection.settimeout(1.5)
            if hasattr(stream, 'note_consumer'):
                stream.note_consumer()
            with stream.condition:
                jpeg, stamp = stream.jpeg, stream.stamp
                sequence = stream.sequence
            if jpeg is None or time.monotonic() - stamp >= 2:
                self._json(503, {'ok': False, 'code': 'camera_not_ready', 'message': 'No fresh frame'})
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Sequence', str(sequence))
            self.end_headers()
            self.wfile.write(jpeg)
        elif path.startswith('/api/v1/camera/captures/'):
            name = path.rsplit('/', 1)[-1]
            if not name.endswith('.jpg') or '/' in name or '..' in name or len(name) > 90:
                self._json(400, {'ok': False, 'code': 'invalid_capture', 'message': 'Invalid capture ID'})
                return
            try:
                jpeg = (self.server.capture_dir / name).read_bytes()
            except OSError:
                self._json(404, {'ok': False, 'code': 'capture_missing', 'message': 'Capture not found'})
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)
        elif path == '/api/v1/camera/stream.mjpg':
            # Preserve the optional per-client video rate; controls and camera
            # capture cadence are independent of this transport setting.
            try:
                stream = self._query_stream(route.query)
            except PhoneError as exc:
                self._error(exc)
                return
            self.send_stream(stream, route.query)
        else:
            super().do_GET()

    def do_POST(self):
        routes = {'/api/v1/control/session': 'session',
                  '/api/v1/control/command': 'command',
                  '/api/v1/control/renew': 'renew',
                  '/api/v1/control/stop': 'stop',
                  '/api/v1/control/speed': 'speed',
                  '/api/v1/control/reset_fault': 'reset_fault',
                  '/api/v1/localization/reset': 'localization_reset',
                  '/api/v1/autonomy/start': 'autonomy_start',
                  '/api/v1/autonomy/renew': 'autonomy_renew',
                  '/api/v1/autonomy/stop': 'autonomy_stop',
                  '/api/v1/camera/captures': 'capture',
                  '/api/v1/voice/parse': 'voice'}
        kind = routes.get(self.path)
        if kind is None:
            self._json(404, {'ok': False, 'code': 'unknown_route', 'message': 'Unknown route'})
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size < 0 or size > 4096:
                raise PhoneError(400, 'invalid_body', 'Request body too large')
            data = json.loads(self.rfile.read(size)) if size else {}
            if not isinstance(data, dict):
                raise PhoneError(400, 'invalid_body', 'Expected JSON object')
            if kind == 'voice':
                result = self.server.voice.parse(data)
            elif kind == 'session':
                result = self.server.control.open_session(data)
            elif kind == 'capture':
                source = data.get('source', 'astra')
                self._source(source)
                path, _ = self.server.camera_snapshots[source].request().result(timeout=5)
                result = {'captureId': path.name, 'url': '/api/v1/camera/captures/' + path.name}
            else:
                result = self.server.control.submit(kind, data)
            self._json(200, {'ok': True, **result})
        except (ValueError, json.JSONDecodeError):
            self._error(PhoneError(400, 'invalid_body', 'Invalid JSON'))
        except Exception as exc:
            self._error(exc)


class PhoneService(PreviewService):
    def __init__(self, camera, snapshots, lidar, control, port=8080, host='0.0.0.0',
                 secondary=None, dual_camera=False):
        super().__init__(camera, snapshots, port=port, host=host, handler=PhoneHandler)
        self.stream.fps = 30
        self.stream.jpeg_scale = 2
        self.stream.quality = 75
        self.server.lidar = lidar
        self.server.control = control
        self.server.capture_dir = Path(snapshots.directory)
        self.server.voice = VoiceSemantics()
        self.secondary_stream = CameraStream(secondary[0], fps=30, quality=75) if secondary else None
        self.server.camera_streams = {'astra': self.stream, 'orange_pi': self.secondary_stream}
        self.server.camera_snapshots = {'astra': snapshots}
        if secondary:
            self.server.camera_snapshots['orange_pi'] = secondary[1]
        self.server.dual_camera = dual_camera or secondary is not None

    def start(self):
        if self.secondary_stream is not None:
            self.secondary_stream.start()
        super().start()

    def close(self):
        if self.secondary_stream is not None:
            self.secondary_stream.close()
        super().close()
