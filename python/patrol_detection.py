"""Run a delivered detector against the existing camera, independently of control."""
from collections import deque
from importlib import import_module
from threading import Event, Lock, Thread
import time


def _validated_boxes(raw):
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError('Detector boxes must be a list')
    boxes = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError('Detector box entry must be a mapping')
        label, confidence, box = item.get('label'), item.get('confidence'), item.get('box')
        if not isinstance(label, str) or not label:
            raise ValueError('Detector box label must be a nonempty string')
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError('Detector box must contain four coordinates')
        try:
            x1, y1, x2, y2 = (float(value) for value in box)
            confidence = float(confidence)
        except (TypeError, ValueError):
            raise ValueError('Detector box values must be numeric') from None
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and 0 <= confidence <= 1):
            raise ValueError('Detector box coordinates or confidence are outside 0..1')
        boxes.append({'label': label, 'confidence': confidence,
                      'box': [x1, y1, x2, y2]})
    return boxes


class DetectionWorker:
    """infer(frame) returns (label, message) pairs, one event on target appearance."""
    def __init__(self, camera, infer, report=print):
        self.camera, self.infer, self.report = camera, infer, report
        self.lock = Lock()
        self.stopping = Event()
        self.events = deque(maxlen=16)
        self.visible = set()
        self.last_success = None
        self.last_labels = {}
        self.last_boxes = []
        self.positioner = None
        self.last_positions = None
        self.reset_at = time.monotonic()
        self.thread = Thread(target=self.run, name='patrol-detector', daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stopping.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=3)

    def reset(self):
        with self.lock:
            self.events.clear()
            self.visible.clear()
            self.reset_at = time.monotonic()

    def ready(self):
        with self.lock:
            stamp = self.last_success
        return stamp is not None and 0 <= time.monotonic() - stamp < 2

    def poll(self):
        with self.lock:
            return self.events.popleft() if self.events else None

    def snapshot(self):
        with self.lock:
            stamp = self.last_success
            messages = dict(self.last_labels)
            boxes = [dict(entry, box=list(entry['box'])) for entry in self.last_boxes]
            for box in boxes:
                if 'position' in box:
                    box['position'] = dict(box['position'])
            positions = self.last_positions
        age_ms = None if stamp is None else round(max(0.0, time.monotonic() - stamp) * 1000.0, 1)
        result = {'available': True,
                  'ready': stamp is not None and age_ms is not None and age_ms < 2000,
                  'age_ms': age_ms, 'boxes': boxes, 'messages': messages}
        if self.positioner is not None:
            result['mapId'] = self.positioner.map_id
            if positions is not None:
                position_stamp, positioned_boxes = positions
                result['position_age_ms'] = round(max(0., time.monotonic() - position_stamp) * 1000, 1)
                result['positioned_boxes'] = [dict(box, box=list(box['box']), position=dict(box['position']))
                                              for box in positioned_boxes]
        return result

    def run(self):
        while not self.stopping.wait(0.1):
            try:
                positioner = self.positioner
                sample = None
                if positioner is not None:
                    try:
                        sample = positioner.sample(self.last_success or 0)
                    except Exception:
                        # Optional map projection must not take the RGB detector offline.
                        sample = None
                if sample is None:
                    frame, stamp = self.camera.read()
                else:
                    frame, pair, pose = sample
                    stamp = pair.depth.stamp
                observations = dict(self.infer(frame))
                if any(not isinstance(label, str) or not label or not isinstance(message, str)
                       for label, message in observations.items()):
                    raise ValueError('Detector must return nonempty string labels and string messages')
                boxes = _validated_boxes(getattr(self.infer, 'last_detections', None))
                positions = None
                if positioner is not None:
                    try:
                        if sample is not None:
                            positioner.locate(pair, pose, boxes)
                        positions = positioner.positioned()
                    except Exception:
                        pass
                self.camera.check_fresh()
                if not 0 <= time.monotonic() - stamp < 2:
                    raise RuntimeError('Detection frame expired')
                with self.lock:
                    self.last_success = stamp
                    self.last_labels = dict(observations)
                    self.last_boxes = boxes
                    self.last_positions = positions
                    if stamp < self.reset_at:
                        continue
                    for label, message in observations.items():
                        if label not in self.visible:
                            self.events.append((label, message))
                    self.visible = set(observations)
            except Exception as exc:
                with self.lock:
                    was_ready = self.last_success is not None
                    self.last_success = None
                    self.events.clear()
                    self.visible.clear()
                    self.last_labels = {}
                    self.last_boxes = []
                    self.last_positions = None
                if was_ready:
                    self.report(f'Patrol detector unavailable: {exc}')


def load_detector(camera, config, report=print):
    """Factory returns a frame inference callable; the model is supplied separately."""
    module, name = config['factory'].split(':', 1)
    infer = getattr(import_module(module), name)(config)
    if not callable(infer):
        raise TypeError('Detector factory must return a callable')
    return DetectionWorker(camera, infer, report)
