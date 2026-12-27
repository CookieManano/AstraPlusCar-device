"""Project fresh RGB-D person observations onto the metric map for display."""
import math
import time

import cv2
import numpy as np

from depth_assist import DepthPoseBuffer, MAX_POSE_SKEW, SAMPLE_STEP


POSITION_MAX_AGE = 1.4


def camera_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=np.float64)


class PatrolPosition:
    def __init__(self, mailbox, settings, pose_source, map_id):
        self.mailbox = mailbox
        self.settings = settings
        self.pose_source = pose_source
        self.map_id = map_id
        self.calibration = self.rays = None
        self.pose_buffer = DepthPoseBuffer(max_age=POSITION_MAX_AGE)
        self.latest = None

    def sample(self, after):
        pair = self.mailbox.read_color_pair(after, time.monotonic())
        self.mailbox.request_color()
        if pair is None:
            return None
        pose = self.pose_source()
        if pose is not None and abs(pose.stamp - pair.depth.stamp) > MAX_POSE_SKEW:
            pose = None
        image = cv2.imdecode(np.frombuffer(pair.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        width, height = pair.calibration[:2]
        if image is None or image.shape[:2] != (height, width):
            return None
        return image, pair, pose

    def _measure(self, pair, boxes):
        depth = pair.depth
        if self.calibration != depth.calibration:
            fx, fy, cx, cy, *distortion = depth.calibration
            row, col = np.indices(depth.pixels.shape, dtype=np.float32)
            pixels = np.stack((col, row), axis=-1).reshape(-1, 1, 2) * SAMPLE_STEP
            xy = cv2.undistortPoints(pixels, camera_matrix(fx, fy, cx, cy), np.asarray(distortion)).reshape(-1, 2)
            self.rays = np.column_stack((xy, np.ones(len(xy))))
            self.calibration = depth.calibration
        width, height, fx, fy, cx, cy = pair.calibration[:6]
        distortion = np.array(pair.calibration[6:14])
        rotation = np.array(pair.calibration[14:23]).reshape(3, 3)
        translation = np.array(pair.calibration[23:26]) / 1000
        if (min(fx, fy) <= 0 or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)):
            return []
        metres = depth.pixels.ravel().astype(np.float32) * (depth.scale_mm / 1000)
        valid = (metres >= 0.6) & (metres <= 4.0)
        points = self.rays[valid] * metres[valid, None]
        if len(points) < 12:
            return []
        view = np.einsum('ij,kj->ik', points, rotation) + translation
        front = view[:, 2] > 0
        if np.count_nonzero(front) < 12:
            return []
        points, view = points[front], view[front]
        uv, _ = cv2.projectPoints(view, np.zeros(3), np.zeros(3), camera_matrix(fx, fy, cx, cy), distortion)
        u, v = (uv.reshape(-1, 2) / [width, height]).T
        observations = []
        for box in boxes:
            left, top, right, bottom = box['box']
            w, h = right - left, bottom - top
            # The inset upper half favours torso samples over the box background and legs.
            torso = ((left + 0.32 * w <= u) & (u <= right - 0.32 * w)
                     & (top + 0.22 * h <= v) & (v <= top + 0.58 * h))
            indices = np.flatnonzero(torso)
            if len(indices) < 12:
                continue
            distances = view[indices, 2]
            centre = np.median(distances)
            cluster = np.abs(distances - centre) <= 0.18
            if np.count_nonzero(cluster) < max(12, 0.6 * len(indices)):
                continue
            optical = np.median(points[indices[cluster]], axis=0)
            x, y, z = self.settings.rotation @ optical + self.settings.translation
            if not (x > 0 and 0.2 < z < 2.3):
                continue
            observations.append((box, float(x), float(y)))
        return observations

    @staticmethod
    def _world(pose, x, y):
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        return {'x': round(pose.x + c * x - s * y, 3), 'y': round(pose.y + s * x + c * y, 3)}

    def locate(self, pair, pose, boxes):
        observations = self._measure(pair, boxes) if boxes else []
        self.pose_buffer.offer(pair.depth.stamp, observations)
        if pose is not None:
            for box, x, y in observations:
                box['position'] = self._world(pose, x, y)

    def positioned(self):
        now = time.monotonic()
        pose = self.pose_source()
        matched, _ = self.pose_buffer.match(pose, now)
        if matched is not None:
            stamp, observations = matched
            self.latest = (stamp, [dict(box, position=self._world(pose, x, y)) for box, x, y in observations])
        if self.latest is not None and now - self.latest[0] < POSITION_MAX_AGE:
            return self.latest
        return None
