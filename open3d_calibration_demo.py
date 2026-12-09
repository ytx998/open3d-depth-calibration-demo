"""Depth-camera point-cloud registration and extrinsic-calibration demo.

The synthetic mode runs without a camera.  The npz mode accepts two RGB-D
frames from any camera.  All point-cloud operations use Open3D.

Transform convention:
    p_target = T_target_source @ p_source
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d


@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_array(cls, values: np.ndarray, size: tuple[int, int]) -> "Intrinsics":
        values = np.asarray(values, dtype=np.float64).reshape(3, 3)
        return cls(
            width=int(size[0]),
            height=int(size[1]),
            fx=float(values[0, 0]),
            fy=float(values[1, 1]),
            cx=float(values[0, 2]),
            cy=float(values[1, 2]),
        )

    def to_o3d(self) -> o3d.camera.PinholeCameraIntrinsic:
        return o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height, self.fx, self.fy, self.cx, self.cy
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }


@dataclass
class RGBDFrame:
    color: np.ndarray
    depth: np.ndarray
    depth_scale: float
    intrinsics: Intrinsics


def _normalize(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _rigid_transform(
    yaw_degrees: float,
    translation: tuple[float, float, float],
) -> np.ndarray:
    angle = np.deg2rad(yaw_degrees)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.array(
        [
            [cosine, 0.0, sine],
            [0.0, 1.0, 0.0],
            [-sine, 0.0, cosine],
        ]
    )
    transform[:3, 3] = translation
    return transform


def _ray_aabb(
    origins: np.ndarray,
    directions: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ray parameter and axis index for a camera ray / world AABB hit."""
    safe_directions = np.where(np.abs(directions) < 1e-9, 1e-9, directions)
    t0 = (lower - origins) / safe_directions
    t1 = (upper - origins) / safe_directions
    t_near = np.minimum(t0, t1)
    t_far = np.maximum(t0, t1)
    candidate_near = np.max(t_near, axis=1)
    candidate_far = np.min(t_far, axis=1)
    hit = (candidate_far >= candidate_near) & (candidate_near > 0.0)
    axis = np.argmax(t_near == candidate_near[:, None], axis=1)
    return candidate_near, np.where(hit, axis, -1)


def _box_surface_color(
    points: np.ndarray,
    normals: np.ndarray,
    box_id: int,
) -> np.ndarray:
    palette = np.array(
        [
            [212, 74, 64],
            [47, 137, 174],
            [238, 168, 54],
            [75, 164, 92],
        ],
        dtype=np.float64,
    )
    base = palette[box_id % len(palette)]
    light = np.array([0.45, 0.65, 0.62])
    light = light / np.linalg.norm(light)
    shade = 0.48 + 0.52 * np.clip(np.abs(normals @ light), 0.0, 1.0)
    texture = 0.92 + 0.08 * np.sin(80.0 * points[:, 0] + 37.0 * points[:, 1])
    return np.clip(base[None, :] * shade[:, None] * texture[:, None], 0, 255)


def _synthetic_scene_raycast(
    transform_world_camera: np.ndarray,
    intrinsics: Intrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast a small asymmetric workcell and return RGB and z-depth."""
    height, width = intrinsics.height, intrinsics.width
    rows, columns = np.mgrid[0:height, 0:width]
    x_normalized = (columns.ravel() - intrinsics.cx) / intrinsics.fx
    y_normalized = (rows.ravel() - intrinsics.cy) / intrinsics.fy
    directions_camera = np.column_stack(
        (x_normalized, y_normalized, np.ones_like(x_normalized))
    )

    origin_world = transform_world_camera[:3, 3]
    rotation_world_camera = transform_world_camera[:3, :3]
    directions_world = directions_camera @ rotation_world_camera.T
    origins = np.broadcast_to(origin_world, directions_world.shape)

    best_depth = np.full(directions_world.shape[0], np.inf, dtype=np.float64)
    best_normal = np.zeros_like(directions_world)
    best_color = np.full((directions_world.shape[0], 3), 24.0, dtype=np.float64)
    best_primitive = np.full(directions_world.shape[0], -1, dtype=np.int32)

    # A large calibration board behind the objects.
    board_point = np.array([0.0, 0.0, 1.72])
    board_normal = _normalize(np.array([0.10, -0.06, 0.993]))
    denominator = directions_world @ board_normal
    board_depth = ((board_point - origin_world) @ board_normal) / np.where(
        np.abs(denominator) < 1e-9, 1e-9, denominator
    )
    board_points = origins + board_depth[:, None] * directions_world
    board_mask = (
        (board_depth > 0.0)
        & (np.abs(board_points[:, 0]) < 0.75)
        & (np.abs(board_points[:, 1]) < 0.55)
        & (board_depth < best_depth)
    )
    checker = (
        np.floor((board_points[:, 0] + 0.75) / 0.075).astype(np.int64)
        + np.floor((board_points[:, 1] + 0.55) / 0.075).astype(np.int64)
    ) % 2
    board_color = np.where(
        checker[:, None] == 0,
        np.array([205.0, 209.0, 214.0]),
        np.array([63.0, 70.0, 79.0]),
    )
    best_depth[board_mask] = board_depth[board_mask]
    best_normal[board_mask] = np.broadcast_to(board_normal, (board_mask.sum(), 3))
    best_color[board_mask] = board_color[board_mask]
    best_primitive[board_mask] = 0

    # Three boxes with different dimensions break the scene's symmetry.
    boxes = [
        (np.array([-0.34, -0.23, 1.08]), np.array([-0.05, 0.00, 1.31])),
        (np.array([0.04, -0.29, 1.10]), np.array([0.21, -0.04, 1.47])),
        (np.array([0.18, -0.06, 1.10]), np.array([0.40, 0.08, 1.29])),
    ]
    for box_id, (lower, upper) in enumerate(boxes, start=1):
        depth, axis = _ray_aabb(origins, directions_world, lower, upper)
        hit = (axis >= 0) & (depth < best_depth) & (depth > 0.0)
        if not np.any(hit):
            continue
        normals = np.zeros((hit.sum(), 3), dtype=np.float64)
        hit_axes = axis[hit]
        hit_points = origins[hit] + depth[hit, None] * directions_world[hit]
        for dimension in range(3):
            axis_mask = hit_axes == dimension
            if not np.any(axis_mask):
                continue
            midpoint = 0.5 * (lower[dimension] + upper[dimension])
            normals[axis_mask, dimension] = np.where(
                hit_points[axis_mask, dimension] >= midpoint, 1.0, -1.0
            )
        best_depth[hit] = depth[hit]
        best_normal[hit] = normals
        best_color[hit] = _box_surface_color(hit_points, normals, box_id)
        best_primitive[hit] = box_id

    valid = np.isfinite(best_depth) & (best_depth > 0.15) & (best_depth < 3.0)
    depth = np.where(valid, best_depth, 0.0).reshape(height, width)
    color = np.clip(best_color, 0, 255).astype(np.uint8).reshape(height, width, 3)
    return color, depth


def generate_synthetic_rgbd(
    transform_world_camera: np.ndarray,
    intrinsics: Intrinsics,
    seed: int,
    depth_noise_mm: float = 1.3,
) -> RGBDFrame:
    rng = np.random.default_rng(seed)
    color, depth_m = _synthetic_scene_raycast(transform_world_camera, intrinsics)

    valid = depth_m > 0.0
    color_noise = rng.normal(0.0, 2.0, size=color.shape)
    color = np.clip(color.astype(np.float64) + color_noise, 0, 255).astype(np.uint8)
    depth_m[valid] += rng.normal(0.0, depth_noise_mm / 1000.0, size=valid.sum())
    depth_m[rng.random(depth_m.shape) < 0.0025] = 0.0
    depth_mm = np.where(depth_m > 0.0, depth_m * 1000.0, 0.0)
    depth = np.clip(np.rint(depth_mm), 0, 65535).astype(np.uint16)
    return RGBDFrame(
        color=color,
        depth=depth,
        depth_scale=1000.0,
        intrinsics=intrinsics,
    )


def load_rgbd_npz(path: Path) -> RGBDFrame:
    with np.load(path, allow_pickle=False) as data:
        required = {"color", "depth", "fx", "fy", "cx", "cy"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} is missing keys: {sorted(missing)}")
        color = np.asarray(data["color"])
        depth = np.asarray(data["depth"])
        depth_scale = float(data["depth_scale"]) if "depth_scale" in data else 1000.0
        intrinsics = Intrinsics(
            width=int(data["width"]) if "width" in data else int(color.shape[1]),
            height=int(data["height"]) if "height" in data else int(color.shape[0]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )
    if color.ndim != 3 or color.shape[2] not in (3, 4):
        raise ValueError("color must have shape HxWx3 or HxWx4")
    if depth.shape != color.shape[:2]:
        raise ValueError("depth and color must have the same height and width")
    return RGBDFrame(
        color=color[:, :, :3].astype(np.uint8),
        depth=depth,
        depth_scale=depth_scale,
        intrinsics=intrinsics,
    )


def save_rgbd_npz(path: Path, frame: RGBDFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    k = frame.intrinsics
    np.savez_compressed(
        path,
        color=frame.color,
        depth=frame.depth,
        depth_scale=np.float64(frame.depth_scale),
        width=np.int32(k.width),
        height=np.int32(k.height),
        fx=np.float64(k.fx),
        fy=np.float64(k.fy),
        cx=np.float64(k.cx),
        cy=np.float64(k.cy),
    )


def frame_to_point_cloud(frame: RGBDFrame) -> o3d.geometry.PointCloud:
    color_image = o3d.geometry.Image(np.ascontiguousarray(frame.color))
    depth_image = o3d.geometry.Image(np.ascontiguousarray(frame.depth))
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_image,
        depth_image,
        depth_scale=frame.depth_scale,
        depth_trunc=3.0,
        convert_rgb_to_intensity=False,
    )
    return o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd, frame.intrinsics.to_o3d(), project_valid_depth_only=True
    )


def preprocess_point_cloud(
    cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.geometry.PointCloud:
    processed = cloud.voxel_down_sample(voxel_size)
    processed, _ = processed.remove_statistical_outlier(
        nb_neighbors=24, std_ratio=2.0
    )
    processed.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 3.0, max_nn=50
        )
    )
    processed.normalize_normals()
    return processed


def compute_fpfh(
    cloud: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.pipelines.registration.Feature:
    return o3d.pipelines.registration.compute_fpfh_feature(
        cloud,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 5.0, max_nn=100
        ),
    )


def coarse_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
) -> o3d.pipelines.registration.RegistrationResult:
    source_feature = compute_fpfh(source, voxel_size)
    target_feature = compute_fpfh(target, voxel_size)
    distance_threshold = voxel_size * 1.5
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_feature,
        target_feature,
        True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.8),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                distance_threshold
            ),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(500000, 0.999),
    )


def refine_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    initial: np.ndarray,
    distance_threshold: float,
) -> o3d.pipelines.registration.RegistrationResult:
    return o3d.pipelines.registration.registration_icp(
        source,
        target,
        distance_threshold,
        initial,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-7,
            relative_rmse=1e-7,
            max_iteration=100,
        ),
    )


def rotation_error_degrees(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cosine)))


def transformation_metrics(
    estimated: np.ndarray,
    truth: np.ndarray | None,
) -> dict[str, Any]:
    delta = np.linalg.inv(truth) @ estimated if truth is not None else None
    return {
        "matrix": np.asarray(estimated).tolist(),
        "translation_m": np.asarray(estimated)[:3, 3].tolist(),
        "rotation_error_deg": (
            rotation_error_degrees(delta[:3, :3]) if delta is not None else None
        ),
        "translation_error_mm": (
            float(np.linalg.norm(delta[:3, 3]) * 1000.0)
            if delta is not None
            else None
        ),
    }


def _render_point_cloud_pair(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    width: int = 560,
    height: int = 520,
) -> np.ndarray:
    source_points = np.asarray(source.points)
    target_points = np.asarray(target.points)
    all_points = np.vstack((source_points, target_points))
    center = np.median(all_points, axis=0)
    source_relative = source_points - center
    target_relative = target_points - center

    # Oblique projection keeps all three dimensions visible while remaining
    # deterministic and headless on Windows.
    projection = np.array([[1.0, 0.0, -0.48], [0.0, -1.0, 0.30]])
    source_2d = source_relative @ projection.T
    target_2d = target_relative @ projection.T
    combined = np.vstack((source_2d, target_2d))
    low = np.percentile(combined, 1.0, axis=0)
    high = np.percentile(combined, 99.0, axis=0)
    extent = np.maximum(high - low, 1e-6)
    margin = 24
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)

    def to_pixels(points: np.ndarray) -> np.ndarray:
        scaled = (points - low) / extent
        x = margin + scaled[:, 0] * (width - 2 * margin - 1)
        y = margin + (1.0 - scaled[:, 1]) * (height - 2 * margin - 1)
        return np.column_stack((x, y)).astype(np.int64)

    target_pixels = to_pixels(target_2d)
    source_pixels = to_pixels(source_2d)
    for offset_x, offset_y in ((0, 0), (1, 0), (0, 1)):
        x = np.clip(target_pixels[:, 0] + offset_x, 0, width - 1)
        y = np.clip(target_pixels[:, 1] + offset_y, 0, height - 1)
        canvas[y, x] = np.array([55, 186, 214], dtype=np.uint8)
    for offset_x, offset_y in ((0, 0), (-1, 0), (0, -1)):
        x = np.clip(source_pixels[:, 0] + offset_x, 0, width - 1)
        y = np.clip(source_pixels[:, 1] + offset_y, 0, height - 1)
        canvas[y, x] = np.array([245, 88, 76], dtype=np.uint8)
    return canvas


def save_registration_image(
    path: Path,
    source_raw: o3d.geometry.PointCloud,
    source_aligned: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
) -> None:
    before = _render_point_cloud_pair(source_raw, target)
    after = _render_point_cloud_pair(source_aligned, target)
    separator = np.full((before.shape[0], 8, 3), 242, dtype=np.uint8)
    image = np.hstack((before, separator, after))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_image(str(path), o3d.geometry.Image(image), quality=9):
        raise RuntimeError(f"Could not write {path}")


def save_depth_panel(path: Path, frame_a: RGBDFrame, frame_b: RGBDFrame) -> None:
    height = frame_a.intrinsics.height
    depth_a = frame_a.depth.astype(np.float32)
    depth_b = frame_b.depth.astype(np.float32)
    valid = np.concatenate((depth_a[depth_a > 0], depth_b[depth_b > 0]))
    low = float(np.percentile(valid, 2.0)) if valid.size else 500.0
    high = float(np.percentile(valid, 98.0)) if valid.size else 2000.0
    scale = 255.0 / max(high - low, 1.0)
    depth_a_color = np.repeat(
        np.clip((depth_a - low) * scale, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2
    )
    depth_b_color = np.repeat(
        np.clip((depth_b - low) * scale, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2
    )
    depth_a_color[frame_a.depth == 0] = 0
    depth_b_color[frame_b.depth == 0] = 0
    separator_vertical = np.full((height, 8, 3), 245, dtype=np.uint8)
    top = np.hstack((frame_a.color, separator_vertical, frame_b.color))
    bottom = np.hstack((depth_a_color, separator_vertical, depth_b_color))
    separator_horizontal = np.full((8, top.shape[1], 3), 245, dtype=np.uint8)
    panel = np.vstack((top, separator_horizontal, bottom))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_image(str(path), o3d.geometry.Image(panel), quality=9):
        raise RuntimeError(f"Could not write {path}")


def save_colored_registration(
    path: Path,
    target: o3d.geometry.PointCloud,
    source_aligned: o3d.geometry.PointCloud,
) -> None:
    target_colored = o3d.geometry.PointCloud(target)
    source_colored = o3d.geometry.PointCloud(source_aligned)
    target_colored.paint_uniform_color([0.10, 0.75, 0.88])
    source_colored.paint_uniform_color([0.96, 0.28, 0.20])
    merged = target_colored + source_colored
    path.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(path), merged, write_ascii=False):
        raise RuntimeError(f"Could not write {path}")


def run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    intrinsics = Intrinsics(
        width=args.width,
        height=args.height,
        fx=args.width * 0.92,
        fy=args.width * 0.92,
        cx=(args.width - 1) / 2.0,
        cy=(args.height - 1) / 2.0,
    )
    transform_world_a = np.eye(4)
    transform_world_b = _rigid_transform(
        yaw_degrees=5.5,
        translation=(0.075, -0.025, 0.020),
    )
    truth_target_source = np.linalg.inv(transform_world_b) @ transform_world_a
    frame_a = generate_synthetic_rgbd(
        transform_world_a, intrinsics, seed=1101, depth_noise_mm=args.depth_noise_mm
    )
    frame_b = generate_synthetic_rgbd(
        transform_world_b, intrinsics, seed=2202, depth_noise_mm=args.depth_noise_mm
    )
    return run_registration_pipeline(
        frame_a=frame_a,
        frame_b=frame_b,
        output_dir=args.output,
        voxel_size=args.voxel_size,
        truth=truth_target_source,
        interactive=args.interactive,
    )


def run_from_npz(args: argparse.Namespace) -> dict[str, Any]:
    if args.source is None or args.target is None:
        raise ValueError("--source and --target are required in npz mode")
    frame_a = load_rgbd_npz(Path(args.source))
    frame_b = load_rgbd_npz(Path(args.target))
    if (
        frame_a.color.shape != frame_b.color.shape
        or frame_a.depth.shape != frame_b.depth.shape
    ):
        raise ValueError("source and target images must have the same dimensions")
    return run_registration_pipeline(
        frame_a=frame_a,
        frame_b=frame_b,
        output_dir=args.output,
        voxel_size=args.voxel_size,
        truth=None,
        interactive=args.interactive,
    )


def run_registration_pipeline(
    frame_a: RGBDFrame,
    frame_b: RGBDFrame,
    output_dir: Path,
    voxel_size: float,
    truth: np.ndarray | None,
    interactive: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    o3d.utility.random.seed(20261209)
    source_raw = frame_to_point_cloud(frame_a)
    target_raw = frame_to_point_cloud(frame_b)
    if len(source_raw.points) < 1000 or len(target_raw.points) < 1000:
        raise RuntimeError("Too few valid depth pixels; check depth data and intrinsics")

    source_down = preprocess_point_cloud(source_raw, voxel_size)
    target_down = preprocess_point_cloud(target_raw, voxel_size)
    coarse_voxel = max(voxel_size * 2.5, 0.015)
    source_coarse = source_raw.voxel_down_sample(coarse_voxel)
    target_coarse = target_raw.voxel_down_sample(coarse_voxel)
    for cloud in (source_coarse, target_coarse):
        cloud.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=coarse_voxel * 3.0, max_nn=50
            )
        )
        cloud.normalize_normals()
    coarse = coarse_registration(source_coarse, target_coarse, coarse_voxel)

    # The synthetic pair has a small viewpoint change, so identity is also a
    # useful fallback.  Keep whichever initial alignment has more inliers.
    identity = o3d.pipelines.registration.evaluate_registration(
        source_coarse, target_coarse, coarse_voxel * 1.5, np.eye(4)
    )
    initial = (
        np.asarray(coarse.transformation)
        if coarse.fitness > identity.fitness
        else np.eye(4)
    )
    refined = None
    for threshold in (
        voxel_size * 5.0,
        voxel_size * 3.5,
        voxel_size * 2.5,
        voxel_size * 1.75,
        voxel_size * 1.25,
    ):
        refined = refine_registration(source_down, target_down, initial, threshold)
        initial = np.asarray(refined.transformation)
    assert refined is not None
    estimate = np.asarray(refined.transformation)
    aligned = o3d.geometry.PointCloud(source_raw)
    aligned.transform(estimate)
    validation = o3d.pipelines.registration.evaluate_registration(
        aligned, target_raw, voxel_size * 2.25, np.eye(4)
    )

    coarse_fitness = float(getattr(coarse, "fitness", 0.0))
    metrics = transformation_metrics(estimate, truth)
    truth_translation_error_mm = (
        float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]) * 1000.0)
        if truth is not None
        else None
    )
    truth_rotation_error_deg = (
        rotation_error_degrees(
            np.linalg.inv(truth[:3, :3]) @ estimate[:3, :3]
        )
        if truth is not None
        else None
    )
    report: dict[str, Any] = {
        "status": "ok",
        "pipeline": "RGB-D deprojection -> voxel/outlier filtering -> FPFH RANSAC -> point-to-plane ICP",
        "convention": "p_target = T_target_source @ p_source",
        "input": {
            "source_points_raw": int(len(source_raw.points)),
            "target_points_raw": int(len(target_raw.points)),
            "source_points_down": int(len(source_down.points)),
            "target_points_down": int(len(target_down.points)),
            "source_points_coarse": int(len(source_coarse.points)),
            "target_points_coarse": int(len(target_coarse.points)),
            "coarse_voxel_size_m": coarse_voxel,
        },
        "registration": {
            **metrics,
            "coarse_fitness": coarse_fitness,
            "coarse_rmse_m": float(coarse.inlier_rmse),
            "refined_fitness": float(refined.fitness),
            "refined_rmse_m": float(refined.inlier_rmse),
            "validation_fitness": float(validation.fitness),
            "validation_rmse_m": float(validation.inlier_rmse),
            "estimated_translation_m": estimate[:3, 3].tolist(),
            "truth_translation_m": truth[:3, 3].tolist() if truth is not None else None,
            "translation_error_mm": truth_translation_error_mm,
            "rotation_error_deg": truth_rotation_error_deg,
        },
        "calibration": {
            "type": "camera_A_to_camera_B_extrinsic",
            "transform_name": "T_target_source",
            **metrics,
        },
        "intrinsics_source": frame_a.intrinsics.as_dict(),
        "intrinsics_target": frame_b.intrinsics.as_dict(),
        "elapsed_seconds": None,
        "artifacts": {
            "registration_point_cloud": "registration_result.ply",
            "before_after_image": "registration_before_after.png",
            "input_panel": "input_color_depth.png",
            "calibration": "calibration.json",
            "report": "report.json",
        },
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["checks"] = {
        "fitness_at_least_0_35": bool(refined.fitness >= 0.35),
        "rmse_at_most_10_mm": bool(refined.inlier_rmse <= 0.010),
        "synthetic_translation_at_most_5_mm": (
            bool(truth_translation_error_mm <= 5.0)
            if truth_translation_error_mm is not None
            else None
        ),
        "synthetic_rotation_at_most_0_5_deg": (
            bool(truth_rotation_error_deg <= 0.5)
            if truth_rotation_error_deg is not None
            else None
        ),
    }
    report["status"] = (
        "pass"
        if all(value is not False for value in report["checks"].values())
        else "review"
    )

    calibration = {
        "type": "camera_A_to_camera_B_extrinsic",
        "description": "Rigid transform from source-camera coordinates to target-camera coordinates.",
        "convention": "p_target = T @ p_source",
        "T_target_source": estimate.tolist(),
        "translation_m": estimate[:3, 3].tolist(),
        "rotation_matrix": estimate[:3, :3].tolist(),
        "quality": {
            "refined_fitness": float(refined.fitness),
            "refined_rmse_m": float(refined.inlier_rmse),
            "translation_error_mm": report["registration"]["translation_error_mm"],
            "rotation_error_deg": report["registration"]["rotation_error_deg"],
        },
    }
    (output_dir / "calibration.json").write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_colored_registration(
        output_dir / "registration_result.ply", target_raw, aligned
    )
    save_registration_image(
        output_dir / "registration_before_after.png",
        source_raw,
        aligned,
        target_raw,
    )
    save_depth_panel(output_dir / "input_color_depth.png", frame_a, frame_b)
    save_rgbd_npz(output_dir / "frame_a.npz", frame_a)
    save_rgbd_npz(output_dir / "frame_b.npz", frame_b)

    if interactive:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        o3d.visualization.draw_geometries(
            [target_raw, aligned, frame],
            window_name="Cyan=target, Red=aligned source",
            width=1000,
            height=700,
        )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open3D depth-camera point-cloud registration and extrinsic calibration demo"
    )
    parser.add_argument(
        "--mode",
        choices=("synthetic", "npz"),
        default="synthetic",
        help="Generate a known-truth RGB-D pair, or load two .npz frames.",
    )
    parser.add_argument("--source", type=Path, help="Source RGB-D .npz file")
    parser.add_argument("--target", type=Path, help="Target RGB-D .npz file")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs"), help="Output directory"
    )
    parser.add_argument(
        "--voxel-size", type=float, default=0.008, help="Registration voxel size in m"
    )
    parser.add_argument("--width", type=int, default=480, help="Synthetic image width")
    parser.add_argument("--height", type=int, default=360, help="Synthetic image height")
    parser.add_argument(
        "--depth-noise-mm", type=float, default=1.3, help="Synthetic depth noise"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open an Open3D 3D window after writing headless outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "synthetic":
        report = run_synthetic(args)
    else:
        report = run_from_npz(args)
    registration = report["registration"]
    print("Open3D point-cloud registration: OK")
    print(f"  acceptance      : {report['status'].upper()}")
    print(f"  refined fitness : {registration['refined_fitness']:.4f}")
    print(f"  refined RMSE    : {registration['refined_rmse_m'] * 1000.0:.3f} mm")
    if registration["translation_error_mm"] is not None:
        print(
            f"  truth error     : {registration['translation_error_mm']:.3f} mm, "
            f"{registration['rotation_error_deg']:.3f} deg"
        )
    print(f"  artifacts       : {args.output.resolve()}")


if __name__ == "__main__":
    main()
