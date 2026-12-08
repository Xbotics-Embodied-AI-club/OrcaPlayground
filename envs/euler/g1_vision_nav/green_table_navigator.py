"""Green-table RGB perception and local navigation policy for Demo 1."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from envs.euler.g1_vision_nav.config import (
    CommandLimits,
    NavigationConfig,
    VisualAvoidanceConfig,
)
from envs.euler.g1_vision_nav.contracts import NavigationObservation, VelocityCommand
from envs.euler.g1_vision_nav.point_goal_navigator import PointGoalNavigator


@dataclass(frozen=True)
class GreenTableRiskEstimate:
    """Green-workbench occupancy measured in the navigable camera region."""

    risk_fraction: float
    left_fraction: float
    center_fraction: float
    right_fraction: float
    obstacle_visible: bool


class GreenTableDetector:
    """Detect current-layout green workbenches using only the RGB frame."""

    def __init__(self, config: VisualAvoidanceConfig | None = None) -> None:
        self.config = config or VisualAvoidanceConfig()

    def estimate(self, rgb: np.ndarray) -> GreenTableRiskEstimate:
        """Return per-region workbench occupancy, excluding the arm-heavy bottom."""
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("rgb must be an HxWx3 uint8 array")
        height, width, _ = image.shape
        roi_bottom = max(1, min(height, round(height * self.config.roi_bottom_fraction)))
        roi = image[:roi_bottom].astype(np.int16)
        red, green, blue = roi[..., 0], roi[..., 1], roi[..., 2]
        mask = (
            (green >= self.config.minimum_green)
            & (blue >= self.config.minimum_blue)
            & (green - red >= self.config.minimum_green_red_gap)
            & (blue - red >= self.config.minimum_blue_red_gap)
            & (green - blue >= self.config.minimum_green_blue_gap)
        )

        one_third = max(1, width // 3)
        two_thirds = min(width - 1, 2 * width // 3)
        left = self._fraction(mask[:, :one_third])
        center = self._fraction(mask[:, one_third:two_thirds])
        right = self._fraction(mask[:, two_thirds:])
        risk = center
        return GreenTableRiskEstimate(
            risk_fraction=risk,
            left_fraction=left,
            center_fraction=center,
            right_fraction=right,
            obstacle_visible=risk >= self.config.slow_risk_fraction,
        )

    @staticmethod
    def _fraction(mask: np.ndarray) -> float:
        return 0.0 if mask.size == 0 else float(np.count_nonzero(mask) / mask.size)


class GreenTableNavigator:
    """Wrap point-goal control with an RGB-triggered tight waypoint detour.

    工作流程（latest_mode）：
    1. follow_target：正常朝最终目标点前进；
    2. detour_wp1 / detour_wp2：RGB 在画面中间检测到绿色桌子后，锁定向右（或向左）
       生成紧贴桌子外侧的 2 个 Waypoint，用实时世界坐标依次经过 WP1 → WP2；
    3. follow_target / align_goal：通过 WP2 后立即切回最终目标点，确保稳稳回到终点。
    """

    def __init__(
        self,
        *,
        navigation: NavigationConfig | None = None,
        limits: CommandLimits | None = None,
        visual: VisualAvoidanceConfig | None = None,
        goal_xy_world: tuple[float, float] = (4.7, 0.0),
    ) -> None:
        self.navigation = navigation or NavigationConfig()
        self.limits = limits or CommandLimits()
        self.visual = visual or VisualAvoidanceConfig()
        self.goal_xy_world = np.asarray(goal_xy_world, dtype=np.float64).reshape(2)
        self.goal_navigator = PointGoalNavigator(
            navigation=self.navigation,
            limits=self.limits,
        )
        # 追踪中间 Waypoint 时不触发终点原地对齐与减速停车，保持流畅通过。
        wp_nav_config = replace(
            self.navigation,
            goal_alignment_radius_m=0.05,
            goal_tolerance_m=0.10,
            slowdown_radius_m=0.30,
        )
        self.waypoint_navigator = PointGoalNavigator(
            navigation=wp_nav_config,
            limits=self.limits,
        )
        self.detector = GreenTableDetector(self.visual)
        self.reset()

    @property
    def avoidance_side(self) -> int:
        """Committed steering side: +1 is body left, -1 is body right, 0 unset."""
        return self._committed_side

    @property
    def avoidance_active(self) -> bool:
        return self._waypoint_index < len(self._detour_waypoints)

    def reset(self) -> None:
        self.goal_navigator.reset()
        self.waypoint_navigator.reset()
        self.latest_risk: GreenTableRiskEstimate | None = None
        self.latest_base_command = VelocityCommand.stopped()
        self.intervention_count = 0
        self.maximum_risk_fraction = 0.0
        self._committed_side = 0
        self._detour_triggered = False
        self._detour_waypoints: list[np.ndarray] = []
        self._waypoint_index = 0
        self.latest_mode = "waiting_rgb"

    def build_detour_waypoints(self, side: int) -> list[np.ndarray]:
        """Compute tight world-frame waypoints hugging the table on the chosen side.

        side == -1（向右绕，默认）：世界 +X 一侧；side == +1（向左绕）：世界 -X 一侧。
        """
        tx, ty = self.visual.table_center_xy
        # 默认朝世界 +Y 行进：向右绕对应 +X，向左绕对应 -X。
        x_sign = 1.0 if side < 0 else -1.0
        detour_x = tx + x_sign * self.visual.detour_lateral_offset_m
        wp1 = np.asarray([detour_x, ty + self.visual.detour_entry_y_offset_m], dtype=np.float64)
        wp2 = np.asarray([detour_x, ty + self.visual.detour_exit_y_offset_m], dtype=np.float64)
        return [wp1, wp2]

    def act(self, observation: NavigationObservation) -> VelocityCommand:
        """Follow the goal; once RGB sees the green table, follow tight detour waypoints."""
        base = self.goal_navigator.act(observation)
        risk = self.detector.estimate(observation.rgb)
        self.latest_base_command = base
        self.latest_risk = risk
        self.maximum_risk_fraction = max(self.maximum_risk_fraction, risk.risk_fraction)

        if not base.walk_enabled:
            self._waypoint_index = len(self._detour_waypoints)
            self.latest_mode = "goal_stop"
            return base

        # 首次在画面中间检测到绿色桌子时，锁定绕行一侧并生成紧贴桌子的 Waypoint。
        if not self._detour_triggered and risk.obstacle_visible:
            self._committed_side = 1 if self.visual.avoidance_side == "left" else -1
            self._detour_waypoints = self.build_detour_waypoints(self._committed_side)
            self._waypoint_index = 0
            self._detour_triggered = True
            self.waypoint_navigator.reset()

        # 依次经过 WP1 → WP2，实时用世界坐标距离判断是否到达，不依赖帧率积分。
        while self._waypoint_index < len(self._detour_waypoints):
            wp_world = self._detour_waypoints[self._waypoint_index]
            wp_robot = self._world_point_in_body_frame(observation, wp_world)
            if float(np.linalg.norm(wp_robot)) <= self.visual.waypoint_reach_radius_m:
                self._waypoint_index += 1
                self.waypoint_navigator.reset()
                continue
            wp_obs = NavigationObservation(
                rgb=observation.rgb,
                goal_xy_robot_m=wp_robot,
                base_velocity_xy_mps=observation.base_velocity_xy_mps,
                base_yaw_rate_rps=observation.base_yaw_rate_rps,
                base_yaw_world_rad=observation.base_yaw_world_rad,
                previous_command=observation.previous_command,
                frame_index=observation.frame_index,
                sim_time_s=observation.sim_time_s,
            )
            self.latest_mode = f"detour_wp{self._waypoint_index + 1}"
            self.intervention_count += 1
            return self.waypoint_navigator.act(wp_obs)

        self.latest_mode = "align_goal" if self.goal_navigator.aligning_goal else "follow_target"
        return base

    def _world_point_in_body_frame(
        self,
        observation: NavigationObservation,
        point_xy_world: np.ndarray,
    ) -> np.ndarray:
        """Transform a world-frame waypoint into the robot body frame with zero drift."""
        delta_world = point_xy_world - self.goal_xy_world
        yaw = observation.base_yaw_world_rad
        cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
        delta_body = np.asarray(
            [
                cos_y * delta_world[0] + sin_y * delta_world[1],
                -sin_y * delta_world[0] + cos_y * delta_world[1],
            ],
            dtype=np.float32,
        )
        return observation.goal_xy_robot_m + delta_body
