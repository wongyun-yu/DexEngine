"""Isaac Lab boundaries. DexEngine trajectories, policies and stored poses always use WXYZ.

Keep this module importable before Kit. The split isaaclab_isaacsim package is
available in the pinned 3.1 environment only, not in the 2.x training environment.
"""

from __future__ import annotations

from dexengine.rl.lab_version import EFFORT as EFFORT
from dexengine.rl.lab_version import LAB3 as LAB3
from dexengine.rl.lab_version import VELOCITY as VELOCITY


def physx(sim):
    """Select Kit PhysX explicitly. The 3.1 default can select Newton."""
    if not LAB3:
        return sim.physx
    from isaaclab_isaacsim.physics import PhysxCfg

    if not isinstance(sim.physics, PhysxCfg):
        sim.physics = PhysxCfg()
    # Match 2.3 integration. DexEngine's parking check expects semi-implicit
    # Euler displacement with the object's explicit gravity wrench.
    sim.physics.enable_external_forces_every_iteration = False
    return sim.physics


def articulation_type():
    """Lab 3 factories instantiate a backend subclass of the common base."""
    if LAB3:
        from isaaclab.assets.articulation.base_articulation import BaseArticulation

        return BaseArticulation
    from isaaclab.assets import Articulation

    return Articulation


def env_prim_path(path: str, index: int = 0) -> str:
    """Resolve an environment-relative USD path for one replay frame in a tiled batch."""
    root = f"/World/envs/env_{index}"
    for prefix in ("{ENV_REGEX_NS}", "/World/envs/env_.*", "/World/envs/env_[^/]+", "/World/envs/env_0"):
        if path == prefix or path.startswith(prefix + "/"):
            return root + path[len(prefix) :]
    return path


def _pump_kit_rtx():
    from isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils import ensure_isaac_rtx_render_update

    ensure_isaac_rtx_render_update(force=True)


def render_cameras(sim, cameras, warmup: int):
    """Capture the replay state without advancing simulation time or sensor clocks.

    3.1 caches captures until the sensor clock advances. Playback writes new
    poses at dt=0, so explicitly invalidate the active cameras for every frame.
    A headless render can defer its Kit update until sensor readout. Pump each
    warmup generation and group all views into one capture for the last one.
    """
    for _ in range(int(warmup)):
        sim.render()
        if LAB3:
            _pump_kit_rtx()
    sim.render()
    if not LAB3:
        for camera in cameras:
            camera.update(0.0, force_recompute=True)
        return
    for camera in cameras:
        camera._invalidate_buffers()
    if cameras:
        cameras[0].update_batch(cameras, dt=0.0)


def render_product_paths(camera):
    """The pinned Kit RTX renderer owns a single tiled render product in Lab 3.1."""
    if not LAB3:
        return camera.render_product_paths
    # Camera no longer exposes the paths publicly. Keep this backend dependency
    # here and fail closed if the renderer changes or the product is not ready.
    product = getattr(getattr(camera, "_render_data", None), "render_product", None)
    path = getattr(product, "path", None)
    if not path:
        raise RuntimeError("Expected an initialized Isaac RTX camera render product")
    return (str(path),)


def contact_glob(expression):
    """Normalize Lab's environment regex to the PhysX glob used by contact checks."""
    return str(expression).replace("/env_[^/]+/", "/env_*/").replace(".*", "*")


def contact_sensor_type():
    if LAB3:
        from isaaclab.sensors.contact_sensor.base_contact_sensor import BaseContactSensor

        return BaseContactSensor
    from isaaclab.sensors import ContactSensor

    return ContactSensor


def invalidate_reset_contacts(scene, env_ids):
    """Match 2.3 sensor reads between reset and the next physics step.

    Lab 3.1 keeps cleared data until the clock advances. The first replay
    frame and final rows of reset environments also read PhysX directly.
    Mark only the reset rows as due, without ticking clocks or touching RGB.
    """
    if not LAB3:
        return
    sensor_type = contact_sensor_type()
    mask = None
    for sensor in scene.sensors.values():
        if isinstance(sensor, sensor_type):
            if mask is None:
                mask = sensor._resolve_indices_and_mask(env_ids)
            sensor._invalidate_buffers(mask)


def adapt_willow_scale(scene):
    """Call once after apply_desk_top. Lab 3.1 already converts the Willow asset from cm to m."""
    desk = getattr(scene, "desk", None)
    if LAB3 and desk is not None:
        from dexengine.core.desk import DESK_VISUAL_UNIT

        desk.spawn.scale = tuple(axis / DESK_VISUAL_UNIT for axis in desk.spawn.scale)


def to_lab(q):
    if not LAB3:
        return q
    if isinstance(q, (tuple, list)):
        return (*q[1:], q[0])
    return q.roll(-1, dims=-1)


def from_lab(q):
    return q.roll(1, dims=-1) if LAB3 else q


def body_quat(asset, body_ids, *, env_ids=slice(None), link=True):
    """Select before converting XYZW to WXYZ. Some robots have hundreds of links."""
    raw = asset.data
    q = raw.body_link_quat_w if link else raw.body_quat_w
    return from_lab(getattr(q, "torch", q)[env_ids, body_ids])


def link_buffers(asset):
    """Unconverted Lab tensors for identity-based caches, plus the backend clock.

    Warp refreshes a view in place without incrementing PyTorch's version
    counter. A new physics timestamp must invalidate that view as well.
    """
    raw = asset.data
    pose, vel = raw.body_link_pose_w, raw.body_link_vel_w
    return getattr(pose, "torch", pose), getattr(vel, "torch", vel), getattr(raw, "_sim_timestamp", None)


def root_state_buffer(asset):
    """Backend state and timestamp for invariant tests and per-step caches. Quaternions are native."""
    raw = asset.data
    state = raw.root_state_w
    return getattr(state, "torch", state), getattr(raw, "_sim_timestamp", None)


def _pose(x, shift):
    if x.shape[-1] not in (7, 13):
        raise ValueError(f"Expected pose or root state, got shape {x.shape}")
    result = x.clone()
    result[..., 3:7] = x[..., 3:7].roll(shift, dims=-1)
    return result


def to_lab_pose(x):
    return _pose(x, -1) if LAB3 else x


def set_pose_command(controller, target, position=None, orientation=None):
    """Absolute IK can omit the current end-effector pose. Lab validates relative inputs."""
    current = to_lab(orientation) if orientation is not None else None
    controller.set_command(to_lab_pose(target), position, current)


_NORMAL = {
    "net_forces_w": "net_normal_forces_w",
    "net_forces_w_history": "net_normal_forces_w_history",
    "force_matrix_w": "normal_force_matrix_w",
    "force_matrix_w_history": "normal_force_matrix_w_history",
}


class _Lab3Data:
    """Read sensor and asset arrays without changing Lab's own buffers."""

    __slots__ = ("_raw",)

    def __init__(self, raw):
        self._raw = raw

    def __getattr__(self, field):
        value = getattr(self._raw, _NORMAL.get(field, field))
        value = getattr(value, "torch", value)
        if field == "output":
            return {key: getattr(chan, "torch", chan) for key, chan in value.items()}
        if value is None:
            return None
        if "_quat_" in field or field.startswith("quat_"):
            return from_lab(value)
        if "_pose_" in field or "_state_" in field or field == "default_root_state":
            return _pose(value, 1)
        return value


def data(asset):
    return _Lab3Data(asset.data) if LAB3 else asset.data


def implicit_actuator(cls, **kwargs):
    """Map solver limits separately from the actuator's own clipping limits."""
    for old, field in (("effort_limit_sim", EFFORT), ("velocity_limit_sim", VELOCITY)):
        if old in kwargs:
            kwargs[field] = kwargs.pop(old)
    return cls(**kwargs)


def _torch(value):
    """Wrap raw simulation-view output. PhysX transforms here already use XYZW in both versions."""
    import warp as wp

    if isinstance(value, tuple):
        return tuple(_torch(v) for v in value)
    if isinstance(value, wp.array):
        return wp.to_torch(value)
    return value


# Use the explicit 6.2 normal-only names on both sides of the force checks.
_NORMAL_VIEW = {
    "get_net_contact_forces": "get_net_normal_contact_forces",
    "get_contact_force_matrix": "get_normal_contact_force_matrix",
}


class _TorchView:
    """Adapt the Isaac Sim backend's Warp views for the existing tensor consumers."""

    def __init__(self, view):
        self.raw = view

    def __getattr__(self, name):
        func = getattr(self.raw, _NORMAL_VIEW.get(name, name))
        if name.startswith("get_"):

            def read(*args, **kwargs):
                return _torch(func(*args, **kwargs))

            return read
        if name.startswith("set_"):

            def write(values, indices):
                import warp as wp

                # CPU property APIs expect the full buffer and 32-bit row ids.
                return func(wp.from_torch(values.contiguous()), wp.from_torch(indices.int().contiguous()))

            return write
        if name == "create_rigid_contact_view":

            def create(*args, **kwargs):
                return _TorchView(func(*args, **kwargs))

            return create
        return func


def view(asset):
    return _TorchView(asset.root_view) if LAB3 else asset.root_physx_view


def simulation_view(env):
    if LAB3:
        return _TorchView(env.sim.backend_manager.get_physics_sim_view())
    from isaacsim.core.simulation_manager import SimulationManager

    return SimulationManager.get_physics_sim_view()
