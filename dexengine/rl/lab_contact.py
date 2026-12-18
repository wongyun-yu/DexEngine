"""Reuse a PhysX sample within a single Lab 3.1 contact sensor update."""

from isaaclab_isaacsim.sensors.contact_sensor.contact_sensor import ContactSensor


class StepContactSensor(ContactSensor):
    """Keep the per-physics-step fetch, including the contact-loss transient.

    Lab 3.1 fetches normal and friction buffers in update() and again from
    _update_buffers_impl() on the first lazy read. The second fetch can reuse
    the same PhysX views until another update, reset or explicit invalidation.
    Lab still runs its own mask, graph, history and timestamp handling.
    """

    _pending_sample = False
    _normal_only = False

    def _create_buffers(self):
        cfg = self.cfg
        # DexEngine's 2.3 contact contract uses normal forces. On 6.2,
        # request them explicitly and let Lab allocate its normal-only layout.
        # Other sensor modes retain all upstream data and sampling rules.
        self._normal_only = self._supports_total_contact_forces and not (
            cfg.history_length
            or cfg.update_period
            or cfg.track_pose
            or cfg.track_contact_points
            or cfg.track_friction_forces
            or cfg.track_air_time
            or cfg.debug_vis
        )
        if self._normal_only:
            self._supports_total_contact_forces = False
        super()._create_buffers()

    def _fetch_normal_forces(self):
        import warp as wp

        self._raise_if_graph_capturing()
        view = self.contact_view
        normal = view.get_net_normal_contact_forces(dt=self._sim_physics_dt)
        self._net_normal_forces_flat = self._checked_view(normal, self._net_normal_forces_flat, wp.vec3f)
        if self.cfg.filter_prim_paths_expr:
            matrix = view.get_normal_contact_force_matrix(dt=self._sim_physics_dt)
            self._normal_force_matrix_flat = self._checked_view(matrix, self._normal_force_matrix_flat, wp.vec3f)

    def update(self, dt, force_recompute=False):
        self._pending_sample = False
        super().update(dt, force_recompute=force_recompute)

    def reset(self, env_ids=None, env_mask=None):
        self._pending_sample = False
        super().reset(env_ids=env_ids, env_mask=env_mask)

    def _invalidate_buffers(self, env_mask=None):
        self._pending_sample = False
        super()._invalidate_buffers(env_mask)

    def _invalidate_initialize_callback(self, event):
        self._pending_sample = False
        super()._invalidate_initialize_callback(event)

    def _fetch_physx_buffers(self, include_pose=True):
        if include_pose and self._pending_sample:
            self._pending_sample = False
            return
        if self._normal_only:
            self._fetch_normal_forces()
        else:
            super()._fetch_physx_buffers(include_pose=include_pose)
        # A per-step sample excludes poses, which must still be fetched on demand.
        self._pending_sample = not include_pose and not self.cfg.track_pose
