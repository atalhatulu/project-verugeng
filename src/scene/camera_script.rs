//! Dynamic `CameraNode` and scriptable `CameraScript` rig with single `active_camera_id` authority.

use glam::Vec3;

#[derive(Debug, Clone)]
pub enum ScriptCommand {
    SetCameraTransform {
        camera_id: u32,
        position: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
        fov_y_deg: f32,
    },
    SetActiveCamera(Option<u32>),
    LogEvent(String),
}

#[derive(Debug, Default, Clone)]
pub struct ScriptCommandBuffer {
    commands: Vec<ScriptCommand>,
}

impl ScriptCommandBuffer {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
        }
    }

    pub fn push(&mut self, cmd: ScriptCommand) {
        self.commands.push(cmd);
    }

    pub fn drain(&mut self) -> impl Iterator<Item = ScriptCommand> + '_ {
        self.commands.drain(..)
    }

    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}

#[derive(Debug, Clone)]
pub enum CameraScript {
    Static,
    Orbit {
        target: Vec3,
        radius: f32,
        height: f32,
        speed_rad_s: f32,
        angle_rad: f32,
    },
    FollowBody {
        entity_name: String,
        offset: Vec3,
        smoothing: f32,
    },
    Path {
        points: Vec<Vec3>,
        speed_m_s: f32,
        loop_mode: bool,
        progress: f32,
    },
}

impl CameraScript {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Static => "Static",
            Self::Orbit { .. } => "Orbit",
            Self::FollowBody { .. } => "FollowBody",
            Self::Path { .. } => "Path",
        }
    }

    pub fn on_attach(
        &mut self,
        camera_id: u32,
        _node_pos: Vec3,
        _ctx: &CameraScriptCtx<'_>,
        cmd: &mut ScriptCommandBuffer,
    ) {
        match self {
            Self::Static => {}
            Self::Orbit {
                target,
                radius,
                height,
                speed_rad_s,
                angle_rad,
            } => {
                if !target.is_finite() {
                    *target = Vec3::ZERO;
                }
                *radius = if radius.is_finite() {
                    radius.clamp(0.5, 200.0)
                } else {
                    6.0
                };
                *height = if height.is_finite() {
                    height.clamp(-50.0, 100.0)
                } else {
                    2.0
                };
                *speed_rad_s = if speed_rad_s.is_finite() {
                    speed_rad_s.clamp(-10.0, 10.0)
                } else {
                    0.5
                };
                if !angle_rad.is_finite() {
                    *angle_rad = 0.0;
                }
            }
            Self::FollowBody {
                offset, smoothing, ..
            } => {
                if !offset.is_finite() {
                    *offset = Vec3::new(0.0, 2.0, 5.0);
                }
                *smoothing = if smoothing.is_finite() {
                    smoothing.clamp(0.5, 20.0)
                } else {
                    5.0
                };
            }
            Self::Path {
                points,
                speed_m_s,
                progress,
                ..
            } => {
                points.retain(|p| p.is_finite());
                *speed_m_s = if speed_m_s.is_finite() {
                    speed_m_s.clamp(0.0, 50.0)
                } else {
                    2.0
                };
                if !progress.is_finite() {
                    *progress = 0.0;
                }
            }
        }
        cmd.push(ScriptCommand::LogEvent(format!(
            "attach:{camera_id}:{}",
            self.label()
        )));
    }

    pub fn on_detach(&mut self, camera_id: u32, cmd: &mut ScriptCommandBuffer) {
        cmd.push(ScriptCommand::LogEvent(format!(
            "detach:{camera_id}:{}",
            self.label()
        )));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn on_update_queued(
        &mut self,
        camera_id: u32,
        pos: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
        fov_y_deg: f32,
        ctx: &CameraScriptCtx<'_>,
        dt_sec: f32,
        cmd: &mut ScriptCommandBuffer,
    ) {
        if !dt_sec.is_finite() || dt_sec < 0.0 {
            return;
        }
        let mut next_pos = pos;
        let mut next_yaw = yaw_rad;
        let mut next_pitch = pitch_rad;
        self.on_update(&mut next_pos, &mut next_yaw, &mut next_pitch, ctx, dt_sec);
        let safe_fov = if fov_y_deg.is_finite() {
            fov_y_deg.clamp(25.0, 110.0)
        } else {
            60.0
        };
        if next_pos.is_finite() && next_yaw.is_finite() && next_pitch.is_finite() {
            cmd.push(ScriptCommand::SetCameraTransform {
                camera_id,
                position: next_pos,
                yaw_rad: next_yaw,
                pitch_rad: next_pitch,
                fov_y_deg: safe_fov,
            });
        }
    }

    pub fn on_update(
        &mut self,
        pos: &mut Vec3,
        yaw_rad: &mut f32,
        pitch_rad: &mut f32,
        ctx: &CameraScriptCtx<'_>,
        dt_sec: f32,
    ) {
        let dt = dt_sec.clamp(0.0, 0.05);
        match self {
            Self::Static => {}
            Self::Orbit {
                target,
                radius,
                height,
                speed_rad_s,
                angle_rad,
            } => {
                *angle_rad = (*angle_rad + *speed_rad_s * dt).rem_euclid(std::f32::consts::TAU);
                let r = (*radius).max(0.5);
                let next_pos = Vec3::new(
                    target.x + r * angle_rad.sin(),
                    target.y + *height,
                    target.z + r * angle_rad.cos(),
                );
                if next_pos.is_finite() {
                    *pos = next_pos;
                    look_at(*pos, *target, yaw_rad, pitch_rad);
                }
            }
            Self::FollowBody {
                entity_name,
                offset,
                smoothing,
            } => {
                if let Some(target) = ctx.find_position(entity_name) {
                    let desired = target + *offset;
                    let alpha = (1.0 - (-(*smoothing).max(0.5) * dt).exp()).clamp(0.0, 1.0);
                    let next_pos = pos.lerp(desired, alpha);
                    if next_pos.is_finite() {
                        *pos = next_pos;
                        look_at(*pos, target, yaw_rad, pitch_rad);
                    }
                }
            }
            Self::Path {
                points,
                speed_m_s,
                loop_mode,
                progress,
            } => {
                if points.len() < 2 {
                    if let Some(&p) = points.first()
                        && p.is_finite()
                    {
                        *pos = p;
                    }
                    return;
                }
                let seg_count = if *loop_mode {
                    points.len()
                } else {
                    points.len() - 1
                };
                *progress += (*speed_m_s).max(0.0) * dt * 0.25;
                if *loop_mode {
                    *progress = progress.rem_euclid(seg_count as f32);
                } else {
                    *progress = progress.clamp(0.0, seg_count as f32);
                }
                let (idx, next_idx, frac) = if !*loop_mode && *progress >= seg_count as f32 {
                    (points.len() - 2, points.len() - 1, 1.0)
                } else {
                    let i = (progress.floor() as usize).min(seg_count - 1);
                    let ni = if *loop_mode {
                        (i + 1) % points.len()
                    } else {
                        (i + 1).min(points.len() - 1)
                    };
                    (i, ni, progress.fract())
                };
                let next_pos = points[idx].lerp(points[next_idx], frac);
                if next_pos.is_finite() {
                    *pos = next_pos;
                    let look_target = points[next_idx];
                    if (look_target - *pos).length_squared() > 1e-4 {
                        look_at(*pos, look_target, yaw_rad, pitch_rad);
                    }
                }
            }
        }
    }
}

fn look_at(pos: Vec3, target: Vec3, yaw_rad: &mut f32, pitch_rad: &mut f32) {
    let dir = (target - pos).normalize_or_zero();
    if dir.length_squared() > 1e-6 && dir.is_finite() {
        *yaw_rad = dir.x.atan2(-dir.z);
        *pitch_rad = dir.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
    }
}

pub struct CameraScriptCtx<'a> {
    pub entities: &'a [(String, Vec3)],
}

impl<'a> CameraScriptCtx<'a> {
    pub fn find_position(&self, name: &str) -> Option<Vec3> {
        self.entities
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| *p)
    }
}

#[derive(Debug, Clone)]
pub struct CameraNode {
    pub id: u32,
    pub name: String,
    pub position: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub fov_y_deg: f32,
    pub active: bool,
    pub script: CameraScript,
}

#[derive(Debug, Clone)]
pub struct CameraRig {
    pub nodes: Vec<CameraNode>,
    pub active_camera_id: Option<u32>,
    pub script_playing: bool,
    pub auto_make_main: bool,
    pub attach_count: u32,
    pub detach_count: u32,
    next_id: u32,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            active_camera_id: None,
            script_playing: false,
            auto_make_main: true,
            attach_count: 0,
            detach_count: 0,
            next_id: 1,
        }
    }
}

impl CameraRig {
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.active_camera_id = None;
        self.script_playing = false;
    }

    pub fn add_camera(
        &mut self,
        name: impl Into<String>,
        position: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
        fov_y_deg: f32,
        script: CameraScript,
    ) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.push(CameraNode {
            id,
            name: name.into(),
            position: if position.is_finite() {
                position
            } else {
                Vec3::ZERO
            },
            yaw_rad: if yaw_rad.is_finite() { yaw_rad } else { 0.0 },
            pitch_rad: if pitch_rad.is_finite() {
                pitch_rad.clamp(-1.55, 1.55)
            } else {
                0.0
            },
            fov_y_deg: if fov_y_deg.is_finite() {
                fov_y_deg.clamp(25.0, 110.0)
            } else {
                60.0
            },
            active: false,
            script,
        });
        if self.auto_make_main || self.active_camera_id.is_none() {
            self.set_active(Some(id));
        }
        id
    }

    /// Guarantees every scene has a Main Camera node.
    pub fn ensure_default_camera(
        &mut self,
        position: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
        fov_y_deg: f32,
    ) -> u32 {
        if self.nodes.is_empty() {
            let id = self.add_camera(
                "Main Camera",
                position,
                yaw_rad,
                pitch_rad,
                fov_y_deg,
                CameraScript::Static,
            );
            self.set_active(Some(id));
            return id;
        }
        if self.active_camera_id.is_none() {
            let first = self.nodes[0].id;
            self.set_active(Some(first));
            return first;
        }
        self.active_camera_id.unwrap()
    }

    /// Single-authority camera selection: only `id` has `active == true`.
    pub fn set_active(&mut self, id: Option<u32>) {
        self.active_camera_id = id.filter(|target| self.nodes.iter().any(|n| n.id == *target));
        for node in &mut self.nodes {
            node.active = Some(node.id) == self.active_camera_id;
        }
    }

    pub fn active_node(&self) -> Option<&CameraNode> {
        let id = self.active_camera_id?;
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn active_node_mut(&mut self) -> Option<&mut CameraNode> {
        let id = self.active_camera_id?;
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn remove_camera(&mut self, id: u32) -> bool {
        let Some(pos) = self.nodes.iter().position(|n| n.id == id) else {
            return false;
        };
        let mut buf = ScriptCommandBuffer::new();
        self.nodes[pos].script.on_detach(id, &mut buf);
        self.nodes.remove(pos);
        self.apply_command_buffer(&mut buf);
        if self.active_camera_id == Some(id) {
            let next = self.nodes.first().map(|n| n.id);
            self.set_active(next);
            if next.is_none() {
                self.script_playing = false;
            }
        }
        true
    }

    pub fn attach_script(
        &mut self,
        id: u32,
        mut script: CameraScript,
        ctx: &CameraScriptCtx<'_>,
    ) -> bool {
        let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) else {
            return false;
        };
        let mut buf = ScriptCommandBuffer::new();
        node.script.on_detach(id, &mut buf);
        script.on_attach(id, node.position, ctx, &mut buf);
        node.script = script;
        self.apply_command_buffer(&mut buf);
        true
    }

    pub fn detach_script(&mut self, id: u32) -> bool {
        let Some(node) = self.nodes.iter_mut().find(|n| n.id == id) else {
            return false;
        };
        let mut buf = ScriptCommandBuffer::new();
        node.script.on_detach(id, &mut buf);
        node.script = CameraScript::Static;
        self.apply_command_buffer(&mut buf);
        if self.active_camera_id == Some(id) {
            self.script_playing = false;
        }
        true
    }

    /// True when a non-Static active script node owns the camera (Fly input must yield).
    pub fn is_script_controlling(&self) -> bool {
        self.script_playing
            && self.active_camera_id.is_some()
            && !matches!(
                self.active_node().map(|n| &n.script),
                Some(CameraScript::Static) | None
            )
    }

    pub fn apply_command_buffer(&mut self, buf: &mut ScriptCommandBuffer) {
        for cmd in buf.drain() {
            match cmd {
                ScriptCommand::SetCameraTransform {
                    camera_id,
                    position,
                    yaw_rad,
                    pitch_rad,
                    fov_y_deg,
                } => {
                    if !position.is_finite() || !yaw_rad.is_finite() || !pitch_rad.is_finite() {
                        continue;
                    }
                    if let Some(node) = self.nodes.iter_mut().find(|n| n.id == camera_id) {
                        node.position = position;
                        node.yaw_rad = yaw_rad;
                        node.pitch_rad = pitch_rad;
                        node.fov_y_deg = if fov_y_deg.is_finite() {
                            fov_y_deg.clamp(25.0, 110.0)
                        } else {
                            60.0
                        };
                    }
                }
                ScriptCommand::SetActiveCamera(id) => {
                    self.set_active(id);
                }
                ScriptCommand::LogEvent(ev) => {
                    if ev.starts_with("attach:") {
                        self.attach_count = self.attach_count.saturating_add(1);
                    } else if ev.starts_with("detach:") {
                        self.detach_count = self.detach_count.saturating_add(1);
                    }
                }
            }
        }
    }

    pub fn step(
        &mut self,
        ctx: &CameraScriptCtx<'_>,
        dt_sec: f32,
    ) -> Option<(Vec3, f32, f32, f32)> {
        if !self.is_script_controlling() {
            return None;
        }
        let id = self.active_camera_id?;
        let mut buf = ScriptCommandBuffer::new();
        {
            let node = self.nodes.iter_mut().find(|n| n.id == id)?;
            let (pos, yaw, pitch, fov) =
                (node.position, node.yaw_rad, node.pitch_rad, node.fov_y_deg);
            node.script
                .on_update_queued(id, pos, yaw, pitch, fov, ctx, dt_sec, &mut buf);
        }
        self.apply_command_buffer(&mut buf);
        let node = self.active_node()?;
        if !node.position.is_finite() || !node.yaw_rad.is_finite() || !node.pitch_rad.is_finite() {
            return None;
        }
        Some((
            node.position,
            node.yaw_rad,
            node.pitch_rad,
            node.fov_y_deg.clamp(25.0, 110.0).to_radians(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_script_rotates_around_target_with_zero_nans() {
        let mut rig = CameraRig::default();
        let id = rig.add_camera(
            "OrbitCam",
            Vec3::new(0.0, 3.0, 6.0),
            0.0,
            0.0,
            60.0,
            CameraScript::Orbit {
                target: Vec3::ZERO,
                radius: 6.0,
                height: 2.0,
                speed_rad_s: 1.0,
                angle_rad: 0.0,
            },
        );
        rig.set_active(Some(id));
        rig.script_playing = true;
        let ctx = CameraScriptCtx { entities: &[] };
        let start = rig.active_node().unwrap().position;
        let mut last = start;
        for _ in 0..30 {
            let (p, yaw, pitch, _) = rig.step(&ctx, 1.0 / 60.0).unwrap();
            assert!(p.is_finite() && yaw.is_finite() && pitch.is_finite());
            last = p;
        }
        assert!((last - start).length() > 0.5);
    }

    #[test]
    fn follow_body_tracks_entity_and_single_active_authority() {
        let mut rig = CameraRig::default();
        let a = rig.add_camera("CamA", Vec3::ZERO, 0.0, 0.0, 60.0, CameraScript::Static);
        let b = rig.add_camera(
            "CamB",
            Vec3::new(0.0, 2.0, 5.0),
            0.0,
            0.0,
            60.0,
            CameraScript::FollowBody {
                entity_name: "target_box".into(),
                offset: Vec3::new(0.0, 2.0, 5.0),
                smoothing: 10.0,
            },
        );
        rig.set_active(Some(b));
        assert!(!rig.nodes[0].active && rig.nodes[1].active);
        rig.set_active(Some(a));
        assert!(rig.nodes[0].active && !rig.nodes[1].active);
        rig.set_active(Some(b));
        rig.script_playing = true;

        let ents = vec![("target_box".to_string(), Vec3::new(10.0, 1.0, -4.0))];
        let ctx = CameraScriptCtx { entities: &ents };
        for _ in 0..60 {
            let _ = rig.step(&ctx, 1.0 / 60.0);
        }
        let pos = rig.active_node().unwrap().position;
        assert!(pos.is_finite());
        assert!((pos - Vec3::new(10.0, 3.0, 1.0)).length() < 0.25);
    }

    #[test]
    fn path_script_advances_and_loops_cleanly() {
        let mut rig = CameraRig::default();
        let id = rig.add_camera(
            "PathCam",
            Vec3::ZERO,
            0.0,
            0.0,
            60.0,
            CameraScript::Path {
                points: vec![Vec3::new(0.0, 2.0, 0.0), Vec3::new(10.0, 2.0, 0.0)],
                speed_m_s: 4.0,
                loop_mode: true,
                progress: 0.0,
            },
        );
        rig.set_active(Some(id));
        rig.script_playing = true;
        let ctx = CameraScriptCtx { entities: &[] };
        let mut moved = false;
        for _ in 0..120 {
            let (p, yaw, pitch, _) = rig.step(&ctx, 1.0 / 60.0).unwrap();
            assert!(p.is_finite() && yaw.is_finite() && pitch.is_finite());
            if p.x > 1.0 {
                moved = true;
            }
        }
        assert!(moved);
    }

    #[test]
    fn auto_make_main_and_ensure_default_camera() {
        let mut rig = CameraRig::default();
        let main_id = rig.ensure_default_camera(Vec3::new(0.0, 2.0, 6.0), 0.0, 0.0, 60.0);
        assert_eq!(rig.active_camera_id, Some(main_id));
        assert!(rig.nodes[0].active);

        // auto_make_main defaults to true: new camera automatically becomes Main.
        let cam2 = rig.add_camera(
            "Cam 2",
            Vec3::new(4.0, 2.0, 4.0),
            0.0,
            0.0,
            50.0,
            CameraScript::Static,
        );
        assert_eq!(rig.active_camera_id, Some(cam2));
        assert!(!rig.nodes[0].active && rig.nodes[1].active);

        // When disabled, adding a camera preserves the existing Main Camera.
        rig.auto_make_main = false;
        let _cam3 = rig.add_camera(
            "Cam 3",
            Vec3::new(-4.0, 2.0, 4.0),
            0.0,
            0.0,
            50.0,
            CameraScript::Static,
        );
        assert_eq!(rig.active_camera_id, Some(cam2));
    }

    #[test]
    fn orbit_and_waypoints_advance_via_command_buffer_with_lifecycle_hooks() {
        let mut rig = CameraRig::default();
        let id = rig.add_camera(
            "ScriptCam",
            Vec3::new(0.0, 2.0, 6.0),
            0.0,
            0.0,
            180.0,
            CameraScript::Static,
        );
        let ctx = CameraScriptCtx { entities: &[] };

        assert!(rig.attach_script(
            id,
            CameraScript::Orbit {
                target: Vec3::ZERO,
                radius: 6.0,
                height: 2.0,
                speed_rad_s: 1.0,
                angle_rad: 0.0,
            },
            &ctx,
        ));
        assert_eq!(rig.attach_count, 1);
        assert_eq!(rig.detach_count, 1);

        rig.script_playing = true;
        // NaN dt must be ignored safely.
        assert!(rig.step(&ctx, f32::NAN).is_some());
        let p0 = rig.active_node().unwrap().position;
        for _ in 0..20 {
            let (p, yaw, pitch, fov_rad) = rig.step(&ctx, 1.0 / 60.0).unwrap();
            assert!(p.is_finite() && yaw.is_finite() && pitch.is_finite());
            assert!(fov_rad.to_degrees() <= 110.0 && fov_rad.to_degrees() >= 25.0);
        }
        assert!((rig.active_node().unwrap().position - p0).length() > 0.2);

        assert!(rig.attach_script(
            id,
            CameraScript::Path {
                points: vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(8.0, 1.0, 0.0)],
                speed_m_s: 4.0,
                loop_mode: false,
                progress: 0.0,
            },
            &ctx,
        ));
        assert_eq!(rig.attach_count, 2);
        assert_eq!(rig.detach_count, 2);
        for _ in 0..30 {
            let _ = rig.step(&ctx, 1.0 / 60.0);
        }
        assert!(rig.active_node().unwrap().position.x > 1.0);

        assert!(rig.detach_script(id));
        assert_eq!(rig.detach_count, 3);
        assert!(!rig.is_script_controlling());
    }

    #[test]
    fn fly_mode_handoff_and_remove_camera_preserve_single_authority() {
        let mut rig = CameraRig::default();
        let a = rig.add_camera(
            "CamA",
            Vec3::new(0.0, 2.0, 5.0),
            0.1,
            -0.1,
            60.0,
            CameraScript::Static,
        );
        let b = rig.add_camera(
            "CamB",
            Vec3::new(4.0, 2.0, 5.0),
            0.0,
            0.0,
            60.0,
            CameraScript::Orbit {
                target: Vec3::ZERO,
                radius: 5.0,
                height: 2.0,
                speed_rad_s: 0.8,
                angle_rad: 0.0,
            },
        );
        rig.set_active(Some(b));
        rig.script_playing = true;
        assert!(rig.is_script_controlling());

        let before = rig.active_node().unwrap().position;
        assert!(rig.detach_script(b));
        // Handoff to Fly preserves pose without snapping or jitter.
        assert_eq!(rig.active_node().unwrap().position, before);
        assert!(!rig.is_script_controlling());

        // Removing active camera falls back cleanly to remaining camera.
        assert!(rig.remove_camera(b));
        assert_eq!(rig.active_camera_id, Some(a));
        assert_eq!(rig.nodes.iter().filter(|n| n.active).count(), 1);
    }

    #[test]
    fn detach_and_stop_script_preserve_fly_forward_alignment() {
        let mut rig = CameraRig::default();
        let target = Vec3::new(0.0, 0.8, 0.0);
        let id = rig.add_camera(
            "OrbitCam",
            Vec3::new(0.0, 2.8, 7.0),
            0.0,
            0.0,
            60.0,
            CameraScript::Orbit {
                target,
                radius: 7.0,
                height: 2.8,
                speed_rad_s: 0.7,
                angle_rad: 0.0,
            },
        );
        rig.set_active(Some(id));
        rig.script_playing = true;

        let mut cam = crate::scene::camera::FreeCamera::default();
        let ctx = CameraScriptCtx { entities: &[] };
        for _ in 0..30 {
            let (p, yaw, pitch, fov) = rig.step(&ctx, 1.0 / 60.0).unwrap();
            cam.position = p;
            cam.yaw_rad = yaw;
            cam.pitch_rad = pitch;
            cam.fov_y_rad = fov;
        }
        let to_target = (target - cam.position).normalize();
        assert!(cam.forward().dot(to_target) > 0.999);

        let fwd_before = cam.forward();
        let yaw_before = cam.yaw_rad;
        let pitch_before = cam.pitch_rad;

        // Stop Script path.
        rig.script_playing = false;
        assert!(!rig.is_script_controlling());
        assert!(rig.step(&ctx, 1.0 / 60.0).is_none());
        cam.rotate(0.0, 0.0);
        assert!((cam.forward() - fwd_before).length() < 1e-6);
        assert_eq!(cam.yaw_rad, yaw_before);
        assert_eq!(cam.pitch_rad, pitch_before);

        // Detach Script path.
        rig.script_playing = true;
        assert!(rig.detach_script(id));
        assert!(!rig.is_script_controlling());
        assert!(rig.step(&ctx, 1.0 / 60.0).is_none());
        cam.rotate(0.0, 0.0);
        assert!((cam.forward() - fwd_before).length() < 1e-6);
        assert_eq!(cam.yaw_rad, yaw_before);
        assert_eq!(cam.pitch_rad, pitch_before);
    }

    #[test]
    fn follow_target_fov_and_command_buffer_camera_switch() {
        let mut rig = CameraRig::default();
        let cam_a = rig.add_camera(
            "FollowCam",
            Vec3::new(0.0, 2.0, 6.0),
            0.0,
            0.0,
            55.0,
            CameraScript::Static,
        );
        let cam_b = rig.add_camera(
            "OrbitCam",
            Vec3::new(0.0, 3.0, 7.0),
            0.0,
            0.0,
            72.0,
            CameraScript::Orbit {
                target: Vec3::ZERO,
                radius: 7.0,
                height: 3.0,
                speed_rad_s: 0.6,
                angle_rad: 0.0,
            },
        );
        rig.set_active(Some(cam_a));

        let ents = vec![("center_marker".to_string(), Vec3::new(3.0, 0.5, -2.0))];
        let ctx = CameraScriptCtx { entities: &ents };
        assert!(rig.attach_script(
            cam_a,
            CameraScript::FollowBody {
                entity_name: "center_marker".into(),
                offset: Vec3::new(0.0, 2.0, 4.0),
                smoothing: 12.0,
            },
            &ctx,
        ));
        let attach_before = rig.attach_count;
        assert!(attach_before >= 1);

        rig.script_playing = true;
        let mut last_fov_rad = 0.0;
        for _ in 0..45 {
            let (p, yaw, pitch, fov_rad) = rig.step(&ctx, 1.0 / 60.0).unwrap();
            assert!(p.is_finite() && yaw.is_finite() && pitch.is_finite() && fov_rad.is_finite());
            last_fov_rad = fov_rad;
        }
        let follow_pos = rig.active_node().unwrap().position;
        assert!((follow_pos - Vec3::new(3.0, 2.5, 2.0)).length() < 0.25);
        assert!((last_fov_rad.to_degrees() - 55.0).abs() < 1e-3);

        // Queue FOV transition, camera switch, and LogEvent via ScriptCommandBuffer.
        let mut buf = ScriptCommandBuffer::new();
        buf.push(ScriptCommand::SetCameraTransform {
            camera_id: cam_a,
            position: follow_pos,
            yaw_rad: 0.1,
            pitch_rad: -0.1,
            fov_y_deg: 82.0,
        });
        buf.push(ScriptCommand::SetActiveCamera(Some(cam_b)));
        buf.push(ScriptCommand::LogEvent("attach:switch".into()));
        rig.apply_command_buffer(&mut buf);

        assert_eq!(
            rig.nodes.iter().find(|n| n.id == cam_a).unwrap().fov_y_deg,
            82.0
        );
        assert_eq!(rig.active_camera_id, Some(cam_b));
        assert_eq!(rig.nodes.iter().filter(|n| n.active).count(), 1);
        assert_eq!(rig.attach_count, attach_before + 1);
    }

    #[test]
    fn static_script_does_not_block_fly_and_non_loop_path_ends_at_last_point() {
        let mut rig = CameraRig::default();
        let s_id = rig.add_camera(
            "StaticCam",
            Vec3::ZERO,
            0.0,
            0.0,
            60.0,
            CameraScript::Static,
        );
        rig.set_active(Some(s_id));
        rig.script_playing = true;
        assert!(!rig.is_script_controlling());

        let p0 = Vec3::new(0.0, 1.0, 0.0);
        let p1 = Vec3::new(10.0, 3.0, -4.0);
        let p_id = rig.add_camera(
            "OneWayPath",
            p0,
            0.0,
            0.0,
            60.0,
            CameraScript::Path {
                points: vec![p0, p1],
                speed_m_s: 20.0,
                loop_mode: false,
                progress: 0.0,
            },
        );
        rig.set_active(Some(p_id));
        rig.script_playing = true;
        assert!(rig.is_script_controlling());

        let ctx = CameraScriptCtx { entities: &[] };
        for _ in 0..120 {
            let _ = rig.step(&ctx, 1.0 / 60.0);
        }
        let end_pos = rig.active_node().unwrap().position;
        assert!(
            (end_pos - p1).length() < 1e-3,
            "expected end at {p1:?}, got {end_pos:?}"
        );
    }
}
