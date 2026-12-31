//! Dynamic `CameraNode` and scriptable `CameraScript` rig with single `active_camera_id` authority.

use glam::Vec3;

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
                let idx = (progress.floor() as usize).min(seg_count - 1);
                let next_idx = if *loop_mode {
                    (idx + 1) % points.len()
                } else {
                    (idx + 1).min(points.len() - 1)
                };
                let frac = progress.fract();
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
        *pitch_rad = dir.y.clamp(-1.0, 1.0).asin();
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
    next_id: u32,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            active_camera_id: None,
            script_playing: false,
            auto_make_main: true,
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
            position,
            yaw_rad,
            pitch_rad,
            fov_y_deg: fov_y_deg.clamp(25.0, 110.0),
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

    pub fn step(
        &mut self,
        ctx: &CameraScriptCtx<'_>,
        dt_sec: f32,
    ) -> Option<(Vec3, f32, f32, f32)> {
        if !self.script_playing {
            return None;
        }
        let id = self.active_camera_id?;
        let node = self.nodes.iter_mut().find(|n| n.id == id)?;
        node.script
            .on_update(&mut node.position, &mut node.yaw_rad, &mut node.pitch_rad, ctx, dt_sec);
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
        let cam2 = rig.add_camera("Cam 2", Vec3::new(4.0, 2.0, 4.0), 0.0, 0.0, 50.0, CameraScript::Static);
        assert_eq!(rig.active_camera_id, Some(cam2));
        assert!(!rig.nodes[0].active && rig.nodes[1].active);

        // When disabled, adding a camera preserves the existing Main Camera.
        rig.auto_make_main = false;
        let _cam3 = rig.add_camera("Cam 3", Vec3::new(-4.0, 2.0, 4.0), 0.0, 0.0, 50.0, CameraScript::Static);
        assert_eq!(rig.active_camera_id, Some(cam2));
    }
}
