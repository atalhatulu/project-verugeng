//! Oriented box collision for Play mode (`Cube` and `Plane` only; `Sphere` excluded by design).
//! Zero GPU dependencies.

use glam::{Mat4, Vec3};

use super::asset::PrimitiveKind;
use super::runtime::RuntimeScene;

pub const PLAYER_RADIUS_M: f32 = 0.35;
pub const PLAYER_HEIGHT_M: f32 = 1.75;
pub const STEP_HEIGHT_M: f32 = 0.45;
pub const MAX_SUBSTEP_DIST_M: f32 = 0.15;

#[derive(Debug, Clone, Copy)]
pub struct BoxCollider {
    pub local_to_world: Mat4,
    pub world_to_local: Mat4,
    pub local_center: Vec3,
    pub half_extents: Vec3,
}

impl BoxCollider {
    fn from_world(world: Mat4, local_center: Vec3, half_extents: Vec3) -> Option<Self> {
        if world.determinant().abs() <= 1e-8 {
            return None;
        }
        Some(Self {
            local_to_world: world,
            world_to_local: world.inverse(),
            local_center,
            half_extents,
        })
    }

    /// World-space top Y of the box at a given horizontal point `(wx, wz)`, if inside XZ footprint.
    fn top_y_at(&self, wx: f32, wz: f32, radius: f32, ref_y: f32) -> Option<f32> {
        let lp = self
            .world_to_local
            .transform_point3(Vec3::new(wx, ref_y, wz))
            - self.local_center;
        // Approximate local horizontal margin using inverse axis lengths.
        let sx = self.world_to_local.x_axis.truncate().length();
        let sz = self.world_to_local.z_axis.truncate().length();
        let margin_x = radius * sx;
        let margin_z = radius * sz;
        if lp.x.abs() <= self.half_extents.x + margin_x
            && lp.z.abs() <= self.half_extents.z + margin_z
        {
            let top_local = Vec3::new(
                lp.x.clamp(-self.half_extents.x, self.half_extents.x),
                self.half_extents.y,
                lp.z.clamp(-self.half_extents.z, self.half_extents.z),
            ) + self.local_center;
            Some(self.local_to_world.transform_point3(top_local).y)
        } else {
            None
        }
    }

    /// Minimum horizontal push-out vector in world space if character overlaps the box side.
    fn horizontal_push_out(&self, feet: Vec3, radius: f32, step_height: f32) -> Option<Vec3> {
        let sample_y = feet.y + step_height + 0.25;
        let top_y = self.top_y_at(feet.x, feet.z, radius, sample_y)?;
        if top_y <= feet.y + step_height {
            // Low enough to step up or stand on top.
            return None;
        }
        let p_bottom = feet.y + 0.05;
        let p_top = feet.y + PLAYER_HEIGHT_M;
        let c_world = self.local_to_world.transform_point3(self.local_center);
        let up_half = self
            .local_to_world
            .transform_vector3(Vec3::new(0.0, self.half_extents.y, 0.0))
            .y
            .abs();
        let box_bottom = c_world.y - up_half;
        if p_top <= box_bottom || p_bottom >= top_y {
            return None;
        }

        let lp = self
            .world_to_local
            .transform_point3(Vec3::new(feet.x, sample_y, feet.z))
            - self.local_center;
        let sx = self.world_to_local.x_axis.truncate().length().max(1e-4);
        let sz = self.world_to_local.z_axis.truncate().length().max(1e-4);
        let ex = self.half_extents.x + radius * sx;
        let ez = self.half_extents.z + radius * sz;
        let pen_x = ex - lp.x.abs();
        let pen_z = ez - lp.z.abs();
        if pen_x <= 0.0 || pen_z <= 0.0 {
            return None;
        }
        let local_push = if pen_x < pen_z {
            Vec3::new(if lp.x >= 0.0 { pen_x } else { -pen_x }, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 0.0, if lp.z >= 0.0 { pen_z } else { -pen_z })
        };
        let mut world_push = self.local_to_world.transform_vector3(local_push);
        world_push.y = 0.0;
        Some(world_push)
    }
}

/// Collects oriented box colliders from alive, enabled, non-trigger, non-dynamic `Collider3D` nodes.
pub fn collect_box_colliders(runtime: &RuntimeScene) -> Vec<BoxCollider> {
    use crate::scene::asset::{BodyType, ColliderShape};
    let mut out = Vec::new();
    for (_h, col, mesh_opt, rb_opt, world) in runtime.iter_colliders() {
        if !col.enabled || col.is_trigger {
            continue;
        }
        if matches!(rb_opt, Some(rb) if rb.body_type == BodyType::Dynamic) {
            continue;
        }
        let box_col = match col.shape {
            ColliderShape::Auto => match mesh_opt {
                Some(PrimitiveKind::Cube) => {
                    BoxCollider::from_world(world, Vec3::ZERO, Vec3::splat(0.5))
                }
                Some(PrimitiveKind::Plane) => BoxCollider::from_world(
                    world,
                    Vec3::new(0.0, -0.04, 0.0),
                    Vec3::new(1.0, 0.04, 1.0),
                ),
                Some(PrimitiveKind::Sphere) | None => None,
            },
            ColliderShape::Box { half_extents } => {
                let he = Vec3::new(
                    half_extents[0].max(0.01),
                    half_extents[1].max(0.01),
                    half_extents[2].max(0.01),
                );
                BoxCollider::from_world(world, Vec3::ZERO, he)
            }
            ColliderShape::Sphere { radius } => {
                let r = radius.max(0.01);
                BoxCollider::from_world(world, Vec3::ZERO, Vec3::splat(r))
            }
        };
        if let Some(c) = box_col {
            out.push(c);
        }
    }
    out
}

/// Substepped character motion resolver against oriented `BoxCollider`s.
/// Returns `(resolved_feet_pos, landed_on_collider)`.
pub fn resolve_character_motion(
    old_feet: Vec3,
    desired_feet: Vec3,
    radius: f32,
    step_height: f32,
    colliders: &[BoxCollider],
) -> (Vec3, bool) {
    if colliders.is_empty() {
        return (desired_feet, false);
    }
    let delta = desired_feet - old_feet;
    let dist = delta.length();
    let steps = ((dist / MAX_SUBSTEP_DIST_M).ceil() as usize).clamp(1, 64);
    let step_delta = delta / (steps as f32);

    let mut cur = old_feet;
    let mut landed = false;

    for _ in 0..steps {
        let prev_y = cur.y;
        // 1. Horizontal step + step-up / side push-out.
        cur.x += step_delta.x;
        cur.z += step_delta.z;
        for c in colliders {
            if let Some(top_y) = c.top_y_at(cur.x, cur.z, radius, cur.y + 0.1)
                && top_y > cur.y
                && top_y <= cur.y + step_height
            {
                let horiz_overlap = c
                    .world_to_local
                    .transform_point3(Vec3::new(cur.x, top_y, cur.z))
                    - c.local_center;
                if horiz_overlap.x.abs() <= c.half_extents.x + 0.05
                    && horiz_overlap.z.abs() <= c.half_extents.z + 0.05
                {
                    cur.y = top_y;
                    landed = true;
                    continue;
                }
            }
            if let Some(push) = c.horizontal_push_out(cur, radius, step_height) {
                cur += push;
            }
        }

        // 2. Vertical step + swept top-surface landing (prevents tunneling through planes).
        cur.y += step_delta.y;
        if step_delta.y <= 0.0 {
            for c in colliders {
                if let Some(top_y) = c.top_y_at(cur.x, cur.z, radius, prev_y)
                    && prev_y >= top_y - 0.15
                    && cur.y <= top_y
                {
                    cur.y = top_y;
                    landed = true;
                }
            }
        }
    }

    (cur, landed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::asset::TransformData;

    #[test]
    fn character_stands_on_rotated_scaled_cube_under_parent() {
        let mut rt = RuntimeScene::default();
        let parent = rt.create_entity(
            "Parent",
            None,
            TransformData {
                position: [2.0, 1.0, 0.0],
                rotation_deg: [0.0, 45.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
        );
        let cube = rt.create_entity(
            "Cube",
            Some(parent),
            TransformData {
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        rt.set_mesh(cube, Some(PrimitiveKind::Cube));
        let cols = collect_box_colliders(&rt);
        assert_eq!(cols.len(), 1);
        // Cube half-height = 0.5 * parent scale 2.0 = 1.0 -> top at y = 2.0.
        let (res, landed) = resolve_character_motion(
            Vec3::new(2.0, 3.0, 0.0),
            Vec3::new(2.0, 1.5, 0.0),
            PLAYER_RADIUS_M,
            STEP_HEIGHT_M,
            &cols,
        );
        assert!(landed);
        assert!((res.y - 2.0).abs() < 1e-3);
    }

    #[test]
    fn character_blocked_horizontally_by_cube() {
        let mut rt = RuntimeScene::default();
        let cube = rt.create_entity(
            "Wall",
            None,
            TransformData {
                position: [0.0, 1.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
        );
        rt.set_mesh(cube, Some(PrimitiveKind::Cube));
        let cols = collect_box_colliders(&rt);
        let (res, _landed) = resolve_character_motion(
            Vec3::new(-2.0, 0.0, 0.0),
            Vec3::new(-0.5, 0.0, 0.0),
            PLAYER_RADIUS_M,
            STEP_HEIGHT_M,
            &cols,
        );
        // Wall face is at x = -1.0; player radius is 0.35 -> stopped at x <= -1.35.
        assert!(res.x <= -1.30);
    }

    #[test]
    fn character_steps_up_low_step() {
        let mut rt = RuntimeScene::default();
        let step = rt.create_entity(
            "Step",
            None,
            TransformData {
                position: [0.0, 0.15, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [2.0, 0.30, 2.0],
            },
        );
        rt.set_mesh(step, Some(PrimitiveKind::Cube));
        let cols = collect_box_colliders(&rt);
        let (res, landed) = resolve_character_motion(
            Vec3::new(-1.2, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
            PLAYER_RADIUS_M,
            STEP_HEIGHT_M,
            &cols,
        );
        assert!(landed);
        assert!((res.y - 0.30).abs() < 1e-3);
    }

    #[test]
    fn high_speed_fall_does_not_tunnel_through_plane() {
        let mut rt = RuntimeScene::default();
        let plane = rt.create_entity(
            "Floor",
            None,
            TransformData {
                position: [0.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [4.0, 1.0, 4.0],
            },
        );
        rt.set_mesh(plane, Some(PrimitiveKind::Plane));
        let cols = collect_box_colliders(&rt);
        // Single-frame drop of 2.5 m (equivalent to -50 m/s at dt=0.05).
        let (res, landed) = resolve_character_motion(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.5, 0.0),
            PLAYER_RADIUS_M,
            STEP_HEIGHT_M,
            &cols,
        );
        assert!(landed);
        assert!(res.y >= -1e-3);
    }

    #[test]
    fn collect_box_colliders_respects_enabled_and_trigger_flags() {
        use crate::scene::asset::Collider3DData;
        let mut rt = RuntimeScene::default();
        let solid = rt.create_entity("Solid", None, TransformData::default());
        rt.set_mesh(solid, Some(PrimitiveKind::Cube));

        let disabled = rt.create_entity("Disabled", None, TransformData::default());
        rt.set_mesh(disabled, Some(PrimitiveKind::Cube));
        rt.set_collider(
            disabled,
            Some(Collider3DData {
                enabled: false,
                ..Default::default()
            }),
        );

        let trigger = rt.create_entity("Trigger", None, TransformData::default());
        rt.set_mesh(trigger, Some(PrimitiveKind::Cube));
        rt.set_collider(
            trigger,
            Some(Collider3DData {
                is_trigger: true,
                ..Default::default()
            }),
        );

        let cols = collect_box_colliders(&rt);
        assert_eq!(cols.len(), 1);
    }
}
