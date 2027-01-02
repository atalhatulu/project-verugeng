//! Flat runtime scene tables, generational handles, order-independent transforms,
//! validation errors, and FIFO signal/slot event queue (zero GPU dependencies).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use glam::{EulerRot, Mat4, Quat, Vec3};
use thiserror::Error;

use super::asset::{
    ComponentData, EntityDef, EnvironmentSection, OverrideValue, PrimitiveKind, SceneAsset,
    TerrainSection, TransformData,
};
use crate::core::reflect::Reflect;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EntityHandle {
    pub index: u32,
    pub generation: u32,
}

/// Globally unique persistent identity = sub-scene instance ID chain + local entity ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PersistentId {
    pub chain: Vec<String>,
    pub local_id: String,
}

impl PersistentId {
    pub fn new(chain: Vec<String>, local_id: impl Into<String>) -> Self {
        Self {
            chain,
            local_id: local_id.into(),
        }
    }

    pub fn parse_relative(parent_chain: &[String], expr: &str) -> Self {
        let mut chain = parent_chain.to_vec();
        let parts: Vec<&str> = expr.split('/').filter(|s| !s.is_empty()).collect();
        if let Some((&local, prefix)) = parts.split_last() {
            for p in prefix {
                chain.push((*p).to_owned());
            }
            Self {
                chain,
                local_id: local.to_owned(),
            }
        } else {
            Self {
                chain,
                local_id: String::new(),
            }
        }
    }
}

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("scene parse error in `{path}`: {detail}")]
    Parse { path: String, detail: String },
    #[error("missing sub-scene `{path}`")]
    MissingSubScene { path: String },
    #[error("sub-scene cycle detected involving `{path}`")]
    SceneCycle { path: String },
    #[error("parent cycle detected at entity `{id}`")]
    ParentCycle { id: String },
    #[error("duplicate persistent id `{id}`")]
    DuplicateId { id: String },
    #[error("missing reference `{id}` ({context})")]
    MissingReference { id: String, context: &'static str },
    #[error("override rejected: `{target}.{field}` is not exposed")]
    OverrideRejected { target: String, field: String },
    #[error("connection signal rejected: `{source_id}.{signal}` is not exposed")]
    ConnectionSignalRejected { source_id: String, signal: String },
    #[error("connection slot rejected: `{target_id}.{slot}` is not exposed")]
    ConnectionSlotRejected { target_id: String, slot: String },
    #[error("invalid scene path `{path}` (expected `res://` without `..`)")]
    InvalidPath { path: String },
    #[error("invalid override value type for `{target}.{field}`")]
    InvalidOverrideType { target: String, field: String },
}

pub trait SceneSource {
    fn load_ron(&self, path: &str) -> Result<String, SceneError>;
}

/// Resolves `res://` scene paths relative to a fixed project root directory.
/// Rejects path traversal (`..`) and absolute OS paths outside the project root.
#[derive(Debug, Clone)]
pub struct FsSceneSource {
    pub root: PathBuf,
}

impl FsSceneSource {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn resolve(&self, scene_path: &str) -> Result<PathBuf, SceneError> {
        let rel = scene_path
            .strip_prefix("res://")
            .ok_or_else(|| SceneError::InvalidPath {
                path: scene_path.to_owned(),
            })?;
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() {
            return Err(SceneError::InvalidPath {
                path: scene_path.to_owned(),
            });
        }
        for comp in rel_path.components() {
            if matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(SceneError::InvalidPath {
                    path: scene_path.to_owned(),
                });
            }
        }
        Ok(self.root.join(rel_path))
    }
}

impl SceneSource for FsSceneSource {
    fn load_ron(&self, path: &str) -> Result<String, SceneError> {
        let full = self.resolve(path)?;
        std::fs::read_to_string(&full).map_err(|_| SceneError::MissingSubScene {
            path: path.to_owned(),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneFeature {
    SunAndSky,
    Clouds,
    VolumetricFog,
    Water,
    Terrain,
    Foliage,
    Camera,
    PlayerStart,
}

impl SceneFeature {
    pub fn to_component(self) -> ComponentData {
        match self {
            Self::SunAndSky => ComponentData::SunAndSky,
            Self::Clouds => ComponentData::Clouds,
            Self::VolumetricFog => ComponentData::VolumetricFog,
            Self::Water => ComponentData::Water,
            Self::Terrain => ComponentData::Terrain,
            Self::Foliage => ComponentData::Foliage,
            Self::Camera => ComponentData::Camera,
            Self::PlayerStart => ComponentData::PlayerStart,
        }
    }

    pub fn from_component(comp: &ComponentData) -> Option<Self> {
        match comp {
            ComponentData::SunAndSky => Some(Self::SunAndSky),
            ComponentData::Clouds => Some(Self::Clouds),
            ComponentData::VolumetricFog => Some(Self::VolumetricFog),
            ComponentData::Water => Some(Self::Water),
            ComponentData::Terrain => Some(Self::Terrain),
            ComponentData::Foliage => Some(Self::Foliage),
            ComponentData::Camera => Some(Self::Camera),
            ComponentData::PlayerStart => Some(Self::PlayerStart),
            _ => None,
        }
    }

    pub fn is_procedural(self) -> bool {
        matches!(
            self,
            Self::SunAndSky
                | Self::Clouds
                | Self::VolumetricFog
                | Self::Water
                | Self::Terrain
                | Self::Foliage
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButtonState {
    pub pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoorState {
    pub open: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Reflect)]
pub struct PointLightState {
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    /// Height above the ground plane; `Option<f32>` is outside the current `FieldValue`
    /// vocabulary (f32/bool/Vec3/String), so it is not exposed to reflection yet.
    #[reflect(skip)]
    pub ground_offset_y: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct RuntimeConnection {
    pub source: EntityHandle,
    pub signal: String,
    pub target: EntityHandle,
    pub slot: String,
}

#[derive(Debug, Clone)]
pub struct SceneEvent {
    pub source: EntityHandle,
    pub signal: String,
}

#[derive(Debug, Default)]
pub struct EventQueue {
    queue: VecDeque<SceneEvent>,
}

impl EventQueue {
    pub fn emit(&mut self, source: EntityHandle, signal: impl Into<String>) {
        self.queue.push_back(SceneEvent {
            source,
            signal: signal.into(),
        });
    }

    pub fn flush(&mut self, scene: &mut RuntimeScene) -> usize {
        let mut delivered = 0usize;
        while let Some(ev) = self.queue.pop_front() {
            for conn in scene.connections.clone() {
                if conn.source == ev.source && conn.signal == ev.signal {
                    scene.dispatch_slot(conn.target, &conn.slot);
                    delivered += 1;
                }
            }
        }
        delivered
    }
}

/// Flat `Vec` runtime tables loaded from one or more nested `SceneAsset` recipes.
#[derive(Debug, Clone, Default)]
pub struct RuntimeScene {
    pub environment: Option<EnvironmentSection>,
    pub ids: Vec<PersistentId>,
    pub names: Vec<String>,
    pub generations: Vec<u32>,
    pub alive: Vec<bool>,
    pub parents: Vec<Option<EntityHandle>>,
    pub local_transforms: Vec<TransformData>,
    pub world_transforms: Vec<Mat4>,
    /// Reusable scratch buffers for `compute_world_transforms` (no per-call allocation).
    traversal_scratch: Vec<VisitState>,
    world_scratch_out: Vec<Mat4>,
    pub visible: Vec<bool>,
    pub locked: Vec<bool>,
    pub buttons: Vec<Option<ButtonState>>,
    pub doors: Vec<Option<DoorState>>,
    pub lights: Vec<Option<PointLightState>>,
    pub meshes: Vec<Option<PrimitiveKind>>,
    pub mesh_materials: Vec<crate::scene::asset::MaterialData>,
    pub colliders: Vec<Option<crate::scene::asset::Collider3DData>>,
    pub rigid_bodies: Vec<Option<crate::scene::asset::RigidBody3DData>>,
    pub body_velocities: Vec<Vec3>,
    pub features: Vec<Option<SceneFeature>>,
    pub connections: Vec<RuntimeConnection>,
    pub id_map: HashMap<PersistentId, EntityHandle>,
    /// Every `exposed` field of every expanded prefab instance with the value the prefab itself
    /// declares (recorded before any `overrides` entry is applied). The editor compares the live
    /// runtime against these defaults to write back only the fields that really changed.
    pub exposed_defaults: Vec<ExposedDefault>,
    next_id_counter: u64,
}

/// One overridable field of a prefab instance: which entity, which field, and the prefab default.
#[derive(Debug, Clone, PartialEq)]
pub struct ExposedDefault {
    pub pid: PersistentId,
    pub field: String,
    pub value: super::asset::OverrideValue,
}

fn transform_to_mat4(t: &TransformData) -> Mat4 {
    let rot = Quat::from_euler(
        EulerRot::YXZ,
        t.rotation_deg[1].to_radians(),
        t.rotation_deg[0].to_radians(),
        t.rotation_deg[2].to_radians(),
    );
    Mat4::from_scale_rotation_translation(Vec3::from(t.scale), rot, Vec3::from(t.position))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VisitState {
    Unvisited,
    Visiting,
    Done,
}

impl RuntimeScene {
    pub fn load_root(root_path: &str, source: &dyn SceneSource) -> Result<Self, SceneError> {
        let mut scene = Self::default();
        let mut stack: Vec<String> = Vec::new();
        let mut pending_parents: Vec<(EntityHandle, PersistentId)> = Vec::new();
        let mut pending_conns: Vec<(PersistentId, String, PersistentId, String)> = Vec::new();
        let mut exposed_signals: HashSet<(PersistentId, String)> = HashSet::new();
        let mut exposed_slots: HashSet<(PersistentId, String)> = HashSet::new();

        scene.load_recursive(
            root_path,
            &[],
            None,
            TransformData::default(),
            &[],
            source,
            &mut stack,
            &mut pending_parents,
            &mut pending_conns,
            &mut exposed_signals,
            &mut exposed_slots,
            true,
        )?;

        for (child, parent_pid) in pending_parents {
            let parent_handle = scene.id_map.get(&parent_pid).copied().ok_or_else(|| {
                SceneError::MissingReference {
                    id: format_pid(&parent_pid),
                    context: "parent",
                }
            })?;
            scene.parents[child.index as usize] = Some(parent_handle);
        }

        for (src_pid, signal, dst_pid, slot) in pending_conns {
            let src_h = scene.id_map.get(&src_pid).copied().ok_or_else(|| {
                SceneError::MissingReference {
                    id: format_pid(&src_pid),
                    context: "connection source",
                }
            })?;
            let dst_h = scene.id_map.get(&dst_pid).copied().ok_or_else(|| {
                SceneError::MissingReference {
                    id: format_pid(&dst_pid),
                    context: "connection target",
                }
            })?;
            if !exposed_signals.contains(&(src_pid.clone(), signal.clone())) {
                return Err(SceneError::ConnectionSignalRejected {
                    source_id: format_pid(&src_pid),
                    signal,
                });
            }
            if !exposed_slots.contains(&(dst_pid.clone(), slot.clone())) {
                return Err(SceneError::ConnectionSlotRejected {
                    target_id: format_pid(&dst_pid),
                    slot,
                });
            }
            scene.connections.push(RuntimeConnection {
                source: src_h,
                signal,
                target: dst_h,
                slot,
            });
        }

        scene.compute_world_transforms()?;
        Ok(scene)
    }

    /// Loads a single `SceneAsset` directly into flat `RuntimeScene` tables without an external source.
    pub fn from_asset(asset: &SceneAsset) -> Result<Self, SceneError> {
        let mut scene = Self {
            environment: asset.environment.clone(),
            ..Default::default()
        };
        let mut pending_parents: Vec<(EntityHandle, PersistentId)> = Vec::new();
        for edef in &asset.entities {
            let pid = PersistentId::new(Vec::new(), &edef.id);
            let mut local_t = TransformData::default();
            let mut button = None;
            let mut door = None;
            let mut light = None;
            let mut mesh = None;
            let mut mesh_mat = crate::scene::asset::MaterialData::default();
            let mut collider = None;
            let mut rigid_body = None;
            let mut feature = None;
            for comp in &edef.components {
                if let Some(f) = SceneFeature::from_component(comp) {
                    feature = Some(f);
                    continue;
                }
                match comp {
                    ComponentData::Transform(t) => local_t = *t,
                    ComponentData::Mesh(kind) => {
                        mesh = Some(*kind);
                        if collider.is_none() {
                            collider = Some(crate::scene::asset::Collider3DData::default());
                        }
                    }
                    ComponentData::Mesh3D(m) => {
                        mesh = Some(m.shape);
                        mesh_mat = m.material;
                    }
                    ComponentData::Collider3D(c) => collider = Some(*c),
                    ComponentData::RigidBody3D(rb) => rigid_body = Some(*rb),
                    ComponentData::Button { pressed } => {
                        button = Some(ButtonState { pressed: *pressed })
                    }
                    ComponentData::Door { open } => door = Some(DoorState { open: *open }),
                    ComponentData::PointLight {
                        color,
                        intensity,
                        radius,
                        ground_relative_y,
                    } => {
                        light = Some(PointLightState {
                            color: *color,
                            intensity: *intensity,
                            radius: *radius,
                            ground_offset_y: if *ground_relative_y {
                                Some(local_t.position[1])
                            } else {
                                None
                            },
                        });
                    }
                    _ => {}
                }
            }
            let h = scene.alloc_entity(pid, edef.name.clone(), local_t)?;
            let idx = h.index as usize;
            scene.buttons[idx] = button;
            scene.doors[idx] = door;
            scene.lights[idx] = light;
            scene.meshes[idx] = mesh;
            scene.mesh_materials[idx] = mesh_mat;
            scene.colliders[idx] = collider;
            scene.rigid_bodies[idx] = rigid_body;
            scene.features[idx] = feature;
            if let Some(parent_local) = &edef.parent {
                pending_parents.push((h, PersistentId::parse_relative(&[], parent_local)));
            }
        }
        for (child, parent_pid) in pending_parents {
            let parent_h = scene.id_map.get(&parent_pid).copied().ok_or_else(|| {
                SceneError::MissingReference {
                    id: format_pid(&parent_pid),
                    context: "parent",
                }
            })?;
            scene.parents[child.index as usize] = Some(parent_h);
        }
        scene.compute_world_transforms()?;
        Ok(scene)
    }

    /// Exports all alive nodes, their parent IDs, local transforms, and components to a `SceneAsset`.
    pub fn to_scene_asset(
        &self,
        name: String,
        terrain: Option<TerrainSection>,
        camera: Option<TransformData>,
    ) -> SceneAsset {
        let mut entities = Vec::new();
        for i in 0..self.ids.len() {
            if !self.alive[i] {
                continue;
            }
            // Entities owned by a sub-scene instance (or its synthetic `__root__` node) live in
            // the referenced prefab file; writing them here would duplicate them on reload and
            // would bury the `sub_scenes` link that produced them.
            if !self.ids[i].chain.is_empty() {
                continue;
            }
            let id = format_pid(&self.ids[i]);
            let parent = self.parents[i]
                .filter(|&ph| self.is_alive(ph))
                .map(|ph| format_pid(&self.ids[ph.index as usize]));
            let mut components = vec![ComponentData::Transform(self.local_transforms[i])];
            if let Some(kind) = self.meshes[i] {
                components.push(ComponentData::Mesh3D(crate::scene::asset::Mesh3DData {
                    shape: kind,
                    material: self.mesh_materials.get(i).copied().unwrap_or_default(),
                }));
            }
            if let Some(col) = self.colliders.get(i).copied().flatten() {
                components.push(ComponentData::Collider3D(col));
            }
            if let Some(rb) = self.rigid_bodies.get(i).copied().flatten() {
                components.push(ComponentData::RigidBody3D(rb));
            }
            if let Some(f) = self.features[i] {
                components.push(f.to_component());
            }
            if let Some(b) = self.buttons[i] {
                components.push(ComponentData::Button { pressed: b.pressed });
            }
            if let Some(d) = self.doors[i] {
                components.push(ComponentData::Door { open: d.open });
            }
            if let Some(l) = self.lights[i] {
                components.push(ComponentData::PointLight {
                    color: l.color,
                    intensity: l.intensity,
                    radius: l.radius,
                    ground_relative_y: l.ground_offset_y.is_some(),
                });
            }
            entities.push(EntityDef {
                id,
                name: self.names[i].clone(),
                parent,
                components,
            });
        }
        SceneAsset {
            version: 1,
            name,
            environment: self.environment.clone(),
            terrain,
            camera,
            exposed: Vec::new(),
            exposed_signals: Vec::new(),
            exposed_slots: Vec::new(),
            entities,
            sub_scenes: Vec::new(),
            connections: Vec::new(),
        }
    }

    fn next_unique_pid(&mut self, prefix: &str) -> PersistentId {
        let slug: String = prefix
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        let slug = slug.trim_matches('_');
        let base = if slug.is_empty() { "node" } else { slug };
        loop {
            self.next_id_counter = self.next_id_counter.wrapping_add(1);
            let pid = PersistentId::new(Vec::new(), format!("{base}_{}", self.next_id_counter));
            if !self.id_map.contains_key(&pid) {
                return pid;
            }
        }
    }

    pub fn create_entity(
        &mut self,
        name: impl Into<String>,
        parent: Option<EntityHandle>,
        local_transform: TransformData,
    ) -> EntityHandle {
        let name = name.into();
        let pid = self.next_unique_pid(&name);
        let h = self
            .alloc_entity(pid, name, local_transform)
            .expect("unique generated persistent id");
        if let Some(p) = parent
            && self.is_alive(p)
        {
            self.parents[h.index as usize] = Some(p);
        }
        let _ = self.compute_world_transforms();
        h
    }

    pub fn set_mesh(&mut self, h: EntityHandle, kind: Option<PrimitiveKind>) {
        if self.is_alive(h) {
            let idx = h.index as usize;
            self.meshes[idx] = kind;
            if kind.is_some() && self.colliders[idx].is_none() {
                self.colliders[idx] = Some(crate::scene::asset::Collider3DData::default());
            }
        }
    }

    pub fn set_mesh_material(&mut self, h: EntityHandle, mat: crate::scene::asset::MaterialData) {
        if self.is_alive(h) {
            self.mesh_materials[h.index as usize] = mat;
        }
    }

    pub fn set_collider(
        &mut self,
        h: EntityHandle,
        collider: Option<crate::scene::asset::Collider3DData>,
    ) {
        if self.is_alive(h) {
            self.colliders[h.index as usize] = collider;
        }
    }

    pub fn set_rigid_body(
        &mut self,
        h: EntityHandle,
        rb: Option<crate::scene::asset::RigidBody3DData>,
    ) {
        if self.is_alive(h) {
            let idx = h.index as usize;
            self.rigid_bodies[idx] = rb;
            self.body_velocities[idx] = Vec3::ZERO;
        }
    }

    pub fn set_feature(&mut self, h: EntityHandle, f: Option<SceneFeature>) {
        if self.is_alive(h) {
            self.features[h.index as usize] = f;
        }
    }

    pub fn has_feature(&self, f: SceneFeature) -> bool {
        (0..self.ids.len())
            .any(|i| self.alive[i] && self.is_visible_idx(i) && self.features[i] == Some(f))
    }

    pub fn is_visible_idx(&self, mut idx: usize) -> bool {
        for _ in 0..64 {
            if idx >= self.alive.len() || !self.alive[idx] {
                return false;
            }
            if !self.visible.get(idx).copied().unwrap_or(true) {
                return false;
            }
            match self.parents.get(idx).copied().flatten() {
                Some(p) => idx = p.index as usize,
                None => return true,
            }
        }
        true
    }

    pub fn is_visible(&self, h: EntityHandle) -> bool {
        self.is_alive(h) && self.is_visible_idx(h.index as usize)
    }

    pub fn set_visible(&mut self, h: EntityHandle, visible: bool) {
        if self.is_alive(h) {
            self.visible[h.index as usize] = visible;
        }
    }

    pub fn has_any_procedural_feature(&self) -> bool {
        (0..self.ids.len())
            .any(|i| self.alive[i] && self.features[i].is_some_and(SceneFeature::is_procedural))
    }

    pub fn find_player_start(&self) -> Option<(EntityHandle, Vec3, f32)> {
        for i in 0..self.ids.len() {
            if self.alive[i] && self.features[i] == Some(SceneFeature::PlayerStart) {
                let h = EntityHandle {
                    index: i as u32,
                    generation: self.generations[i],
                };
                let pos = self.world_transforms[i].w_axis.truncate();
                let yaw = self.local_transforms[i].rotation_deg[1].to_radians();
                return Some((h, pos, yaw));
            }
        }
        None
    }

    /// Ensures only one `PlayerStart` exists in the scene. Returns `(handle, created)`.
    pub fn ensure_single_player_start(
        &mut self,
        name: impl Into<String>,
        local_transform: TransformData,
    ) -> (EntityHandle, bool) {
        if let Some((existing, _, _)) = self.find_player_start() {
            return (existing, false);
        }
        let h = self.create_entity(name, None, local_transform);
        self.set_feature(h, Some(SceneFeature::PlayerStart));
        (h, true)
    }

    pub fn set_point_light(&mut self, h: EntityHandle, light: Option<PointLightState>) {
        if self.is_alive(h) {
            self.lights[h.index as usize] = light;
        }
    }

    pub fn set_local_transform(&mut self, h: EntityHandle, t: TransformData) {
        if self.is_alive(h) {
            self.local_transforms[h.index as usize] = t;
            let _ = self.compute_world_transforms();
        }
    }

    /// Writes a local transform without rebuilding world matrices. Callers that batch many
    /// per-tick updates (simulation-driven bodies, cloth projectiles) must call
    /// `compute_world_transforms()` once afterwards; otherwise world matrices stay stale.
    pub fn set_local_transform_deferred(&mut self, h: EntityHandle, t: TransformData) {
        if self.is_alive(h) {
            self.local_transforms[h.index as usize] = t;
        }
    }

    /// Moves a node by `world_delta` in world space, converting into its parent's local frame
    /// so rotated or scaled parents produce the exact requested world displacement.
    pub fn translate_world_delta(&mut self, h: EntityHandle, world_delta: Vec3) {
        if !self.is_alive(h) {
            return;
        }
        let idx = h.index as usize;
        let old_world = self.world_transforms[idx].w_axis.truncate();
        let new_world = old_world + world_delta;
        let new_local = if let Some(p) = self.parents[idx]
            && self.is_alive(p)
        {
            let p_world = self.world_transforms[p.index as usize];
            if p_world.determinant().abs() > 1e-8 {
                p_world.inverse().transform_point3(new_world)
            } else {
                new_world
            }
        } else {
            new_world
        };
        self.local_transforms[idx].position = new_local.to_array();
        let _ = self.compute_world_transforms();
    }

    pub fn is_locked(&self, h: EntityHandle) -> bool {
        self.is_alive(h) && self.locked.get(h.index as usize).copied().unwrap_or(false)
    }

    pub fn set_locked(&mut self, h: EntityHandle, locked: bool) {
        if self.is_alive(h) {
            let idx = h.index as usize;
            if idx < self.locked.len() {
                self.locked[idx] = locked;
            }
        }
    }

    pub fn set_name(&mut self, h: EntityHandle, name: String) {
        if self.is_alive(h) {
            self.names[h.index as usize] = name;
        }
    }

    pub fn local_transform(&self, h: EntityHandle) -> Option<TransformData> {
        if self.is_alive(h) {
            Some(self.local_transforms[h.index as usize])
        } else {
            None
        }
    }

    pub fn world_transform(&self, h: EntityHandle) -> Option<Mat4> {
        if self.is_alive(h) {
            Some(self.world_transforms[h.index as usize])
        } else {
            None
        }
    }

    pub fn children_of(&self, parent: Option<EntityHandle>) -> Vec<EntityHandle> {
        let mut out = Vec::new();
        for i in 0..self.ids.len() {
            if self.alive[i] && self.parents[i] == parent {
                out.push(EntityHandle {
                    index: i as u32,
                    generation: self.generations[i],
                });
            }
        }
        out
    }

    pub fn delete_entity(&mut self, h: EntityHandle) -> bool {
        if !self.is_alive(h) {
            return false;
        }
        let children = self.children_of(Some(h));
        for child in children {
            self.delete_entity(child);
        }
        let idx = h.index as usize;
        self.alive[idx] = false;
        self.generations[idx] = self.generations[idx].wrapping_add(1);
        self.parents[idx] = None;
        self.id_map.remove(&self.ids[idx]);
        self.connections.retain(|c| c.source != h && c.target != h);
        true
    }

    pub fn duplicate_entity(&mut self, h: EntityHandle) -> Option<EntityHandle> {
        if !self.is_alive(h) {
            return None;
        }
        let parent = self.parents[h.index as usize];
        let copy = self.duplicate_recursive(h, parent, true);
        let _ = self.compute_world_transforms();
        Some(copy)
    }

    fn duplicate_recursive(
        &mut self,
        src: EntityHandle,
        new_parent: Option<EntityHandle>,
        is_root: bool,
    ) -> EntityHandle {
        let sidx = src.index as usize;
        let base_name = self.names[sidx].clone();
        let copy_name = if is_root {
            format!("{base_name} Copy")
        } else {
            base_name
        };
        let t = self.local_transforms[sidx];
        let btn = self.buttons[sidx];
        let door = self.doors[sidx];
        let light = self.lights[sidx];
        let mesh = self.meshes[sidx];
        let feature = self.features[sidx];
        let locked = self.locked.get(sidx).copied().unwrap_or(false);
        let pid = self.next_unique_pid(&copy_name);
        let dst = self
            .alloc_entity(pid, copy_name, t)
            .expect("unique duplicate persistent id");
        let didx = dst.index as usize;
        self.parents[didx] = new_parent;
        self.buttons[didx] = btn;
        self.doors[didx] = door;
        self.lights[didx] = light;
        self.meshes[didx] = mesh;
        self.features[didx] = feature;
        if didx < self.locked.len() {
            self.locked[didx] = locked;
        }

        let children = self.children_of(Some(src));
        for child in children {
            self.duplicate_recursive(child, Some(dst), false);
        }
        dst
    }

    pub fn iter_point_lights(
        &self,
    ) -> impl Iterator<Item = (EntityHandle, Vec3, PointLightState)> + '_ {
        (0..self.ids.len()).filter_map(move |i| {
            if !self.alive[i] || !self.is_visible_idx(i) {
                return None;
            }
            let light = self.lights[i]?;
            let h = EntityHandle {
                index: i as u32,
                generation: self.generations[i],
            };
            let world_pos = self.world_transforms[i].w_axis.truncate();
            Some((h, world_pos, light))
        })
    }

    pub fn iter_meshes(&self) -> impl Iterator<Item = (EntityHandle, PrimitiveKind, Mat4)> + '_ {
        (0..self.ids.len()).filter_map(move |i| {
            if !self.alive[i] || !self.is_visible_idx(i) {
                return None;
            }
            let kind = self.meshes[i]?;
            let h = EntityHandle {
                index: i as u32,
                generation: self.generations[i],
            };
            Some((h, kind, self.world_transforms[i]))
        })
    }

    pub fn iter_meshes_with_materials(
        &self,
    ) -> impl Iterator<
        Item = (
            EntityHandle,
            PrimitiveKind,
            crate::scene::asset::MaterialData,
            Mat4,
        ),
    > + '_ {
        (0..self.ids.len()).filter_map(move |i| {
            if !self.alive[i] || !self.is_visible_idx(i) {
                return None;
            }
            let kind = self.meshes[i]?;
            let mat = self.mesh_materials.get(i).copied().unwrap_or_default();
            let h = EntityHandle {
                index: i as u32,
                generation: self.generations[i],
            };
            Some((h, kind, mat, self.world_transforms[i]))
        })
    }

    pub fn iter_colliders(
        &self,
    ) -> impl Iterator<
        Item = (
            EntityHandle,
            crate::scene::asset::Collider3DData,
            Option<PrimitiveKind>,
            Option<crate::scene::asset::RigidBody3DData>,
            Mat4,
        ),
    > + '_ {
        (0..self.ids.len()).filter_map(move |i| {
            if !self.alive[i] || !self.is_visible_idx(i) {
                return None;
            }
            let col = self.colliders.get(i).copied().flatten()?;
            let h = EntityHandle {
                index: i as u32,
                generation: self.generations[i],
            };
            Some((
                h,
                col,
                self.meshes[i],
                self.rigid_bodies.get(i).copied().flatten(),
                self.world_transforms[i],
            ))
        })
    }

    pub fn resolve_ground_relative_lights(&mut self, sample_height: impl Fn(f32, f32) -> f32) {
        let mut changed = false;
        for i in 0..self.ids.len() {
            if !self.alive[i] {
                continue;
            }
            if let Some(light) = self.lights[i].as_mut()
                && let Some(offset_y) = light.ground_offset_y.take()
            {
                let pos = self.local_transforms[i].position;
                self.local_transforms[i].position[1] = sample_height(pos[0], pos[2]) + offset_y;
                changed = true;
            }
        }
        if changed {
            let _ = self.compute_world_transforms();
        }
    }

    /// Current value of an overridable field, in the same shape `FieldOverride` uses.
    fn override_value(&self, idx: usize, field: &str) -> Option<super::asset::OverrideValue> {
        use super::asset::OverrideValue;
        match field {
            "door.open" => self.doors[idx].map(|d| OverrideValue::Bool(d.open)),
            "button.pressed" => self.buttons[idx].map(|b| OverrideValue::Bool(b.pressed)),
            "light.intensity" => self.lights[idx].map(|l| OverrideValue::Float(l.intensity)),
            "transform.position" => Some(OverrideValue::Vec3(self.local_transforms[idx].position)),
            _ => None,
        }
    }

    /// Exposed fields of a prefab-owned entity with the value the prefab itself declares.
    /// Non-prefab entities (and unexposed fields) return nothing.
    pub fn exposed_fields_for(
        &self,
        h: EntityHandle,
    ) -> Vec<(String, super::asset::OverrideValue)> {
        let Some(pid) = self.ids.get(h.index as usize) else {
            return Vec::new();
        };
        self.exposed_defaults
            .iter()
            .filter(|d| &d.pid == pid)
            .map(|d| (d.field.clone(), d.value.clone()))
            .collect()
    }

    /// Current value of an exposed field of a live entity, in `FieldOverride` shape.
    pub fn override_value_at(
        &self,
        h: EntityHandle,
        field: &str,
    ) -> Option<super::asset::OverrideValue> {
        let idx = h.index as usize;
        if idx >= self.alive.len() || !self.alive[idx] {
            return None;
        }
        self.override_value(idx, field)
    }

    /// Writes an exposed field back to a value (the Inspector's reset-to-prefab action and its
    /// editing path). Returns false when the entity, field or value type does not match.
    pub fn set_override_value(
        &mut self,
        h: EntityHandle,
        field: &str,
        value: &super::asset::OverrideValue,
    ) -> bool {
        use super::asset::OverrideValue;
        let idx = h.index as usize;
        if idx >= self.alive.len() || !self.alive[idx] {
            return false;
        }
        match (field, value) {
            ("door.open", OverrideValue::Bool(v)) => match self.doors[idx].as_mut() {
                Some(d) => {
                    d.open = *v;
                    true
                }
                None => false,
            },
            ("button.pressed", OverrideValue::Bool(v)) => match self.buttons[idx].as_mut() {
                Some(b) => {
                    b.pressed = *v;
                    true
                }
                None => false,
            },
            ("light.intensity", OverrideValue::Float(v)) => match self.lights[idx].as_mut() {
                Some(l) => {
                    l.intensity = *v;
                    true
                }
                None => false,
            },
            ("transform.position", OverrideValue::Vec3(v)) => {
                self.local_transforms[idx].position = *v;
                true
            }
            _ => false,
        }
    }

    /// Overrides the scene document needs so that reopening it reproduces the current runtime
    /// state for prefab-owned entities: `(instance_id, target_local_id, field, value)`.
    ///
    /// Only fields the prefab exposes and whose current value differs from the prefab default are
    /// returned; everything else is left to the prefab. Entities deeper than one instance level
    /// (nested prefabs) are skipped because a root document can only override its own instances.
    pub fn collect_prefab_overrides(
        &self,
    ) -> Vec<(String, String, String, super::asset::OverrideValue)> {
        let mut out = Vec::new();
        for def in &self.exposed_defaults {
            if def.pid.chain.len() != 1 {
                continue;
            }
            let Some(h) = self.id_map.get(&def.pid).copied() else {
                continue;
            };
            if !self.is_alive(h) {
                continue;
            }
            let Some(current) = self.override_value(h.index as usize, &def.field) else {
                continue;
            };
            if current != def.value {
                out.push((
                    def.pid.chain[0].clone(),
                    def.pid.local_id.clone(),
                    def.field.clone(),
                    current,
                ));
            }
        }
        out
    }

    pub fn handle_by_id(&self, id: &PersistentId) -> Option<EntityHandle> {
        self.id_map.get(id).copied().filter(|h| self.is_alive(*h))
    }

    pub fn is_alive(&self, h: EntityHandle) -> bool {
        let idx = h.index as usize;
        idx < self.alive.len() && self.alive[idx] && self.generations[idx] == h.generation
    }

    pub fn world_position(&self, h: EntityHandle) -> Option<Vec3> {
        if !self.is_alive(h) {
            return None;
        }
        Some(self.world_transforms[h.index as usize].w_axis.truncate())
    }

    pub fn door_is_open(&self, h: EntityHandle) -> Option<bool> {
        if !self.is_alive(h) {
            return None;
        }
        self.doors[h.index as usize].map(|d| d.open)
    }

    pub fn light_intensity(&self, h: EntityHandle) -> Option<f32> {
        if !self.is_alive(h) {
            return None;
        }
        self.lights[h.index as usize].map(|l| l.intensity)
    }

    pub fn dispatch_slot(&mut self, target: EntityHandle, slot: &str) {
        if !self.is_alive(target) {
            return;
        }
        let idx = target.index as usize;
        match slot {
            "open" => {
                if let Some(d) = self.doors[idx].as_mut() {
                    d.open = true;
                }
            }
            "close" => {
                if let Some(d) = self.doors[idx].as_mut() {
                    d.open = false;
                }
            }
            "press" => {
                if let Some(b) = self.buttons[idx].as_mut() {
                    b.pressed = true;
                }
            }
            _ => {}
        }
    }

    /// Computes world matrices independent of table ordering and rejects parent cycles.
    pub fn compute_world_transforms(&mut self) -> Result<(), SceneError> {
        let n = self.ids.len();
        // Scratch reuse: the fixed-step tick calls this once for every moving body, so per-call
        // `vec![..]` allocations would dominate the cost on scenes with many dynamic entities.
        let mut state = std::mem::take(&mut self.traversal_scratch);
        state.clear();
        state.resize(n, VisitState::Unvisited);
        let mut out = std::mem::take(&mut self.world_scratch_out);
        out.clear();
        out.resize(n, Mat4::IDENTITY);

        let mut result = Ok(());
        for i in 0..n {
            if self.alive[i]
                && let Err(e) = self.eval_world(i, &mut state, &mut out)
            {
                result = Err(e);
                break;
            }
        }
        if result.is_ok() {
            std::mem::swap(&mut self.world_transforms, &mut out);
        }
        self.traversal_scratch = state;
        self.world_scratch_out = out;
        result
    }

    fn eval_world(
        &self,
        idx: usize,
        state: &mut [VisitState],
        out: &mut [Mat4],
    ) -> Result<Mat4, SceneError> {
        match state[idx] {
            VisitState::Done => return Ok(out[idx]),
            VisitState::Visiting => {
                return Err(SceneError::ParentCycle {
                    id: format_pid(&self.ids[idx]),
                });
            }
            VisitState::Unvisited => {}
        }

        state[idx] = VisitState::Visiting;
        let local = transform_to_mat4(&self.local_transforms[idx]);
        let world = if let Some(parent) = self.parents[idx] {
            let p_world = self.eval_world(parent.index as usize, state, out)?;
            p_world * local
        } else {
            local
        };
        out[idx] = world;
        state[idx] = VisitState::Done;
        Ok(world)
    }

    fn alloc_entity(
        &mut self,
        pid: PersistentId,
        name: String,
        local_transform: TransformData,
    ) -> Result<EntityHandle, SceneError> {
        if self.id_map.contains_key(&pid) {
            return Err(SceneError::DuplicateId {
                id: format_pid(&pid),
            });
        }
        let idx = self.ids.len() as u32;
        let generation = 1;
        let handle = EntityHandle {
            index: idx,
            generation,
        };
        self.ids.push(pid.clone());
        self.names.push(name);
        self.generations.push(generation);
        self.alive.push(true);
        self.parents.push(None);
        self.local_transforms.push(local_transform);
        self.world_transforms.push(Mat4::IDENTITY);
        self.visible.push(true);
        self.locked.push(false);
        self.buttons.push(None);
        self.doors.push(None);
        self.lights.push(None);
        self.meshes.push(None);
        self.mesh_materials
            .push(crate::scene::asset::MaterialData::default());
        self.colliders.push(None);
        self.rigid_bodies.push(None);
        self.body_velocities.push(Vec3::ZERO);
        self.features.push(None);
        self.id_map.insert(pid, handle);
        Ok(handle)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_recursive(
        &mut self,
        path: &str,
        chain: &[String],
        instance_parent: Option<PersistentId>,
        instance_transform: TransformData,
        overrides: &[super::asset::FieldOverride],
        source: &dyn SceneSource,
        stack: &mut Vec<String>,
        pending_parents: &mut Vec<(EntityHandle, PersistentId)>,
        pending_conns: &mut Vec<(PersistentId, String, PersistentId, String)>,
        exposed_signals: &mut HashSet<(PersistentId, String)>,
        exposed_slots: &mut HashSet<(PersistentId, String)>,
        is_root: bool,
    ) -> Result<(), SceneError> {
        if stack.iter().any(|s| s == path) {
            return Err(SceneError::SceneCycle {
                path: path.to_owned(),
            });
        }
        stack.push(path.to_owned());

        let raw = source.load_ron(path)?;
        let asset = SceneAsset::from_ron_str(&raw).map_err(|e| SceneError::Parse {
            path: path.to_owned(),
            detail: e.to_string(),
        })?;

        if is_root {
            self.environment = asset.environment.clone();
        }

        // If this is a sub-scene instance, create a synthetic root node carrying instance transform.
        let inst_root_pid = if !is_root {
            let root_pid = PersistentId::new(chain.to_vec(), "__root__");
            let root_h =
                self.alloc_entity(root_pid.clone(), asset.name.clone(), instance_transform)?;
            if let Some(p) = instance_parent {
                pending_parents.push((root_h, p));
            }
            Some(root_pid)
        } else {
            None
        };

        let mut local_handles: HashMap<String, EntityHandle> = HashMap::new();
        for edef in &asset.entities {
            let pid = PersistentId::new(chain.to_vec(), &edef.id);
            let mut local_t = TransformData::default();
            let mut button = None;
            let mut door = None;
            let mut light = None;
            let mut mesh = None;
            let mut mesh_mat = crate::scene::asset::MaterialData::default();
            let mut collider = None;
            let mut rigid_body = None;
            let mut feature = None;
            for comp in &edef.components {
                if let Some(f) = SceneFeature::from_component(comp) {
                    feature = Some(f);
                    continue;
                }
                match comp {
                    ComponentData::Transform(t) => local_t = *t,
                    ComponentData::Mesh(kind) => {
                        mesh = Some(*kind);
                        if collider.is_none() {
                            collider = Some(crate::scene::asset::Collider3DData::default());
                        }
                    }
                    ComponentData::Mesh3D(m) => {
                        mesh = Some(m.shape);
                        mesh_mat = m.material;
                    }
                    ComponentData::Collider3D(c) => collider = Some(*c),
                    ComponentData::RigidBody3D(rb) => rigid_body = Some(*rb),
                    ComponentData::Button { pressed } => {
                        button = Some(ButtonState { pressed: *pressed })
                    }
                    ComponentData::Door { open } => door = Some(DoorState { open: *open }),
                    ComponentData::PointLight {
                        color,
                        intensity,
                        radius,
                        ground_relative_y,
                    } => {
                        light = Some(PointLightState {
                            color: *color,
                            intensity: *intensity,
                            radius: *radius,
                            ground_offset_y: if *ground_relative_y {
                                Some(local_t.position[1])
                            } else {
                                None
                            },
                        });
                    }
                    _ => {}
                }
            }
            let h = self.alloc_entity(pid.clone(), edef.name.clone(), local_t)?;
            self.buttons[h.index as usize] = button;
            self.doors[h.index as usize] = door;
            self.lights[h.index as usize] = light;
            self.meshes[h.index as usize] = mesh;
            self.mesh_materials[h.index as usize] = mesh_mat;
            self.colliders[h.index as usize] = collider;
            self.rigid_bodies[h.index as usize] = rigid_body;
            self.features[h.index as usize] = feature;
            if let Some(parent_local) = &edef.parent {
                pending_parents.push((h, PersistentId::parse_relative(chain, parent_local)));
            } else if let Some(ref root_pid) = inst_root_pid {
                pending_parents.push((h, root_pid.clone()));
            }
            local_handles.insert(edef.id.clone(), h);
        }

        // Record the prefab's own values for its exposed fields before any override is applied.
        for ex in &asset.exposed {
            let Some(&h) = local_handles.get(&ex.entity_id) else {
                continue;
            };
            if let Some(value) = self.override_value(h.index as usize, &ex.field) {
                self.exposed_defaults.push(ExposedDefault {
                    pid: PersistentId::new(chain.to_vec(), &ex.entity_id),
                    field: ex.field.clone(),
                    value,
                });
            }
        }

        // Apply overrides strictly against `asset.exposed`.
        for ov in overrides {
            let exposed = asset
                .exposed
                .iter()
                .any(|ex| ex.entity_id == ov.target_id && ex.field == ov.field);
            if !exposed {
                return Err(SceneError::OverrideRejected {
                    target: ov.target_id.clone(),
                    field: ov.field.clone(),
                });
            }
            let h = local_handles.get(&ov.target_id).copied().ok_or_else(|| {
                SceneError::MissingReference {
                    id: ov.target_id.clone(),
                    context: "override target",
                }
            })?;
            let idx = h.index as usize;
            match (ov.field.as_str(), &ov.value) {
                ("door.open", OverrideValue::Bool(v)) => {
                    if let Some(d) = self.doors[idx].as_mut() {
                        d.open = *v;
                    }
                }
                ("button.pressed", OverrideValue::Bool(v)) => {
                    if let Some(b) = self.buttons[idx].as_mut() {
                        b.pressed = *v;
                    }
                }
                ("light.intensity", OverrideValue::Float(v)) => {
                    if let Some(l) = self.lights[idx].as_mut() {
                        l.intensity = *v;
                    }
                }
                ("transform.position", OverrideValue::Vec3(v)) => {
                    self.local_transforms[idx].position = *v;
                }
                _ => {
                    return Err(SceneError::InvalidOverrideType {
                        target: ov.target_id.clone(),
                        field: ov.field.clone(),
                    });
                }
            }
        }

        for sig in &asset.exposed_signals {
            exposed_signals.insert((
                PersistentId::new(chain.to_vec(), &sig.entity_id),
                sig.name.clone(),
            ));
        }
        for slot in &asset.exposed_slots {
            exposed_slots.insert((
                PersistentId::new(chain.to_vec(), &slot.entity_id),
                slot.name.clone(),
            ));
        }

        for conn in &asset.connections {
            pending_conns.push((
                PersistentId::parse_relative(chain, &conn.source_id),
                conn.signal.clone(),
                PersistentId::parse_relative(chain, &conn.target_id),
                conn.slot.clone(),
            ));
        }

        for sub in &asset.sub_scenes {
            let mut sub_chain = chain.to_vec();
            sub_chain.push(sub.instance_id.clone());
            let sub_parent = sub
                .parent
                .as_deref()
                .map(|p| PersistentId::parse_relative(chain, p))
                .or_else(|| inst_root_pid.clone());
            self.load_recursive(
                &sub.path,
                &sub_chain,
                sub_parent,
                sub.transform,
                &sub.overrides,
                source,
                stack,
                pending_parents,
                pending_conns,
                exposed_signals,
                exposed_slots,
                false,
            )?;
        }

        stack.pop();
        Ok(())
    }
}

fn format_pid(pid: &PersistentId) -> String {
    if pid.chain.is_empty() {
        pid.local_id.clone()
    } else {
        format!("{}/{}", pid.chain.join("/"), pid.local_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_light_reflect_round_trips_and_skips_option() {
        use crate::core::reflect::{FieldDesc, FieldKind, FieldValue};
        assert_eq!(
            PointLightState::fields(),
            &[
                FieldDesc::new("color", FieldKind::Vec3),
                FieldDesc::new("intensity", FieldKind::F32),
                FieldDesc::new("radius", FieldKind::F32),
            ],
            "ground_offset_y is #[reflect(skip)] and must not surface"
        );
        let mut light = PointLightState {
            color: [1.0, 0.94, 0.82],
            intensity: 18.0,
            radius: 24.0,
            ground_offset_y: Some(1.5),
        };
        assert_eq!(
            light.get_field("color"),
            Some(FieldValue::Vec3([1.0, 0.94, 0.82]))
        );
        light.set_field("intensity", FieldValue::F32(42.0)).unwrap();
        light.set_field("radius", FieldValue::F32(7.5)).unwrap();
        light
            .set_field("color", FieldValue::Vec3([0.2, 0.4, 0.6]))
            .unwrap();
        assert_eq!(
            light,
            PointLightState {
                color: [0.2, 0.4, 0.6],
                intensity: 42.0,
                radius: 7.5,
                ground_offset_y: Some(1.5),
            },
            "skipped field keeps its value"
        );
        assert_eq!(light.get_field("ground_offset_y"), None);
        assert!(
            light
                .set_field("ground_offset_y", FieldValue::F32(0.0))
                .is_err()
        );
    }

    struct MemSource(HashMap<String, String>);

    impl MemSource {
        fn new(entries: &[(&str, &str)]) -> Self {
            let mut m = HashMap::new();
            for (k, v) in entries {
                m.insert((*k).to_owned(), (*v).to_owned());
            }
            Self(m)
        }
    }

    impl SceneSource for MemSource {
        fn load_ron(&self, path: &str) -> Result<String, SceneError> {
            self.0
                .get(path)
                .cloned()
                .ok_or_else(|| SceneError::MissingSubScene {
                    path: path.to_owned(),
                })
        }
    }

    const DOOR_RON: &str = include_str!("../../tests/fixtures/door.scene.ron");
    const BUTTON_RON: &str = include_str!("../../tests/fixtures/button.scene.ron");
    const ROOM_RON: &str = include_str!("../../tests/fixtures/room.scene.ron");

    #[test]
    fn collect_prefab_overrides_reports_only_changed_exposed_fields() {
        let prefab = r#"(
            name: "LampSet",
            exposed: [
                (entity_id: "lamp", field: "light.intensity"),
                (entity_id: "lamp", field: "transform.position"),
            ],
            entities: [
                (
                    id: "lamp",
                    name: "Lamp",
                    components: [
                        Transform((position: (0.0, 2.0, 0.0))),
                        PointLight(color: (1.0, 1.0, 1.0), intensity: 3.0),
                    ],
                ),
            ],
        )"#;
        let root = r#"(
            name: "Root",
            sub_scenes: [
                (instance_id: "a", path: "res://lamp.scene.ron"),
                (
                    instance_id: "b",
                    path: "res://lamp.scene.ron",
                    overrides: [ (target_id: "lamp", field: "light.intensity", value: Float(9.0)) ],
                ),
            ],
        )"#;
        let src = MemSource::new(&[
            ("res://lamp.scene.ron", prefab),
            ("res://root.scene.ron", root),
        ]);
        let mut scene = RuntimeScene::load_root("res://root.scene.ron", &src).unwrap();
        let live = scene.collect_prefab_overrides();
        assert_eq!(
            live,
            vec![(
                "b".to_string(),
                "lamp".to_string(),
                "light.intensity".to_string(),
                super::super::asset::OverrideValue::Float(9.0)
            )],
            "an untouched instance writes nothing, only the declared override differs"
        );

        // Live edits to exposed fields are reported; moving a part is an exposed field here.
        let a = scene
            .handle_by_id(&PersistentId::new(vec!["a".to_owned()], "lamp"))
            .unwrap();
        scene.set_local_transform(
            a,
            TransformData {
                position: [7.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        let live = scene.collect_prefab_overrides();
        assert!(live.iter().any(|(inst, target, field, value)| {
            inst == "a"
                && target == "lamp"
                && field == "transform.position"
                && *value == super::super::asset::OverrideValue::Vec3([7.0, 0.0, 0.0])
        }));
        assert!(!live.iter().any(|(inst, _, _, _)| inst == "a" && false));

        // A field the prefab does not expose is never offered for write-back.
        let lamp_idx = a.index as usize;
        scene.lights[lamp_idx].as_mut().unwrap().radius = 42.0;
        let live = scene.collect_prefab_overrides();
        assert!(
            live.iter()
                .all(|(inst, _, field, _)| !(inst == "a" && field == "light.radius")),
            "unexposed fields must stay prefab-owned"
        );
    }

    #[test]
    fn exposed_fields_report_defaults_and_reset_clears_the_override() {
        use super::super::asset::OverrideValue;
        let prefab = r#"(
            name: "LampSet",
            exposed: [
                (entity_id: "lamp", field: "light.intensity"),
                (entity_id: "lamp", field: "transform.position"),
            ],
            entities: [
                (
                    id: "lamp",
                    name: "Lamp",
                    components: [
                        Transform((position: (0.0, 2.0, 0.0))),
                        PointLight(color: (1.0, 1.0, 1.0), intensity: 3.0),
                    ],
                ),
            ],
        )"#;
        let root = r#"(
            name: "Root",
            sub_scenes: [
                (
                    instance_id: "b",
                    path: "res://lamp.scene.ron",
                    overrides: [ (target_id: "lamp", field: "light.intensity", value: Float(9.0)) ],
                ),
            ],
        )"#;
        let src = MemSource::new(&[
            ("res://lamp.scene.ron", prefab),
            ("res://root.scene.ron", root),
        ]);
        let mut scene = RuntimeScene::load_root("res://root.scene.ron", &src).unwrap();
        let lamp = scene
            .handle_by_id(&PersistentId::new(vec!["b".to_owned()], "lamp"))
            .unwrap();

        let fields = scene.exposed_fields_for(lamp);
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].0, "light.intensity");
        assert_eq!(
            fields[0].1,
            OverrideValue::Float(3.0),
            "default is the prefab's own value"
        );
        assert_eq!(fields[1].1, OverrideValue::Vec3([0.0, 2.0, 0.0]));
        assert_eq!(
            scene.override_value_at(lamp, "light.intensity"),
            Some(OverrideValue::Float(9.0)),
            "override from the file is the live value"
        );

        // Wrong type is rejected, the right one writes and clears the override from the diff.
        assert!(!scene.set_override_value(lamp, "light.intensity", &OverrideValue::Bool(true)));
        assert!(scene.set_override_value(lamp, "light.intensity", &OverrideValue::Float(3.0)));
        assert_eq!(
            scene.override_value_at(lamp, "light.intensity"),
            Some(OverrideValue::Float(3.0))
        );
        assert!(
            scene.collect_prefab_overrides().is_empty(),
            "reset to the prefab default must not be written to the document"
        );

        // Plain (non-prefab) entities expose nothing.
        let plain = scene.create_entity("Cube", None, TransformData::default());
        assert!(scene.exposed_fields_for(plain).is_empty());
    }

    #[test]
    fn to_scene_asset_writes_only_root_entities_for_prefab_scenes() {
        let src = MemSource::new(&[
            ("res://assets/scenes/door.scene.ron", DOOR_RON),
            ("res://assets/scenes/button.scene.ron", BUTTON_RON),
            ("res://assets/scenes/room.scene.ron", ROOM_RON),
        ]);
        let scene = RuntimeScene::load_root("res://assets/scenes/room.scene.ron", &src).unwrap();
        let door_pid = PersistentId::new(vec!["main_door".to_owned()], "door_body");
        assert!(
            scene.handle_by_id(&door_pid).is_some(),
            "prefab entity must exist in the expanded runtime"
        );
        let asset = scene.to_scene_asset("Room".into(), None, None);
        let ids: Vec<&str> = asset.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids,
            ["room_light"],
            "instance-owned entities would duplicate on reload and must stay in the prefab file"
        );
    }

    #[test]
    fn loads_nested_scenes_without_id_collisions_and_keeps_environment_separate() {
        let src = MemSource::new(&[
            ("res://assets/scenes/door.scene.ron", DOOR_RON),
            ("res://assets/scenes/button.scene.ron", BUTTON_RON),
            ("res://assets/scenes/room.scene.ron", ROOM_RON),
        ]);
        let scene = RuntimeScene::load_root("res://assets/scenes/room.scene.ron", &src).unwrap();
        assert!(scene.environment.is_some());

        let main_door = scene
            .handle_by_id(&PersistentId::new(vec!["main_door".into()], "door_body"))
            .unwrap();
        let side_door = scene
            .handle_by_id(&PersistentId::new(vec!["side_door".into()], "door_body"))
            .unwrap();
        assert_ne!(main_door, side_door);
        assert_eq!(scene.door_is_open(main_door), Some(false));
        assert_eq!(scene.door_is_open(side_door), Some(true));
    }

    #[test]
    fn nested_load_preserves_mesh_physics_and_material_components() {
        const PHYS_RON: &str = r#"(
    name: "PhysScene",
    entities: [
        (
            id: "crate_a",
            name: "Crate A",
            components: [
                Transform((position: (1.0, 2.0, 3.0))),
                Mesh3D((shape: Cube, material: (albedo: (0.5, 0.2, 0.1), roughness: 0.4, metallic: 0.2))),
                Collider3D((enabled: true)),
                RigidBody3D((body_type: Dynamic)),
            ],
        ),
    ],
)"#;
        let src = MemSource::new(&[("res://assets/scenes/phys.scene.ron", PHYS_RON)]);
        let scene = RuntimeScene::load_root("res://assets/scenes/phys.scene.ron", &src).unwrap();
        let h = scene
            .handle_by_id(&PersistentId::new(Vec::new(), "crate_a"))
            .unwrap();
        let idx = h.index as usize;
        assert_eq!(
            scene.meshes[idx],
            Some(crate::scene::asset::PrimitiveKind::Cube)
        );
        assert!(
            scene.colliders[idx].is_some(),
            "nested load must keep Collider3D"
        );
        assert!(
            scene.rigid_bodies[idx].is_some(),
            "nested load must keep RigidBody3D"
        );
        assert!((scene.mesh_materials[idx].roughness - 0.4).abs() < 1e-6);
    }

    #[test]
    fn button_pressed_event_opens_connected_door() {
        let src = MemSource::new(&[
            ("res://assets/scenes/door.scene.ron", DOOR_RON),
            ("res://assets/scenes/button.scene.ron", BUTTON_RON),
            ("res://assets/scenes/room.scene.ron", ROOM_RON),
        ]);
        let mut scene =
            RuntimeScene::load_root("res://assets/scenes/room.scene.ron", &src).unwrap();
        let btn = scene
            .handle_by_id(&PersistentId::new(vec!["wall_btn".into()], "btn_switch"))
            .unwrap();
        let door = scene
            .handle_by_id(&PersistentId::new(vec!["main_door".into()], "door_body"))
            .unwrap();
        assert_eq!(scene.door_is_open(door), Some(false));

        let mut queue = EventQueue::default();
        queue.emit(btn, "pressed");
        assert_eq!(queue.flush(&mut scene), 1);
        assert_eq!(scene.door_is_open(door), Some(true));
    }

    #[test]
    fn button_pressed_override_is_rejected() {
        let bad_room = r#"(
            name: "BadBtnOverride",
            sub_scenes: [
                (
                    instance_id: "b1",
                    path: "res://assets/scenes/button.scene.ron",
                    overrides: [
                        (target_id: "btn_switch", field: "button.pressed", value: Bool(true)),
                    ],
                ),
            ],
        )"#;
        let src = MemSource::new(&[
            ("res://assets/scenes/button.scene.ron", BUTTON_RON),
            ("res://bad.scene.ron", bad_room),
        ]);
        let err = RuntimeScene::load_root("res://bad.scene.ron", &src).unwrap_err();
        assert!(matches!(err, SceneError::OverrideRejected { .. }));
    }

    #[test]
    fn connection_rejected_for_unexposed_signal_or_slot() {
        let bad_sig = r#"(
            name: "BadSignal",
            sub_scenes: [
                (instance_id: "b1", path: "res://assets/scenes/button.scene.ron"),
                (instance_id: "d1", path: "res://assets/scenes/door.scene.ron"),
            ],
            connections: [
                (source_id: "b1/btn_switch", signal: "hidden_sig", target_id: "d1/door_body", slot: "open"),
            ],
        )"#;
        let bad_slot = r#"(
            name: "BadSlot",
            sub_scenes: [
                (instance_id: "b1", path: "res://assets/scenes/button.scene.ron"),
                (instance_id: "d1", path: "res://assets/scenes/door.scene.ron"),
            ],
            connections: [
                (source_id: "b1/btn_switch", signal: "pressed", target_id: "d1/door_body", slot: "secret_slot"),
            ],
        )"#;
        let src = MemSource::new(&[
            ("res://assets/scenes/button.scene.ron", BUTTON_RON),
            ("res://assets/scenes/door.scene.ron", DOOR_RON),
            ("res://bad_sig.scene.ron", bad_sig),
            ("res://bad_slot.scene.ron", bad_slot),
        ]);
        let err_sig = RuntimeScene::load_root("res://bad_sig.scene.ron", &src).unwrap_err();
        assert!(matches!(
            err_sig,
            SceneError::ConnectionSignalRejected { .. }
        ));
        let err_slot = RuntimeScene::load_root("res://bad_slot.scene.ron", &src).unwrap_err();
        assert!(matches!(
            err_slot,
            SceneError::ConnectionSlotRejected { .. }
        ));
    }

    #[test]
    fn fs_scene_source_resolves_res_prefix_and_rejects_traversal() {
        let src = FsSceneSource::new("/tmp/project_root");
        assert_eq!(
            src.resolve("res://assets/scenes/room.scene.ron").unwrap(),
            PathBuf::from("/tmp/project_root/assets/scenes/room.scene.ron")
        );
        assert!(matches!(
            src.resolve("res://../secret.scene.ron").unwrap_err(),
            SceneError::InvalidPath { .. }
        ));
        assert!(matches!(
            src.resolve("assets/scenes/room.scene.ron").unwrap_err(),
            SceneError::InvalidPath { .. }
        ));
    }

    #[test]
    fn override_rejected_for_unexposed_field() {
        let bad_room = r#"(
            name: "BadRoom",
            sub_scenes: [
                (
                    instance_id: "d1",
                    path: "door.ron",
                    overrides: [
                        (target_id: "door_body", field: "secret_field", value: Bool(true)),
                    ],
                ),
            ],
        )"#;
        let src = MemSource::new(&[("door.ron", DOOR_RON), ("bad.ron", bad_room)]);
        let err = RuntimeScene::load_root("bad.ron", &src).unwrap_err();
        assert!(matches!(err, SceneError::OverrideRejected { .. }));
    }

    #[test]
    fn missing_reference_is_reported() {
        let bad = r#"(
            name: "MissingRef",
            entities: [
                (id: "a", name: "Child", parent: Some("does_not_exist"), components: []),
            ],
        )"#;
        let src = MemSource::new(&[("bad.ron", bad)]);
        let err = RuntimeScene::load_root("bad.ron", &src).unwrap_err();
        assert!(matches!(err, SceneError::MissingReference { .. }));
    }

    #[test]
    fn subscene_cycle_is_detected() {
        let a = r#"(name: "A", sub_scenes: [(instance_id: "b", path: "b.ron")])"#;
        let b = r#"(name: "B", sub_scenes: [(instance_id: "a", path: "a.ron")])"#;
        let src = MemSource::new(&[("a.ron", a), ("b.ron", b)]);
        let err = RuntimeScene::load_root("a.ron", &src).unwrap_err();
        assert!(matches!(err, SceneError::SceneCycle { .. }));
    }

    #[test]
    fn parent_cycle_is_detected() {
        let cyclic = r#"(
            name: "CyclicParents",
            entities: [
                (id: "x", name: "X", parent: Some("y"), components: []),
                (id: "y", name: "Y", parent: Some("x"), components: []),
            ],
        )"#;
        let src = MemSource::new(&[("cyclic.ron", cyclic)]);
        let err = RuntimeScene::load_root("cyclic.ron", &src).unwrap_err();
        assert!(matches!(err, SceneError::ParentCycle { .. }));
    }

    #[test]
    fn parent_transforms_are_independent_of_table_order() {
        // Child appears BEFORE parent in the entity list.
        let child_first = r#"(
            name: "OrderTest",
            entities: [
                (
                    id: "child",
                    name: "SameName",
                    parent: Some("parent"),
                    components: [Transform((position: (1.0, 2.0, 3.0)))],
                ),
                (
                    id: "parent",
                    name: "SameName",
                    components: [Transform((position: (10.0, 20.0, 30.0)))],
                ),
            ],
        )"#;
        let src = MemSource::new(&[("cf.ron", child_first)]);
        let scene = RuntimeScene::load_root("cf.ron", &src).unwrap();
        let child = scene
            .handle_by_id(&PersistentId::new(vec![], "child"))
            .unwrap();
        let pos = scene.world_position(child).unwrap();
        assert!((pos - Vec3::new(11.0, 22.0, 33.0)).length() < 1e-4);
    }

    #[test]
    fn parent_transform_propagates_translation_rotation_and_scale_to_children() {
        let mut scene = RuntimeScene::default();
        let parent = scene.create_entity(
            "Parent",
            None,
            TransformData {
                position: [10.0, 0.0, 0.0],
                rotation_deg: [0.0, 90.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
        );
        let child = scene.create_entity(
            "Child",
            Some(parent),
            TransformData {
                position: [1.0, 0.0, 0.0],
                rotation_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        let wpos = scene.world_position(child).unwrap();
        // Rotate +90° around Y: local +X -> world -Z, scaled by 2, shifted by (10, 0, 0).
        assert!((wpos - Vec3::new(10.0, 0.0, -2.0)).length() < 1e-3);
    }

    #[test]
    fn save_and_load_preserves_hierarchy_and_components() {
        let mut scene = RuntimeScene::default();
        let parent = scene.create_entity(
            "Parent Cube",
            None,
            TransformData {
                position: [1.0, 2.0, 3.0],
                rotation_deg: [0.0, 45.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        scene.set_mesh(parent, Some(PrimitiveKind::Cube));
        let child = scene.create_entity(
            "Child Light",
            Some(parent),
            TransformData {
                position: [0.0, 1.5, 0.0],
                ..Default::default()
            },
        );
        scene.set_point_light(
            child,
            Some(PointLightState {
                color: [1.0, 0.5, 0.25],
                intensity: 12.0,
                radius: 16.0,
                ground_offset_y: None,
            }),
        );

        let asset = scene.to_scene_asset("test".into(), None, None);
        let ron_text = asset.to_ron_string().expect("serialize");
        let reparsed = SceneAsset::from_ron_str(&ron_text).expect("parse");
        let loaded = RuntimeScene::from_asset(&reparsed).expect("load");

        let roots = loaded.children_of(None);
        assert_eq!(roots.len(), 1);
        let lp = roots[0];
        assert_eq!(loaded.meshes[lp.index as usize], Some(PrimitiveKind::Cube));
        let lchildren = loaded.children_of(Some(lp));
        assert_eq!(lchildren.len(), 1);
        let lc = lchildren[0];
        assert_eq!(loaded.light_intensity(lc), Some(12.0));
        let pos = loaded.world_position(lc).unwrap();
        assert!((pos - Vec3::new(1.0, 3.5, 3.0)).length() < 1e-3);
    }

    #[test]
    fn delete_and_duplicate_handle_children_and_invalidate_deleted_handles() {
        let mut scene = RuntimeScene::default();
        let parent = scene.create_entity("Parent", None, TransformData::default());
        let child = scene.create_entity(
            "Child",
            Some(parent),
            TransformData {
                position: [2.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        scene.set_mesh(child, Some(PrimitiveKind::Sphere));

        let dup_parent = scene.duplicate_entity(parent).expect("duplicate");
        assert_ne!(dup_parent, parent);
        let dup_children = scene.children_of(Some(dup_parent));
        assert_eq!(dup_children.len(), 1);
        assert_ne!(dup_children[0], child);
        assert_ne!(
            scene.ids[dup_parent.index as usize],
            scene.ids[parent.index as usize]
        );
        assert_ne!(
            scene.ids[dup_children[0].index as usize],
            scene.ids[child.index as usize]
        );

        assert!(scene.delete_entity(parent));
        assert!(!scene.is_alive(parent));
        assert!(!scene.is_alive(child));
        assert_eq!(scene.world_position(parent), None);
        assert_eq!(scene.world_position(child), None);
        assert!(scene.is_alive(dup_parent));
        assert!(scene.is_alive(dup_children[0]));
    }

    #[test]
    fn empty_scene_stays_empty_after_save_and_load() {
        let scene = RuntimeScene::default();
        let asset = scene.to_scene_asset("empty".into(), None, None);
        let ron_text = asset.to_ron_string().expect("serialize empty");
        let reparsed = SceneAsset::from_ron_str(&ron_text).expect("parse empty");
        let loaded = RuntimeScene::from_asset(&reparsed).expect("load empty");
        assert!(loaded.children_of(None).is_empty());
        assert!(!loaded.has_any_procedural_feature());
    }

    #[test]
    fn player_start_position_and_rotation_preserved_on_save_and_load() {
        let mut scene = RuntimeScene::default();
        let (ps, created) = scene.ensure_single_player_start(
            "PlayerStart",
            TransformData {
                position: [4.0, 2.5, -3.0],
                rotation_deg: [0.0, 90.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
        );
        assert!(created);
        let (ps2, created2) = scene.ensure_single_player_start("Second", TransformData::default());
        assert!(!created2);
        assert_eq!(ps, ps2);

        let asset = scene.to_scene_asset("ps_test".into(), None, None);
        let ron_text = asset.to_ron_string().expect("serialize");
        let reparsed = SceneAsset::from_ron_str(&ron_text).expect("parse");
        let loaded = RuntimeScene::from_asset(&reparsed).expect("load");
        let (_, pos, yaw) = loaded.find_player_start().expect("player start loaded");
        assert!((pos - Vec3::new(4.0, 2.5, -3.0)).length() < 1e-4);
        assert!((yaw - 90.0_f32.to_radians()).abs() < 1e-4);
    }

    #[test]
    fn translate_world_delta_under_rotated_and_scaled_parent() {
        let mut scene = RuntimeScene::default();
        let parent = scene.create_entity(
            "Parent",
            None,
            TransformData {
                position: [5.0, 0.0, 0.0],
                rotation_deg: [0.0, 90.0, 0.0],
                scale: [2.0, 2.0, 2.0],
            },
        );
        let child = scene.create_entity(
            "Child",
            Some(parent),
            TransformData {
                position: [1.0, 0.0, 0.0],
                ..Default::default()
            },
        );
        let before = scene.world_position(child).unwrap();
        scene.translate_world_delta(child, Vec3::new(0.0, 0.0, 2.0));
        let after = scene.world_position(child).unwrap();
        assert!((after - (before + Vec3::new(0.0, 0.0, 2.0))).length() < 1e-3);
    }

    #[test]
    fn mesh3d_collider_rigidbody_ron_round_trip_and_legacy_compat() {
        use crate::scene::asset::{
            BodyType, Collider3DData, ColliderShape, MaterialData, RigidBody3DData,
        };
        let mut rt = RuntimeScene::default();
        let h = rt.create_entity("Box", None, TransformData::default());
        rt.set_mesh(h, Some(PrimitiveKind::Cube));
        rt.set_mesh_material(
            h,
            MaterialData {
                albedo: [0.2, 0.7, 0.4],
                roughness: 0.25,
                metallic: 0.8,
            },
        );
        rt.set_collider(
            h,
            Some(Collider3DData {
                enabled: true,
                shape: ColliderShape::Box {
                    half_extents: [1.0, 2.0, 3.0],
                },
                is_trigger: false,
            }),
        );
        rt.set_rigid_body(
            h,
            Some(RigidBody3DData {
                body_type: BodyType::Dynamic,
                gravity_scale: 1.5,
                density_kg_m3: 800.0,
                linear_drag: 0.3,
                use_buoyancy: true,
            }),
        );
        let asset = rt.to_scene_asset("test_comp".into(), None, None);
        let loaded = RuntimeScene::from_asset(&asset).unwrap();
        assert_eq!(loaded.meshes[0], Some(PrimitiveKind::Cube));
        assert!((loaded.mesh_materials[0].metallic - 0.8).abs() < 1e-6);
        assert!(loaded.colliders[0].unwrap().enabled);
        assert_eq!(loaded.rigid_bodies[0].unwrap().body_type, BodyType::Dynamic);

        // Legacy ComponentData::Mesh(Cube) auto-attaches a default Collider3D.
        let legacy = SceneAsset {
            version: 1,
            name: "legacy".into(),
            environment: None,
            terrain: None,
            camera: None,
            entities: vec![EntityDef {
                id: "old_cube".into(),
                name: "Old Cube".into(),
                parent: None,
                components: vec![ComponentData::Mesh(PrimitiveKind::Cube)],
            }],
            exposed: Vec::new(),
            exposed_signals: Vec::new(),
            exposed_slots: Vec::new(),
            sub_scenes: Vec::new(),
            connections: Vec::new(),
        };
        let loaded_legacy = RuntimeScene::from_asset(&legacy).unwrap();
        assert_eq!(loaded_legacy.meshes[0], Some(PrimitiveKind::Cube));
        assert!(loaded_legacy.colliders[0].is_some());
    }

    #[test]
    fn locked_flag_defaults_false_toggles_and_duplicates() {
        let mut rt = RuntimeScene::default();
        let h = rt.create_entity("Lockable", None, TransformData::default());
        assert!(!rt.is_locked(h));
        rt.set_locked(h, true);
        assert!(rt.is_locked(h));
        let copy = rt.duplicate_entity(h).expect("duplicate");
        assert!(rt.is_locked(copy));
        rt.set_locked(h, false);
        assert!(!rt.is_locked(h));
        assert!(rt.is_locked(copy));
    }
}
