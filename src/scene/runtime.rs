//! Flat runtime scene tables, generational handles, order-independent transforms,
//! validation errors, and FIFO signal/slot event queue (zero GPU dependencies).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use glam::{EulerRot, Mat4, Quat, Vec3};
use thiserror::Error;

use super::asset::{ComponentData, EnvironmentSection, OverrideValue, SceneAsset, TransformData};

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButtonState {
    pub pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoorState {
    pub open: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointLightState {
    pub color: [f32; 3],
    pub intensity: f32,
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
#[derive(Debug, Default)]
pub struct RuntimeScene {
    pub environment: Option<EnvironmentSection>,
    pub ids: Vec<PersistentId>,
    pub names: Vec<String>,
    pub generations: Vec<u32>,
    pub alive: Vec<bool>,
    pub parents: Vec<Option<EntityHandle>>,
    pub local_transforms: Vec<TransformData>,
    pub world_transforms: Vec<Mat4>,
    pub buttons: Vec<Option<ButtonState>>,
    pub doors: Vec<Option<DoorState>>,
    pub lights: Vec<Option<PointLightState>>,
    pub connections: Vec<RuntimeConnection>,
    pub id_map: HashMap<PersistentId, EntityHandle>,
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

#[derive(Clone, Copy, PartialEq, Eq)]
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
        let mut state = vec![VisitState::Unvisited; n];
        let mut out = vec![Mat4::IDENTITY; n];

        for i in 0..n {
            if self.alive[i] {
                self.eval_world(i, &mut state, &mut out)?;
            }
        }
        self.world_transforms = out;
        Ok(())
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
        self.buttons.push(None);
        self.doors.push(None);
        self.lights.push(None);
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
            for comp in &edef.components {
                match comp {
                    ComponentData::Transform(t) => local_t = *t,
                    ComponentData::Button { pressed } => {
                        button = Some(ButtonState { pressed: *pressed })
                    }
                    ComponentData::Door { open } => door = Some(DoorState { open: *open }),
                    ComponentData::PointLight {
                        color, intensity, ..
                    } => {
                        light = Some(PointLightState {
                            color: *color,
                            intensity: *intensity,
                        });
                    }
                }
            }
            let h = self.alloc_entity(pid.clone(), edef.name.clone(), local_t)?;
            self.buttons[h.index as usize] = button;
            self.doors[h.index as usize] = door;
            self.lights[h.index as usize] = light;
            if let Some(parent_local) = &edef.parent {
                pending_parents.push((h, PersistentId::parse_relative(chain, parent_local)));
            } else if let Some(ref root_pid) = inst_root_pid {
                pending_parents.push((h, root_pid.clone()));
            }
            local_handles.insert(edef.id.clone(), h);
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

    const DOOR_RON: &str = include_str!("../../assets/scenes/door.scene.ron");
    const BUTTON_RON: &str = include_str!("../../assets/scenes/button.scene.ron");
    const ROOM_RON: &str = include_str!("../../assets/scenes/room.scene.ron");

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
}
