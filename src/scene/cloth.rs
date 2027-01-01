//! Minimal zero-dependency XPBD cloth solver (24x24 grid, structural/shear/bending constraints, wind, box collision).

use glam::Vec3;

pub const DEFAULT_CLOTH_W: usize = 36;
pub const DEFAULT_CLOTH_H: usize = 36;
pub const MAX_CLOTH_DIM: usize = 48;
pub const DEFAULT_CLOTH_SUBSTEPS: usize = 8;

const MAX_CLOTH_SPEED: f32 = 25.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClothPinMode {
    TwoCorners,
    TopEdge,
    Drape,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClothTool {
    #[default]
    GrabPull,
    KnifeCut,
    ThrowBall,
}

#[derive(Debug, Clone, Copy)]
pub struct ClothProjectile {
    pub pos: Vec3,
    pub vel: Vec3,
    pub radius: f32,
    pub age: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ClothBoxObstacle {
    pub min: Vec3,
    pub max: Vec3,
    pub padding: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_len: f32,
    pub compliance: f32,
    pub is_tearable: bool,
    pub broken: bool,
}

#[derive(Debug, Clone)]
pub struct ClothSim {
    pub width: usize,
    pub height: usize,
    pub top_center: Vec3,
    pub width_m: f32,
    pub rest_height_m: f32,
    pub pin_mode: ClothPinMode,
    pub positions: Vec<Vec3>,
    pub prev_positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub inv_masses: Vec<f32>,
    pub isolated: Vec<bool>,
    pub constraints: Vec<DistanceConstraint>,
    pub tri_broken: Vec<bool>,
    pub obstacles: Vec<ClothBoxObstacle>,
    pub wind_base: Vec3,
    pub wind_gust_amp: f32,
    pub wind_turbulence: f32,
    pub tear_ratio: f32,
    pub max_tears_per_step: usize,
    pub torn_count: usize,
    pub gravity: Vec3,
    pub damping: f32,
    pub last_obstacle_hits: usize,
    pub last_step_ms: f32,
    pub active_tool: ClothTool,
    pub projectiles: Vec<ClothProjectile>,
    pub grabbed: Option<(usize, f32, Vec3)>,
}

impl ClothSim {
    pub fn new(width: usize, height: usize, top_center: Vec3, width_m: f32, height_m: f32) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let n = w * h;
        let dx = width_m / (w - 1) as f32;
        let dy = height_m / (h - 1) as f32;

        let mut positions = Vec::with_capacity(n);
        let mut inv_masses = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                let px = top_center.x - width_m * 0.5 + x as f32 * dx;
                let py = top_center.y - y as f32 * dy;
                positions.push(Vec3::new(px, py, top_center.z));
                let pinned = y == 0 && (x == 0 || x == w - 1);
                inv_masses.push(if pinned { 0.0 } else { 1.0 });
            }
        }
        let prev_positions = positions.clone();
        let velocities = vec![Vec3::ZERO; n];

        let idx = |x: usize, y: usize| y * w + x;
        let mut constraints = Vec::new();
        let mut add = |a: usize, b: usize, compliance: f32, is_tearable: bool| {
            let rest_len = (positions[b] - positions[a]).length();
            if rest_len > 1e-6 {
                constraints.push(DistanceConstraint {
                    a,
                    b,
                    rest_len,
                    compliance,
                    is_tearable,
                    broken: false,
                });
            }
        };

        // Scale compliance and node inverse mass with resolution so total cloth mass & stiffness stay constant.
        let scale = (w.max(h) as f32 / 24.0).max(1.0);
        let inv_s2 = 1.0 / (scale * scale);
        let node_inv_mass = scale * scale;
        for im in &mut inv_masses {
            if *im > 0.0 {
                *im = node_inv_mass;
            }
        }
        let c_struct = 1e-5 * inv_s2;
        let c_shear = 5e-5 * inv_s2;
        let c_bend = 4e-3 * inv_s2;
        let max_tears = ((6.0 * scale).round() as usize).clamp(6, 14);

        // Structural (stretch), shear (diagonal), and skip-1 bending constraints.
        for y in 0..h {
            for x in 0..w {
                if x + 1 < w {
                    add(idx(x, y), idx(x + 1, y), c_struct, true);
                }
                if y + 1 < h {
                    add(idx(x, y), idx(x, y + 1), c_struct, true);
                }
                if x + 1 < w && y + 1 < h {
                    add(idx(x, y), idx(x + 1, y + 1), c_shear, true);
                    add(idx(x + 1, y), idx(x, y + 1), c_shear, true);
                }
                if x + 2 < w {
                    add(idx(x, y), idx(x + 2, y), c_bend, false);
                }
                if y + 2 < h {
                    add(idx(x, y), idx(x, y + 2), c_bend, false);
                }
            }
        }

        let tri_count = (w - 1) * (h - 1) * 2;
        Self {
            width: w,
            height: h,
            top_center,
            width_m,
            rest_height_m: height_m,
            pin_mode: ClothPinMode::TwoCorners,
            positions,
            prev_positions,
            velocities,
            inv_masses,
            isolated: vec![false; n],
            constraints,
            tri_broken: vec![false; tri_count],
            obstacles: Vec::new(),
            wind_base: Vec3::new(0.5, 0.1, 7.5),
            wind_gust_amp: 3.5,
            wind_turbulence: 1.0,
            tear_ratio: 1.65,
            max_tears_per_step: max_tears,
            torn_count: 0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            damping: 0.02,
            last_obstacle_hits: 0,
            last_step_ms: 0.0,
            active_tool: ClothTool::GrabPull,
            projectiles: Vec::new(),
            grabbed: None,
        }
    }

    pub fn recommended_substeps(&self) -> usize {
        let m = self.width.max(self.height);
        if m >= 44 {
            12
        } else if m >= 32 {
            10
        } else {
            8
        }
    }

    pub fn set_pin_mode(&mut self, mode: ClothPinMode) {
        self.pin_mode = mode;
        self.reset();
    }

    pub fn reset(&mut self) {
        let w = self.width;
        let h = self.height;
        let dx = self.width_m / (w - 1) as f32;
        let dy = self.rest_height_m / (h - 1) as f32;
        let drape_center = self
            .obstacles
            .first()
            .map(|o| (o.min + o.max) * 0.5)
            .unwrap_or(self.top_center);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (pos, pinned) = match self.pin_mode {
                    ClothPinMode::TwoCorners => (
                        Vec3::new(
                            self.top_center.x - self.width_m * 0.5 + x as f32 * dx,
                            self.top_center.y - y as f32 * dy,
                            self.top_center.z,
                        ),
                        y == 0 && (x == 0 || x == w - 1),
                    ),
                    ClothPinMode::TopEdge => (
                        Vec3::new(
                            self.top_center.x - self.width_m * 0.5 + x as f32 * dx,
                            self.top_center.y - y as f32 * dy,
                            self.top_center.z,
                        ),
                        y == 0,
                    ),
                    ClothPinMode::Drape => (
                        Vec3::new(
                            drape_center.x - self.width_m * 0.5 + x as f32 * dx,
                            self.top_center.y,
                            drape_center.z - self.rest_height_m * 0.5 + y as f32 * dy,
                        ),
                        false,
                    ),
                };
                self.positions[i] = pos;
                self.prev_positions[i] = pos;
                self.velocities[i] = Vec3::ZERO;
                let scale = (w.max(h) as f32 / 24.0).max(1.0);
                self.inv_masses[i] = if pinned { 0.0 } else { scale * scale };
            }
        }
        for c in &mut self.constraints {
            c.broken = false;
        }
        self.tri_broken.fill(false);
        self.isolated.fill(false);
        self.torn_count = 0;
        self.last_obstacle_hits = 0;
        self.projectiles.clear();
        self.grabbed = None;
    }

    pub fn throw_projectile(&mut self, pos: Vec3, vel: Vec3, radius: f32) {
        if self.projectiles.len() >= 8 {
            self.projectiles.remove(0);
        }
        self.projectiles.push(ClothProjectile {
            pos,
            vel,
            radius: radius.clamp(0.15, 1.2),
            age: 0.0,
        });
    }

    pub fn begin_grab(&mut self, ray_orig: Vec3, ray_dir: Vec3) -> bool {
        let dir = ray_dir.normalize_or(Vec3::NEG_Z);
        let mut best: Option<(f32, usize, f32)> = None;
        for (i, &p) in self.positions.iter().enumerate() {
            if self.inv_masses[i] <= 0.0 {
                continue;
            }
            let rel = p - ray_orig;
            let t = rel.dot(dir);
            if t < 0.1 {
                continue;
            }
            let closest = ray_orig + dir * t;
            let d = closest.distance(p);
            if d <= 0.45 && best.is_none_or(|(bd, _, _)| d < bd) {
                best = Some((d, i, t));
            }
        }
        if let Some((_, idx, t)) = best {
            self.grabbed = Some((idx, t, ray_orig + dir * t));
            true
        } else {
            false
        }
    }

    pub fn update_grab(&mut self, ray_orig: Vec3, ray_dir: Vec3) {
        if let Some((_, t, target)) = &mut self.grabbed {
            let dir = ray_dir.normalize_or(Vec3::NEG_Z);
            let next = ray_orig + dir * *t;
            if next.is_finite() {
                *target = next;
            }
        }
    }

    pub fn end_grab(&mut self) {
        self.grabbed = None;
    }

    pub fn cut_near_ray(&mut self, ray_orig: Vec3, ray_dir: Vec3, radius: f32) -> usize {
        let dir = ray_dir.normalize_or(Vec3::NEG_Z);
        let mut newly = Vec::new();
        for c in &mut self.constraints {
            if c.broken || !c.is_tearable {
                continue;
            }
            if self.inv_masses[c.a] <= 0.0 || self.inv_masses[c.b] <= 0.0 {
                continue;
            }
            let pa = self.positions[c.a];
            let pb = self.positions[c.b];
            if ray_segment_dist(ray_orig, dir, pa, pb) <= radius {
                c.broken = true;
                self.torn_count += 1;
                newly.push((c.a, c.b));
            }
        }
        let count = newly.len();
        for (a, b) in newly {
            self.mark_triangles_for_broken_edge(a, b);
        }
        if count > 0 {
            self.prune_isolated_nodes();
            self.break_crossing_bending();
        }
        count
    }

    /// Breaks skip-1 bending constraints whose underlying structural edge or middle node is broken.
    fn break_crossing_bending(&mut self) {
        let broken_edges: std::collections::HashSet<(usize, usize)> = self
            .constraints
            .iter()
            .filter(|c| c.broken && c.is_tearable)
            .map(|c| (c.a.min(c.b), c.a.max(c.b)))
            .collect();
        for c in &mut self.constraints {
            if c.broken || c.is_tearable {
                continue;
            }
            let mid = (c.a + c.b) / 2;
            let e1 = (c.a.min(mid), c.a.max(mid));
            let e2 = (mid.min(c.b), mid.max(c.b));
            if broken_edges.contains(&e1)
                || broken_edges.contains(&e2)
                || self.isolated[c.a]
                || self.isolated[c.b]
                || self.isolated[mid]
            {
                c.broken = true;
            }
        }
    }

    /// BFS from pinned (`inv_mass == 0`) nodes over all intact constraints.
    pub fn pin_reachable_mask(&self) -> Vec<bool> {
        let n = self.positions.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for c in &self.constraints {
            if !c.broken {
                adj[c.a].push(c.b);
                adj[c.b].push(c.a);
            }
        }
        let mut visited = vec![false; n];
        let mut queue = std::collections::VecDeque::new();
        for (i, &im) in self.inv_masses.iter().enumerate() {
            if im <= 0.0 {
                visited[i] = true;
                queue.push_back(i);
            }
        }
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        visited
    }

    /// Detaches and damps dangling nodes with fewer than 3 intact tearable neighbors.
    fn prune_isolated_nodes(&mut self) {
        let n = self.positions.len();
        let mut deg = vec![0u8; n];
        for _ in 0..2 {
            deg.fill(0);
            for c in &self.constraints {
                if !c.broken && c.is_tearable {
                    deg[c.a] = deg[c.a].saturating_add(1);
                    deg[c.b] = deg[c.b].saturating_add(1);
                }
            }
            let mut pruned_edges = Vec::new();
            for i in 0..n {
                if self.inv_masses[i] > 0.0 && deg[i] > 0 && deg[i] < 3 {
                    self.isolated[i] = true;
                    self.velocities[i] *= 0.45;
                }
            }
            for c in &mut self.constraints {
                if !c.broken && c.is_tearable && (self.isolated[c.a] || self.isolated[c.b]) {
                    c.broken = true;
                    self.torn_count += 1;
                    pruned_edges.push((c.a, c.b));
                }
            }
            if pruned_edges.is_empty() {
                break;
            }
            for (a, b) in pruned_edges {
                self.mark_triangles_for_broken_edge(a, b);
            }
        }
    }

    fn mark_triangles_for_broken_edge(&mut self, a: usize, b: usize) {
        let w = self.width;
        let h = self.height;
        let mut ti = 0usize;
        for y in 0..(h - 1) {
            for x in 0..(w - 1) {
                let i00 = y * w + x;
                let i10 = i00 + 1;
                let i01 = i00 + w;
                let i11 = i01 + 1;
                for tri in [(i00, i10, i11), (i00, i11, i01)] {
                    let has_a = tri.0 == a || tri.1 == a || tri.2 == a;
                    let has_b = tri.0 == b || tri.1 == b || tri.2 == b;
                    if has_a && has_b {
                        self.tri_broken[ti] = true;
                    }
                    ti += 1;
                }
            }
        }
    }

    pub fn step(&mut self, time_sec: f32, dt_sec: f32, substeps: usize) {
        let t_start = std::time::Instant::now();
        let dt_clamped = dt_sec.clamp(1e-5, 0.05);
        let steps = substeps.max(1);
        let h = dt_clamped / steps as f32;
        let h2 = h * h;
        let n = self.positions.len();
        let w = self.width;
        let gh = self.height;
        let mut lambdas = vec![0.0_f32; self.constraints.len()];
        let mut aero_acc = vec![Vec3::ZERO; n];
        let mut newly_broken: Vec<(usize, usize)> = Vec::new();
        let mut tears_this_step = 0usize;
        self.last_obstacle_hits = 0;

        for s in 0..steps {
            let t = time_sec + s as f32 * h;
            aero_acc.fill(Vec3::ZERO);

            // 1. Aerodynamic wind pressure + 3-octave spatio-temporal turbulence per triangle.
            if self.wind_base.length_squared() > 1e-6
                || self.wind_gust_amp.abs() > 1e-6
                || self.wind_turbulence > 1e-4
            {
                let turb = self.wind_turbulence.clamp(0.0, 4.0);
                let mut ti = 0usize;
                for y in 0..(gh - 1) {
                    for x in 0..(w - 1) {
                        let i00 = y * w + x;
                        let i10 = i00 + 1;
                        let i01 = i00 + w;
                        let i11 = i01 + 1;
                        for (a, b, c) in [(i00, i10, i11), (i00, i11, i01)] {
                            if self.tri_broken[ti] {
                                ti += 1;
                                continue;
                            }
                            ti += 1;
                            let pa = self.positions[a];
                            let pb = self.positions[b];
                            let pc = self.positions[c];
                            let cross = (pb - pa).cross(pc - pa);
                            let double_area = cross.length();
                            if double_area < 1e-6 {
                                continue;
                            }
                            let n_tri = cross / double_area;
                            let area = double_area * 0.5;
                            let center = (pa + pb + pc) * (1.0 / 3.0);
                            let o1 = (t * 1.9 + center.x * 0.7 + center.y * 0.4).sin();
                            let o2 = (t * 4.3 - center.x * 1.6 + center.y * 1.3 + center.z * 0.9)
                                .sin()
                                * 0.55;
                            let o3 = (t * 7.7 + center.x * 3.1 - center.y * 2.7).cos() * 0.28;
                            let swirl = (o1 + o2 + o3) * self.wind_gust_amp * turb;
                            let wind = self.wind_base
                                + Vec3::new(
                                    o2 * self.wind_gust_amp * 0.45 * turb,
                                    o3 * 0.6 * turb,
                                    swirl,
                                );
                            let avg_v =
                                (self.velocities[a] + self.velocities[b] + self.velocities[c])
                                    * (1.0 / 3.0);
                            let rel_v = wind - avg_v;
                            let vn = n_tri.dot(rel_v);
                            let f = (n_tri * (vn * vn.abs() * area * 1.15) + rel_v * (area * 0.35))
                                .clamp_length_max(40.0);
                            let share = f * (1.0 / 3.0);
                            aero_acc[a] += share;
                            aero_acc[b] += share;
                            aero_acc[c] += share;
                        }
                    }
                }
            }

            // 2. Semi-implicit prediction.
            let damp = (1.0 - self.damping * h).clamp(0.0, 1.0);
            for i in 0..n {
                if self.inv_masses[i] <= 0.0 {
                    continue;
                }
                self.prev_positions[i] = self.positions[i];
                let mut v = self.velocities[i] + (self.gravity + aero_acc[i]) * h;
                v = (v * damp).clamp_length_max(MAX_CLOTH_SPEED);
                if v.is_finite() {
                    self.velocities[i] = v;
                    self.positions[i] += v * h;
                } else {
                    self.velocities[i] = Vec3::ZERO;
                }
            }

            // 2b. Velocity-limited spring grab pull (prevents teleport spikes and false tears).
            if let Some((gi, _, target)) = self.grabbed
                && gi < n
                && self.inv_masses[gi] > 0.0
                && target.is_finite()
            {
                const MAX_GRAB_SPEED: f32 = 6.0;
                let delta = target - self.positions[gi];
                let max_step = MAX_GRAB_SPEED * h;
                self.positions[gi] += delta.clamp_length_max(max_step);
            }

            // 3. XPBD Gauss-Seidel distance constraints + capped tearing.
            lambdas.fill(0.0);
            newly_broken.clear();
            for (ci, c) in self.constraints.iter_mut().enumerate() {
                if c.broken {
                    continue;
                }
                // Constraints are public data: a stale index (e.g. after a cloth rebuild) must
                // not index out of bounds.
                if c.a >= n || c.b >= n {
                    continue;
                }
                let wa = self.inv_masses[c.a];
                let wb = self.inv_masses[c.b];
                let w_sum = wa + wb;
                if w_sum <= 0.0 {
                    continue;
                }
                let delta = self.positions[c.b] - self.positions[c.a];
                let len = delta.length();
                if len < 1e-6 || !len.is_finite() {
                    continue;
                }
                let ratio = len / c.rest_len;
                let touches_grab = self
                    .grabbed
                    .is_some_and(|(gi, _, _)| c.a == gi || c.b == gi);
                if c.is_tearable
                    && !touches_grab
                    && self.tear_ratio > 1.0
                    && wa > 0.0
                    && wb > 0.0
                    && tears_this_step < self.max_tears_per_step
                    && ratio > self.tear_ratio
                {
                    c.broken = true;
                    self.torn_count += 1;
                    tears_this_step += 1;
                    self.velocities[c.a] *= 0.55;
                    self.velocities[c.b] *= 0.55;
                    newly_broken.push((c.a, c.b));
                    continue;
                }
                let err = len - c.rest_len;
                let mut eff_compliance = c.compliance;
                if c.is_tearable && self.tear_ratio > 1.0 && ratio > self.tear_ratio * 0.88 {
                    let t_rel = ((ratio - self.tear_ratio * 0.88) / (self.tear_ratio * 0.12))
                        .clamp(0.0, 1.0);
                    eff_compliance *= 1.0 + 18.0 * t_rel * t_rel;
                }
                let alpha = eff_compliance / h2;
                let dl = -(err + alpha * lambdas[ci]) / (w_sum + alpha);
                lambdas[ci] += dl;
                let corr = (delta / len) * dl;
                if corr.is_finite() {
                    self.positions[c.a] -= corr * wa;
                    self.positions[c.b] += corr * wb;
                }
            }
            if !newly_broken.is_empty() {
                for &(a, b) in &newly_broken {
                    self.mark_triangles_for_broken_edge(a, b);
                }
                self.prune_isolated_nodes();
                self.break_crossing_bending();
            }

            // 4. Rounded-box SDF obstacle collision + tighter contact damping (avoids needle spikes).
            for obs in &self.obstacles {
                let center = (obs.min + obs.max) * 0.5;
                let half = (obs.max - obs.min) * 0.5;
                let fillet = obs.padding.max(0.06);
                for i in 0..n {
                    if self.inv_masses[i] <= 0.0 {
                        continue;
                    }
                    let p = self.positions[i];
                    let rel = p - center;
                    let q = rel.abs() - half;
                    let outside = q.max(Vec3::ZERO);
                    let out_sq = outside.length_squared();
                    if out_sq > 1e-8 {
                        let d_out = out_sq.sqrt();
                        if d_out < fillet {
                            let sgn = Vec3::new(
                                if rel.x >= 0.0 { 1.0 } else { -1.0 },
                                if rel.y >= 0.0 { 1.0 } else { -1.0 },
                                if rel.z >= 0.0 { 1.0 } else { -1.0 },
                            );
                            let n_dir = (outside / d_out) * sgn;
                            let np = p + n_dir * (fillet - d_out);
                            self.positions[i] = np;
                            self.prev_positions[i] = self.prev_positions[i].lerp(np, 0.65);
                            self.last_obstacle_hits += 1;
                        }
                    } else {
                        let dx = half.x + fillet - rel.x.abs();
                        let dy = half.y + fillet - rel.y.abs();
                        let dz = half.z + fillet - rel.z.abs();
                        let np = if dx <= dy && dx <= dz {
                            Vec3::new(
                                center.x
                                    + (half.x + fillet) * if rel.x >= 0.0 { 1.0 } else { -1.0 },
                                p.y,
                                p.z,
                            )
                        } else if dy <= dz {
                            Vec3::new(
                                p.x,
                                center.y
                                    + (half.y + fillet) * if rel.y >= 0.0 { 1.0 } else { -1.0 },
                                p.z,
                            )
                        } else {
                            Vec3::new(
                                p.x,
                                p.y,
                                center.z
                                    + (half.z + fillet) * if rel.z >= 0.0 { 1.0 } else { -1.0 },
                            )
                        };
                        self.positions[i] = np;
                        self.prev_positions[i] = self.prev_positions[i].lerp(np, 0.65);
                        self.last_obstacle_hits += 1;
                    }
                }
            }
            for i in 0..n {
                if self.inv_masses[i] > 0.0 && self.positions[i].y < 0.02 {
                    self.positions[i].y = 0.02;
                    self.prev_positions[i] = self.prev_positions[i].lerp(self.positions[i], 0.70);
                }
            }

            // 4b. Thrown sphere projectile step & cloth collision.
            for proj in &mut self.projectiles {
                proj.age += h;
                proj.vel.y += self.gravity.y * h;
                proj.pos += proj.vel * h;
                if proj.pos.y < proj.radius {
                    proj.pos.y = proj.radius;
                    proj.vel.y = -proj.vel.y * 0.45;
                    proj.vel.x *= 0.85;
                    proj.vel.z *= 0.85;
                }
                let r_pad = proj.radius + 0.04;
                let r2 = r_pad * r_pad;
                for i in 0..n {
                    if self.inv_masses[i] <= 0.0 {
                        continue;
                    }
                    let delta = self.positions[i] - proj.pos;
                    let d2 = delta.length_squared();
                    if d2 < r2 {
                        let d = d2.sqrt();
                        let n_dir = if d > 1e-4 { delta / d } else { Vec3::Z };
                        let np = proj.pos + n_dir * r_pad;
                        self.positions[i] = np;
                        self.prev_positions[i] = self.prev_positions[i].lerp(np, 0.25);
                        proj.vel -= n_dir * 0.08;
                        self.last_obstacle_hits += 1;
                    }
                }
            }

            // 5. Velocity update & NaN/explosion guard.
            for i in 0..n {
                if self.inv_masses[i] <= 0.0 {
                    self.velocities[i] = Vec3::ZERO;
                    continue;
                }
                let p = self.positions[i];
                let prev = self.prev_positions[i];
                if !p.is_finite() {
                    self.positions[i] = prev;
                    self.velocities[i] = Vec3::ZERO;
                    continue;
                }
                let mut v = ((p - prev) / h).clamp_length_max(MAX_CLOTH_SPEED);
                if self.isolated[i] {
                    v *= 0.90;
                }
                self.velocities[i] = if v.is_finite() { v } else { Vec3::ZERO };
            }
        }
        self.projectiles
            .retain(|p| p.age < 6.0 && p.pos.is_finite());
        self.last_step_ms = t_start.elapsed().as_secs_f32() * 1000.0;
    }

    pub fn write_double_sided_vertices(&self) -> Vec<([f32; 3], [f32; 3])> {
        let mut out = Vec::with_capacity(self.positions.len() * 2);
        let mut normals = Vec::new();
        self.write_double_sided_vertices_into(&mut out, &mut normals);
        out
    }

    /// Fills `out` with the double-sided vertex stream, reusing `out` and `normals_scratch` so
    /// a caller that keeps its buffers warm performs no allocation (the cloth mesh is rebuilt
    /// every frame).
    pub fn write_double_sided_vertices_into(
        &self,
        out: &mut Vec<([f32; 3], [f32; 3])>,
        normals_scratch: &mut Vec<Vec3>,
    ) {
        let n = self.positions.len();
        let w = self.width;
        let h = self.height;
        normals_scratch.clear();
        normals_scratch.resize(n, Vec3::ZERO);
        let mut ti = 0usize;
        for y in 0..(h - 1) {
            for x in 0..(w - 1) {
                let i00 = y * w + x;
                let i10 = i00 + 1;
                let i01 = i00 + w;
                let i11 = i01 + 1;
                for (a, b, c) in [(i00, i10, i11), (i00, i11, i01)] {
                    if !self.tri_broken[ti] {
                        let fn_ = (self.positions[b] - self.positions[a])
                            .cross(self.positions[c] - self.positions[a]);
                        normals_scratch[a] += fn_;
                        normals_scratch[b] += fn_;
                        normals_scratch[c] += fn_;
                    }
                    ti += 1;
                }
            }
        }
        out.clear();
        out.reserve(n * 2);
        for i in 0..n {
            let nr = normals_scratch[i].normalize_or(Vec3::Z);
            out.push((self.positions[i].to_array(), nr.to_array()));
        }
        for i in 0..n {
            let nr = -normals_scratch[i].normalize_or(Vec3::Z);
            out.push((self.positions[i].to_array(), nr.to_array()));
        }
    }

    /// Emits front and back indices for intact triangles only (vertex indices remain fixed).
    pub fn build_active_double_sided_indices(&self) -> Vec<u32> {
        let n = (self.width * self.height) as u32;
        let mut idx = Vec::with_capacity((self.width - 1) * (self.height - 1) * 12);
        let mut ti = 0usize;
        for y in 0..(self.height - 1) {
            for x in 0..(self.width - 1) {
                let i00 = (y * self.width + x) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + self.width as u32;
                let i11 = i01 + 1;
                if !self.tri_broken[ti] {
                    idx.extend_from_slice(&[i00, i10, i11, n + i00, n + i11, n + i10]);
                }
                ti += 1;
                if !self.tri_broken[ti] {
                    idx.extend_from_slice(&[i00, i11, i01, n + i00, n + i01, n + i11]);
                }
                ti += 1;
            }
        }
        idx
    }

    pub fn build_double_sided_indices(width: usize, height: usize) -> Vec<u32> {
        let n = (width * height) as u32;
        let mut idx = Vec::with_capacity((width - 1) * (height - 1) * 12);
        for y in 0..(height - 1) {
            for x in 0..(width - 1) {
                let i00 = (y * width + x) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + width as u32;
                let i11 = i01 + 1;
                // Front
                idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                // Back (reversed winding)
                idx.extend_from_slice(&[n + i00, n + i11, n + i10, n + i00, n + i01, n + i11]);
            }
        }
        idx
    }

    /// Returns `(center_sag_m, mean_z_disp_m, max_vel, nan_count)` for telemetry.
    pub fn stats(&self) -> (f32, f32, f32, usize) {
        let mid_top = (self.height / 2) * self.width + self.width / 2;
        let rest_y = self.top_center.y
            - (self.height / 2) as f32 / (self.height - 1) as f32 * self.rest_height_m;
        let center_sag = rest_y - self.positions[mid_top].y;
        let mean_z = self
            .positions
            .iter()
            .map(|p| p.z - self.top_center.z)
            .sum::<f32>()
            / self.positions.len().max(1) as f32;
        let max_v = self
            .velocities
            .iter()
            .map(|v| v.length())
            .fold(0.0_f32, f32::max);
        let nans = self.positions.iter().filter(|p| !p.is_finite()).count();
        (center_sag, mean_z, max_v, nans)
    }
}

fn ray_segment_dist(ray_orig: Vec3, ray_dir: Vec3, a: Vec3, b: Vec3) -> f32 {
    let mut best = f32::MAX;
    for frac in [0.25_f32, 0.5_f32, 0.75_f32] {
        let p = a.lerp(b, frac);
        let t = (p - ray_orig).dot(ray_dir);
        if t >= 0.1 {
            let closest = ray_orig + ray_dir * t;
            best = best.min(closest.distance(p));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_constraint_index_is_skipped_instead_of_panicking() {
        let mut cloth = ClothSim::new(6, 6, Vec3::new(0.0, 4.0, 0.0), 2.0, 1.0);
        cloth.constraints.push(DistanceConstraint {
            a: 0,
            b: 9_999,
            rest_len: 0.25,
            compliance: 1e-5,
            is_tearable: false,
            broken: false,
        });
        cloth.step(0.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        assert!(cloth.positions.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn pinned_corners_stay_fixed_while_center_sags_under_gravity() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.wind_base = Vec3::ZERO;
        cloth.wind_gust_amp = 0.0;
        let p0 = cloth.positions[0];
        let pr = cloth.positions[cloth.width - 1];
        for i in 0..90 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        assert!((cloth.positions[0] - p0).length() < 1e-6);
        assert!((cloth.positions[cloth.width - 1] - pr).length() < 1e-6);
        let (sag, _, _, nans) = cloth.stats();
        assert_eq!(nans, 0);
        assert!(
            sag > 0.02 && sag < 1.2,
            "expected realistic center sag in (0.02, 1.2), got {sag}"
        );
    }

    #[test]
    fn wind_field_deflects_cloth_along_wind_direction() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.wind_base = Vec3::new(0.0, 0.0, 6.0);
        cloth.wind_gust_amp = 1.5;
        for i in 0..90 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let (_, mean_z, max_v, nans) = cloth.stats();
        assert_eq!(nans, 0);
        assert!(
            mean_z > 0.15,
            "expected positive wind deflection, got {mean_z}"
        );
        assert!(max_v <= MAX_CLOTH_SPEED + 1e-3);
    }

    #[test]
    fn box_collision_prevents_penetration_without_nan() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.wind_base = Vec3::new(0.0, 0.0, 8.0);
        let obs = ClothBoxObstacle {
            min: Vec3::new(-0.5, 2.0, 0.35),
            max: Vec3::new(0.5, 3.5, 1.25),
            padding: 0.03,
        };
        cloth.obstacles.push(obs);
        for i in 0..90 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        for p in &cloth.positions {
            assert!(p.is_finite());
            let inside = p.x > obs.min.x
                && p.x < obs.max.x
                && p.y > obs.min.y
                && p.y < obs.max.y
                && p.z > obs.min.z
                && p.z < obs.max.z;
            assert!(!inside, "cloth node penetrated obstacle: {p:?}");
        }
    }

    #[test]
    fn bending_constraint_stays_stable_at_24x24() {
        let mut cloth = ClothSim::new(24, 24, Vec3::new(0.0, 4.0, 0.0), 4.2, 2.4);
        for i in 0..120 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let (_, _, max_v, nans) = cloth.stats();
        assert_eq!(nans, 0);
        assert!(max_v.is_finite() && max_v < MAX_CLOTH_SPEED + 1e-3);
    }

    #[test]
    fn high_stretch_tears_constraints_without_nan() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.tear_ratio = 1.25;
        let p0 = cloth.positions[0];
        let pr = cloth.positions[cloth.width - 1];
        for y in (cloth.height / 2)..cloth.height {
            for x in 0..cloth.width {
                let i = y * cloth.width + x;
                cloth.positions[i].y -= 2.0;
            }
        }
        for i in 0..60 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        assert!(
            cloth.torn_count > 0,
            "expected high stretch to tear constraints"
        );
        assert!((cloth.positions[0] - p0).length() < 1e-6);
        assert!((cloth.positions[cloth.width - 1] - pr).length() < 1e-6);
        assert!(
            cloth.build_active_double_sided_indices().len()
                < ClothSim::build_double_sided_indices(16, 16).len()
        );
        let (_, _, _, nans) = cloth.stats();
        assert_eq!(nans, 0);
    }

    #[test]
    fn cloth_continues_sagging_smoothly_after_tear() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.tear_ratio = 1.25;
        cloth.wind_base = Vec3::ZERO;
        cloth.wind_gust_amp = 0.0;
        for y in (cloth.height / 2)..cloth.height {
            for x in 0..cloth.width {
                cloth.positions[y * cloth.width + x].y -= 1.8;
            }
        }
        for i in 0..30 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        assert!(cloth.torn_count > 0);
        let mid = (cloth.height / 2) * cloth.width + cloth.width / 2;
        let y_before = cloth.positions[mid].y;
        for i in 30..120 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let (_, _, max_v, nans) = cloth.stats();
        assert_eq!(nans, 0);
        assert!(max_v.is_finite() && max_v <= MAX_CLOTH_SPEED + 1e-3);
        assert!(cloth.positions[mid].y < y_before + 0.5);
    }

    #[test]
    fn projectile_impacts_cloth_without_nan() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.throw_projectile(Vec3::new(0.0, 3.0, 1.5), Vec3::new(0.0, 0.5, -9.0), 0.45);
        for i in 0..45 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let (_, _, _, nans) = cloth.stats();
        assert_eq!(nans, 0);
    }

    #[test]
    fn knife_cut_and_grab_pull_modify_cloth_cleanly() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        let cuts = cloth.cut_near_ray(Vec3::new(0.0, 3.0, 5.0), Vec3::NEG_Z, 0.45);
        assert!(cuts > 0);
        assert!(cloth.torn_count >= cuts);

        let grabbed = cloth.begin_grab(Vec3::new(-1.0, 2.5, 5.0), Vec3::NEG_Z);
        assert!(grabbed);
        cloth.update_grab(Vec3::new(-1.0, 2.5, 5.0), Vec3::new(0.1, -0.1, -1.0));
        cloth.step(0.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        cloth.end_grab();
        let (_, _, _, nans) = cloth.stats();
        assert_eq!(nans, 0);
    }

    #[test]
    fn isolated_nodes_under_three_neighbors_are_pruned_and_damped() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        // Break 2 tearable edges touching the bottom-left corner (leaves 1 < 3).
        let corner = (cloth.height - 1) * cloth.width;
        let mut broke = 0;
        for c in &mut cloth.constraints {
            if c.is_tearable && (c.a == corner || c.b == corner) && broke < 2 {
                c.broken = true;
                broke += 1;
            }
        }
        cloth.prune_isolated_nodes();
        assert!(
            cloth.isolated[corner],
            "expected dangling corner to be pruned"
        );
        let (_, _, _, nans) = cloth.stats();
        assert_eq!(nans, 0);
    }

    #[test]
    fn drape_over_box_settles_smoothly_without_spikes_or_nan() {
        let mut cloth = ClothSim::new(24, 24, Vec3::new(0.0, 3.85, 0.0), 4.2, 2.4);
        cloth.obstacles.push(ClothBoxObstacle {
            min: Vec3::new(-0.45, 2.1, 0.0),
            max: Vec3::new(0.45, 3.0, 0.9),
            padding: 0.06,
        });
        cloth.wind_base = Vec3::ZERO;
        cloth.wind_gust_amp = 0.0;
        cloth.set_pin_mode(ClothPinMode::Drape);
        for i in 0..120 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let (_, _, max_v, nans) = cloth.stats();
        assert_eq!(nans, 0);
        assert!(max_v < MAX_CLOTH_SPEED + 1e-3);
        assert!(
            cloth.last_obstacle_hits > 0,
            "expected drape contact with box"
        );
    }

    #[test]
    fn knife_cut_across_top_drops_bottom_piece_under_gravity() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.wind_base = Vec3::ZERO;
        cloth.wind_gust_amp = 0.0;
        let bottom_mid = (cloth.height - 1) * cloth.width + cloth.width / 2;
        let y_start = cloth.positions[bottom_mid].y;

        for s in 0..=12 {
            let x = -2.2 + (s as f32 / 12.0) * 4.4;
            let _ = cloth.cut_near_ray(Vec3::new(x, 3.4, 4.0), Vec3::NEG_Z, 0.28);
        }
        let reachable = cloth.pin_reachable_mask();
        assert!(
            !reachable[bottom_mid],
            "bottom piece should be disconnected from pinned corners after cut"
        );
        for i in 0..90 {
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        let drop = y_start - cloth.positions[bottom_mid].y;
        assert!(
            drop > 0.8,
            "expected detached bottom piece to fall > 0.8m, got {drop}"
        );
        assert_eq!(cloth.stats().3, 0);
    }

    #[test]
    fn grab_pull_moves_node_smoothly_without_accidental_tearing() {
        let mut cloth = ClothSim::new(16, 16, Vec3::new(0.0, 4.0, 0.0), 4.0, 2.0);
        cloth.tear_ratio = 1.65;
        let mid = (cloth.height / 2) * cloth.width + cloth.width / 2;
        let start_z = cloth.positions[mid].z;
        assert!(cloth.begin_grab(cloth.positions[mid] + Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z));
        for i in 0..45 {
            cloth.update_grab(
                cloth.positions[mid] + Vec3::new(0.0, 0.0, 3.0),
                Vec3::new(0.0, 0.0, -1.0),
            );
            cloth.step(i as f32 / 60.0, 1.0 / 60.0, DEFAULT_CLOTH_SUBSTEPS);
        }
        cloth.end_grab();
        assert_eq!(
            cloth.torn_count, 0,
            "grab pull should not accidentally tear adjacent constraints"
        );
        assert!(cloth.positions[mid].z >= start_z - 0.5);
        assert_eq!(cloth.stats().3, 0);
    }

    #[test]
    fn high_res_36x36_and_48x48_stay_stiff_and_finite() {
        for res in [36usize, 48usize] {
            let mut cloth = ClothSim::new(res, res, Vec3::new(0.0, 3.85, 0.0), 4.2, 2.4);
            let sub = cloth.recommended_substeps();
            for i in 0..60 {
                cloth.step(i as f32 / 60.0, 1.0 / 60.0, sub);
            }
            let (sag, _, max_v, nans) = cloth.stats();
            assert_eq!(nans, 0, "NaN detected at {res}x{res}");
            assert!(sag < 0.8, "excessive sag {sag} at {res}x{res}");
            assert!(max_v.is_finite() && max_v <= MAX_CLOTH_SPEED + 1e-3);
        }
    }
}
