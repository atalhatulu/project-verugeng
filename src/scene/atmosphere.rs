//! Physical sun and Hillaire 2020 atmosphere baseline parameters.

use glam::Vec3;

const MIN_SUN_ELEVATION_RAD: f32 = -5.0_f32.to_radians();
const MAX_SUN_ELEVATION_RAD: f32 = 88.0_f32.to_radians();

#[derive(Debug, Clone)]
pub struct SunState {
    pub azimuth_rad: f32,
    pub elevation_rad: f32,
    pub illuminance_lux: f32,
    pub color_rgb: Vec3,
}

impl Default for SunState {
    fn default() -> Self {
        Self {
            azimuth_rad: 38.0_f32.to_radians(),
            elevation_rad: 24.0_f32.to_radians(),
            illuminance_lux: 110_000.0,
            color_rgb: Vec3::new(1.0, 0.96, 0.90),
        }
    }
}

impl SunState {
    /// Unit vector pointing from the scene toward the sun disk.
    pub fn direction(&self) -> Vec3 {
        let (sin_e, cos_e) = self.elevation_rad.sin_cos();
        let (sin_a, cos_a) = self.azimuth_rad.sin_cos();
        Vec3::new(sin_a * cos_e, sin_e, cos_a * cos_e).normalize()
    }

    pub fn adjust(&mut self, delta_azimuth: f32, delta_elevation: f32) {
        self.azimuth_rad += delta_azimuth;
        self.elevation_rad = (self.elevation_rad + delta_elevation)
            .clamp(MIN_SUN_ELEVATION_RAD, MAX_SUN_ELEVATION_RAD);
    }
}

/// Baseline Earth-scale scattering constants compatible with Hillaire (2020) LUTs.
#[derive(Debug, Clone)]
pub struct AtmosphereParams {
    pub planet_radius_km: f32,
    pub atmosphere_radius_km: f32,
    pub rayleigh_scattering: Vec3,
    pub rayleigh_scale_height_km: f32,
    pub mie_scattering: Vec3,
    pub mie_scale_height_km: f32,
    pub mie_anisotropy_g: f32,
    pub ozone_absorption: Vec3,
    pub ground_albedo: Vec3,
    pub exposure_ev: f32,
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            planet_radius_km: 6360.0,
            atmosphere_radius_km: 6460.0,
            rayleigh_scattering: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3),
            rayleigh_scale_height_km: 8.0,
            mie_scattering: Vec3::splat(3.996e-3),
            mie_scale_height_km: 1.2,
            mie_anisotropy_g: 0.8,
            ozone_absorption: Vec3::new(0.65e-3, 1.881e-3, 0.085e-3),
            ground_albedo: Vec3::new(0.18, 0.20, 0.22),
            exposure_ev: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_direction_is_unit_length_and_points_up_at_zenith() {
        let mut sun = SunState::default();
        assert!((sun.direction().length() - 1.0).abs() < 1e-5);

        sun.elevation_rad = std::f32::consts::FRAC_PI_2;
        let dir = sun.direction();
        assert!((dir.y - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sun_elevation_is_clamped_to_twilight_and_near_zenith() {
        let mut sun = SunState::default();
        sun.adjust(0.0, -5.0);
        assert!(sun.elevation_rad >= MIN_SUN_ELEVATION_RAD);
        sun.adjust(0.0, 10.0);
        assert!(sun.elevation_rad <= MAX_SUN_ELEVATION_RAD);
    }
}
