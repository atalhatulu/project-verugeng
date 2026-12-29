//! Physical sun and Hillaire 2020 atmosphere baseline parameters.

use glam::Vec3;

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
}

/// Baseline Earth-scale scattering constants compatible with Hillaire (2020) LUTs.
#[derive(Debug, Clone)]
pub struct AtmosphereParams {
    pub planet_radius_km: f32,
    pub atmosphere_radius_km: f32,
    pub rayleigh_scattering: Vec3,
    pub mie_scattering: Vec3,
    pub mie_anisotropy_g: f32,
    pub ozone_absorption: Vec3,
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            planet_radius_km: 6360.0,
            atmosphere_radius_km: 6460.0,
            rayleigh_scattering: Vec3::new(5.802e-3, 13.558e-3, 33.1e-3),
            mie_scattering: Vec3::splat(3.996e-3),
            mie_anisotropy_g: 0.8,
            ozone_absorption: Vec3::new(0.65e-3, 1.881e-3, 0.085e-3),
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
}
