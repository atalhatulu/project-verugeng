//! Physical sun and Hillaire 2020 atmosphere baseline parameters.

use std::f32::consts::TAU;

use glam::Vec3;

/// Real-time duration of one full 24-hour in-game day (48 minutes).
pub const GAME_DAY_SECONDS: f64 = 48.0 * 60.0;
/// Time acceleration multipliers cycled with the `T` key.
pub const TIME_SPEED_PRESETS: [f64; 3] = [1.0, 60.0, 240.0];

const MIN_SUN_ELEVATION_RAD: f32 = -55.0_f32.to_radians();
const MAX_SUN_ELEVATION_RAD: f32 = 88.0_f32.to_radians();
const LATITUDE_RAD: f32 = 46.0_f32.to_radians();
const SOLAR_DECLINATION_RAD: f32 = 15.0_f32.to_radians();
const ORBIT_NORTH_OFFSET_RAD: f32 = -76.0_f32.to_radians();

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
            azimuth_rad: 52.0_f32.to_radians(),
            elevation_rad: 19.0_f32.to_radians(),
            illuminance_lux: 110_000.0,
            color_rgb: Vec3::new(1.0, 0.94, 0.86),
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

    /// Positions the sun using a 46°N Alpine latitude and +15° late-spring declination.
    /// Sunrise is ~04:56, solar noon reaches ~+59°, sunset is ~19:04, midnight is ~-29°.
    pub fn set_from_time_of_day(&mut self, hours: f64) {
        let h = hours.rem_euclid(24.0);
        let hour_angle = (((h - 12.0) / 24.0) * std::f64::consts::TAU) as f32;
        let (sin_h, cos_h) = hour_angle.sin_cos();
        let (sin_lat, cos_lat) = LATITUDE_RAD.sin_cos();
        let (sin_dec, cos_dec) = SOLAR_DECLINATION_RAD.sin_cos();

        let sin_e = (sin_lat * sin_dec + cos_lat * cos_dec * cos_h).clamp(-1.0, 1.0);
        self.elevation_rad = sin_e
            .asin()
            .clamp(MIN_SUN_ELEVATION_RAD, MAX_SUN_ELEVATION_RAD);

        let east = -cos_dec * sin_h;
        let north = sin_dec * cos_lat - cos_dec * sin_lat * cos_h;
        self.azimuth_rad = (east.atan2(north) + ORBIT_NORTH_OFFSET_RAD).rem_euclid(TAU);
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

    #[test]
    fn game_day_is_48_real_minutes() {
        assert_eq!(GAME_DAY_SECONDS, 2880.0);
        assert_eq!(TIME_SPEED_PRESETS, [1.0, 60.0, 240.0]);
    }

    #[test]
    fn orbit_places_noon_high_and_midnight_below_horizon() {
        let mut sun = SunState::default();
        sun.set_from_time_of_day(12.0);
        assert!(sun.elevation_rad.to_degrees() > 55.0);

        sun.set_from_time_of_day(0.0);
        assert!(sun.elevation_rad.to_degrees() < -20.0);

        sun.set_from_time_of_day(5.0);
        assert!(sun.elevation_rad.to_degrees().abs() < 3.0);

        sun.set_from_time_of_day(19.0);
        assert!(sun.elevation_rad.to_degrees().abs() < 3.0);

        let mut sun_wrap = SunState::default();
        sun.set_from_time_of_day(7.55);
        sun_wrap.set_from_time_of_day(31.55);
        assert!((sun.elevation_rad - sun_wrap.elevation_rad).abs() < 1e-5);
        assert!((sun.azimuth_rad - sun_wrap.azimuth_rad).abs() < 1e-5);
    }
}
