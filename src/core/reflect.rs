//! Runtime reflection metadata and the `#[derive(Reflect)]` re-export.
//!
//! The trait is the data source for generated UI and serialization (roadmap audit A row 5):
//! every derived struct reports
//! - [`Reflect::fields`]: static [`FieldDesc`] metadata (name + [`FieldKind`]) in declaration
//!   order, enough to build an Inspector row per field without touching the values;
//! - [`Reflect::get_field`]: reads a field into a uniform [`FieldValue`];
//! - [`Reflect::set_field`]: writes a [`FieldValue`] back, rejecting unknown names
//!   ([`ReflectError::UnknownField`]) and wrong value kinds ([`ReflectError::TypeMismatch`]).
//!
//! `FieldKind` names the value vocabulary the engine currently exposes to the editor
//! (`F32`, `Bool`, `Vec3` for `[f32; 3]`, `String`). Types outside that vocabulary
//! (`Option<f32>`, enums, nested structs) are opted out with `#[reflect(skip)]`.
//!
//! The derive lives in the `verugeng_derive` proc-macro crate and is re-exported here, so
//! `use verugeng::reflect::Reflect;` brings both the trait and the derive macro into scope.

pub use verugeng_derive::Reflect;

use std::fmt;

/// Runtime type tag of a reflected field or [`FieldValue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldKind {
    /// `f32`
    F32,
    /// `bool`
    Bool,
    /// `[f32; 3]` (editor label: Vec3)
    Vec3,
    /// `String`
    String,
}

impl FieldKind {
    /// Short label for logs and Inspector headers.
    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Bool => "Bool",
            Self::Vec3 => "Vec3",
            Self::String => "String",
        }
    }
}

impl fmt::Display for FieldKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Static description of one reflected field (Inspector generation reads these).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldDesc {
    /// Source field name, exactly as declared in the struct.
    pub name: &'static str,
    /// Runtime type tag, chosen at derive time.
    pub kind: FieldKind,
}

impl FieldDesc {
    /// Const constructor used by the derive macro's static `FIELDS` table.
    pub const fn new(name: &'static str, kind: FieldKind) -> Self {
        Self { name, kind }
    }
}

/// Uniform, owned field value exchanged through the [`Reflect`] trait.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    F32(f32),
    Bool(bool),
    Vec3([f32; 3]),
    String(String),
}

impl FieldValue {
    /// The kind tag of this value, comparable against [`FieldDesc::kind`].
    pub fn kind(&self) -> FieldKind {
        match self {
            Self::F32(_) => FieldKind::F32,
            Self::Bool(_) => FieldKind::Bool,
            Self::Vec3(_) => FieldKind::Vec3,
            Self::String(_) => FieldKind::String,
        }
    }

    /// Reads the value as `f32`, or `None` if it is another kind.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            _ => None,
        }
    }

    /// Reads the value as `bool`, or `None` if it is another kind.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Reads the value as `[f32; 3]`, or `None` if it is another kind.
    pub fn as_vec3(&self) -> Option<[f32; 3]> {
        match self {
            Self::Vec3(v) => Some(*v),
            _ => None,
        }
    }

    /// Reads the value as `&str`, or `None` if it is another kind.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v.as_str()),
            _ => None,
        }
    }

    /// Consumes the value as `f32`, mapping a kind mismatch to [`ReflectError`].
    pub fn expect_f32(self, field: &'static str) -> Result<f32, ReflectError> {
        match self {
            Self::F32(v) => Ok(v),
            other => Err(ReflectError::TypeMismatch {
                field,
                expected: FieldKind::F32,
                found: other.kind(),
            }),
        }
    }

    /// Consumes the value as `bool`, mapping a kind mismatch to [`ReflectError`].
    pub fn expect_bool(self, field: &'static str) -> Result<bool, ReflectError> {
        match self {
            Self::Bool(v) => Ok(v),
            other => Err(ReflectError::TypeMismatch {
                field,
                expected: FieldKind::Bool,
                found: other.kind(),
            }),
        }
    }

    /// Consumes the value as `[f32; 3]`, mapping a kind mismatch to [`ReflectError`].
    pub fn expect_vec3(self, field: &'static str) -> Result<[f32; 3], ReflectError> {
        match self {
            Self::Vec3(v) => Ok(v),
            other => Err(ReflectError::TypeMismatch {
                field,
                expected: FieldKind::Vec3,
                found: other.kind(),
            }),
        }
    }

    /// Consumes the value as `String`, mapping a kind mismatch to [`ReflectError`].
    pub fn expect_string(self, field: &'static str) -> Result<String, ReflectError> {
        match self {
            Self::String(v) => Ok(v),
            other => Err(ReflectError::TypeMismatch {
                field,
                expected: FieldKind::String,
                found: other.kind(),
            }),
        }
    }
}

/// Why a [`Reflect::set_field`] call was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReflectError {
    /// No reflected field with that name exists on the type.
    UnknownField {
        type_name: &'static str,
        field: String,
    },
    /// The field exists but the supplied [`FieldValue`] has a different kind.
    TypeMismatch {
        field: &'static str,
        expected: FieldKind,
        found: FieldKind,
    },
}

impl ReflectError {
    /// Builds [`ReflectError::UnknownField`] (used by derive-generated `set_field`).
    pub fn unknown_field(type_name: &'static str, field: &str) -> Self {
        Self::UnknownField {
            type_name,
            field: field.to_owned(),
        }
    }
}

impl fmt::Display for ReflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownField { type_name, field } => {
                write!(f, "{type_name} has no reflected field `{field}`")
            }
            Self::TypeMismatch {
                field,
                expected,
                found,
            } => write!(
                f,
                "type mismatch for `{field}`: expected {expected}, got {found}"
            ),
        }
    }
}

impl std::error::Error for ReflectError {}

/// Runtime introspection of a struct's fields.
///
/// Implement it with `#[derive(Reflect)]`; the derive supports named structs whose fields are
/// `f32`, `bool`, `[f32; 3]` or `String` (anything else needs `#[reflect(skip)]`).
pub trait Reflect {
    /// Struct name as written in the source, for error messages and Inspector headers.
    fn type_name() -> &'static str;

    /// Static field descriptors in declaration order (skipped fields excluded).
    fn fields() -> &'static [FieldDesc];

    /// Reads `name` into a [`FieldValue`], or `None` when no such reflected field exists.
    fn get_field(&self, name: &str) -> Option<FieldValue>;

    /// Writes `value` into `name`, type-checking it against the declared [`FieldKind`].
    fn set_field(&mut self, name: &str, value: FieldValue) -> Result<(), ReflectError>;

    /// Convenience: field names in declaration order.
    fn field_names() -> impl Iterator<Item = &'static str>
    where
        Self: Sized,
    {
        Self::fields().iter().map(|desc| desc.name)
    }

    /// Convenience: descriptor lookup by name.
    fn field_desc(name: &str) -> Option<FieldDesc>
    where
        Self: Sized,
    {
        Self::fields()
            .iter()
            .copied()
            .find(|desc| desc.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Reflect)]
    struct Probe {
        speed: f32,
        enabled: bool,
        offset: [f32; 3],
        label: String,
        #[reflect(skip)]
        internal: Option<f32>,
    }

    impl Probe {
        fn sample() -> Self {
            Self {
                speed: 2.5,
                enabled: true,
                offset: [1.0, -2.0, 3.5],
                label: "probe".to_owned(),
                internal: Some(9.0),
            }
        }
    }

    #[test]
    fn fields_reports_names_and_kinds_in_declaration_order() {
        assert_eq!(Probe::type_name(), "Probe");
        let fields = Probe::fields();
        assert_eq!(
            fields,
            &[
                FieldDesc::new("speed", FieldKind::F32),
                FieldDesc::new("enabled", FieldKind::Bool),
                FieldDesc::new("offset", FieldKind::Vec3),
                FieldDesc::new("label", FieldKind::String),
            ],
            "skipped field must not appear"
        );
        assert_eq!(
            Probe::field_names().collect::<Vec<_>>(),
            vec!["speed", "enabled", "offset", "label"]
        );
        assert_eq!(
            Probe::field_desc("offset").map(|d| d.kind),
            Some(FieldKind::Vec3)
        );
        assert!(Probe::field_desc("internal").is_none());
    }

    #[test]
    fn get_field_reads_every_kind() {
        let probe = Probe::sample();
        assert_eq!(probe.get_field("speed"), Some(FieldValue::F32(2.5)));
        assert_eq!(probe.get_field("enabled"), Some(FieldValue::Bool(true)));
        assert_eq!(
            probe.get_field("offset"),
            Some(FieldValue::Vec3([1.0, -2.0, 3.5]))
        );
        assert_eq!(
            probe.get_field("label"),
            Some(FieldValue::String("probe".to_owned()))
        );
        assert_eq!(probe.get_field("internal"), None);
        assert_eq!(probe.get_field("nope"), None);
    }

    #[test]
    fn set_field_round_trips_values() {
        let mut probe = Probe::sample();
        probe.set_field("speed", FieldValue::F32(-4.0)).unwrap();
        probe.set_field("enabled", FieldValue::Bool(false)).unwrap();
        probe
            .set_field("offset", FieldValue::Vec3([0.5, 0.25, 0.125]))
            .unwrap();
        probe
            .set_field("label", FieldValue::String("changed".to_owned()))
            .unwrap();
        assert_eq!(
            probe,
            Probe {
                speed: -4.0,
                enabled: false,
                offset: [0.5, 0.25, 0.125],
                label: "changed".to_owned(),
                internal: Some(9.0),
            },
            "skipped field is untouched by reflection"
        );
        for desc in Probe::fields() {
            let value = probe.get_field(desc.name).expect("every field readable");
            assert_eq!(
                value.kind(),
                desc.kind,
                "kind tag matches value for {}",
                desc.name
            );
        }
    }

    #[test]
    fn set_field_rejects_wrong_kind_and_unknown_names() {
        let mut probe = Probe::sample();
        let before = Probe::sample();
        let err = probe
            .set_field("speed", FieldValue::Bool(true))
            .unwrap_err();
        assert_eq!(
            err,
            ReflectError::TypeMismatch {
                field: "speed",
                expected: FieldKind::F32,
                found: FieldKind::Bool,
            }
        );
        assert_eq!(probe, before, "a rejected write leaves the value untouched");

        let err = probe.set_field("offset", FieldValue::F32(1.0)).unwrap_err();
        assert_eq!(
            err,
            ReflectError::TypeMismatch {
                field: "offset",
                expected: FieldKind::Vec3,
                found: FieldKind::F32,
            }
        );

        let err = probe.set_field("label", FieldValue::F32(1.0)).unwrap_err();
        assert_eq!(
            err,
            ReflectError::TypeMismatch {
                field: "label",
                expected: FieldKind::String,
                found: FieldKind::F32,
            }
        );

        let err = probe
            .set_field("missing", FieldValue::F32(0.0))
            .unwrap_err();
        assert_eq!(
            err,
            ReflectError::UnknownField {
                type_name: "Probe",
                field: "missing".to_owned(),
            }
        );
        let err = probe
            .set_field("internal", FieldValue::F32(0.0))
            .unwrap_err();
        assert!(matches!(err, ReflectError::UnknownField { .. }));
        assert_eq!(probe, before);
    }

    #[test]
    fn value_accessors_and_error_display() {
        let v = FieldValue::Vec3([1.0, 2.0, 3.0]);
        assert_eq!(v.kind(), FieldKind::Vec3);
        assert_eq!(v.as_vec3(), Some([1.0, 2.0, 3.0]));
        assert_eq!(v.as_f32(), None);
        assert_eq!(v.clone().expect_vec3("offset"), Ok([1.0, 2.0, 3.0]));
        let err = v.expect_f32("offset").unwrap_err();
        assert_eq!(
            err.to_string(),
            "type mismatch for `offset`: expected F32, got Vec3"
        );
        let err = FieldValue::Bool(false).expect_string("label").unwrap_err();
        assert_eq!(
            err.to_string(),
            "type mismatch for `label`: expected String, got Bool"
        );

        let unknown = ReflectError::unknown_field("Probe", "nope");
        assert_eq!(unknown.to_string(), "Probe has no reflected field `nope`");
        assert_eq!(FieldKind::F32.label(), "F32");
        assert_eq!(FieldKind::Vec3.to_string(), "Vec3");
    }
}
