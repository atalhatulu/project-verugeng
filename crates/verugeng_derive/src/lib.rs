//! `#[derive(Reflect)]` for the Verugeng engine.
//!
//! The macro reads a named-field struct and emits an `impl ::verugeng::reflect::Reflect`
//! that returns per-field descriptors (name + type tag), reads each field into a uniform
//! `FieldValue`, and writes a `FieldValue` back with type checking. Fields that the
//! reflection layer must ignore are marked `#[reflect(skip)]` (e.g. vocabulary the trait does
//! not model yet, like `Option<f32>`).
//!
//! Supported field types: `f32`, `bool`, `[f32; 3]`, `String`. Any other type must be skipped;
//! the macro emits a compile error pointing at the field otherwise.
//!
//! The generated code refers to the runtime types through `::verugeng::reflect::*`, which
//! works both from the library (`extern crate self as verugeng`) and from the binary crate.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::{Data, DeriveInput, Expr, ExprLit, Field, Fields, Lit, Type, parse_macro_input};

/// Derives `Reflect` for a struct with named fields.
///
/// The struct must be in scope where `::verugeng::reflect::Reflect` resolves (always true
/// inside the engine crate and its binary). Unsupported field types must be marked
/// `#[reflect(skip)]`.
#[proc_macro_derive(Reflect, attributes(reflect))]
pub fn derive_reflect(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// One reflected field: its source identifier, its runtime name and its kind.
struct FieldPlan {
    ident: syn::Ident,
    name: String,
    kind: FieldKindPlan,
}

#[derive(Clone, Copy)]
enum FieldKindPlan {
    F32,
    Bool,
    Vec3,
    String,
}

impl FieldKindPlan {
    fn desc(self) -> TokenStream2 {
        match self {
            Self::F32 => quote!(::verugeng::reflect::FieldKind::F32),
            Self::Bool => quote!(::verugeng::reflect::FieldKind::Bool),
            Self::Vec3 => quote!(::verugeng::reflect::FieldKind::Vec3),
            Self::String => quote!(::verugeng::reflect::FieldKind::String),
        }
    }
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream2> {
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "Reflect can only be derived for structs",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "Reflect requires named fields",
        ));
    };

    let mut plans = Vec::new();
    for field in &fields.named {
        if is_skipped(field)? {
            continue;
        }
        let ident = field
            .ident
            .clone()
            .ok_or_else(|| syn::Error::new_spanned(field, "Reflect requires named fields"))?;
        let name = ident.to_string();
        let kind = classify(&field.ty).ok_or_else(|| {
            syn::Error::new_spanned(
                &field.ty,
                "Reflect supports f32, bool, [f32; 3] and String; mark this field #[reflect(skip)]",
            )
        })?;
        plans.push(FieldPlan { ident, name, kind });
    }

    let type_name = name.to_string();
    let descs = plans.iter().map(|plan| {
        let field_name = &plan.name;
        let kind = plan.kind.desc();
        quote!(::verugeng::reflect::FieldDesc::new(#field_name, #kind))
    });
    let gets = plans.iter().map(|plan| {
        let field_name = &plan.name;
        let ident = &plan.ident;
        let value = match plan.kind {
            FieldKindPlan::F32 => quote!(::verugeng::reflect::FieldValue::F32(self.#ident)),
            FieldKindPlan::Bool => quote!(::verugeng::reflect::FieldValue::Bool(self.#ident)),
            FieldKindPlan::Vec3 => quote!(::verugeng::reflect::FieldValue::Vec3(self.#ident)),
            FieldKindPlan::String => {
                quote!(::verugeng::reflect::FieldValue::String(self.#ident.clone()))
            }
        };
        quote!(#field_name => ::std::option::Option::Some(#value),)
    });
    let sets = plans.iter().map(|plan| {
        let field_name = &plan.name;
        let ident = &plan.ident;
        let assign = match plan.kind {
            FieldKindPlan::F32 => quote!(self.#ident = __value.expect_f32(#field_name)?;),
            FieldKindPlan::Bool => quote!(self.#ident = __value.expect_bool(#field_name)?;),
            FieldKindPlan::Vec3 => quote!(self.#ident = __value.expect_vec3(#field_name)?;),
            FieldKindPlan::String => quote!(self.#ident = __value.expect_string(#field_name)?;),
        };
        quote!(#field_name => {
            #assign
            ::std::result::Result::Ok(())
        })
    });

    Ok(quote! {
        impl ::verugeng::reflect::Reflect for #name {
            fn type_name() -> &'static str {
                #type_name
            }

            fn fields() -> &'static [::verugeng::reflect::FieldDesc] {
                const FIELDS: &[::verugeng::reflect::FieldDesc] = &[#(#descs),*];
                FIELDS
            }

            fn get_field(
                &self,
                __name: &str,
            ) -> ::std::option::Option<::verugeng::reflect::FieldValue> {
                match __name {
                    #(#gets)*
                    _ => ::std::option::Option::None,
                }
            }

            fn set_field(
                &mut self,
                __name: &str,
                __value: ::verugeng::reflect::FieldValue,
            ) -> ::std::result::Result<(), ::verugeng::reflect::ReflectError> {
                match __name {
                    #(#sets,)*
                    _ => ::std::result::Result::Err(
                        ::verugeng::reflect::ReflectError::unknown_field(#type_name, __name),
                    ),
                }
            }
        }
    })
}

/// Returns `true` when the field carries `#[reflect(skip)]`.
fn is_skipped(field: &Field) -> syn::Result<bool> {
    let mut skip = false;
    for attr in &field.attrs {
        if !attr.path().is_ident("reflect") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                skip = true;
                Ok(())
            } else {
                Err(meta.error("unknown reflect attribute: expected `skip`"))
            }
        })?;
    }
    Ok(skip)
}

/// Maps a supported Rust type to its reflection kind, or `None` when unsupported.
fn classify(ty: &Type) -> Option<FieldKindPlan> {
    match ty {
        Type::Path(path) => {
            let last = path.path.segments.last()?;
            match last.ident.to_string().as_str() {
                "f32" => Some(FieldKindPlan::F32),
                "bool" => Some(FieldKindPlan::Bool),
                "String" => Some(FieldKindPlan::String),
                _ => None,
            }
        }
        Type::Array(array) => {
            let Type::Path(elem) = &*array.elem else {
                return None;
            };
            if elem.path.segments.last()?.ident != "f32" {
                return None;
            }
            let Expr::Lit(ExprLit {
                lit: Lit::Int(len), ..
            }) = &array.len
            else {
                return None;
            };
            (len.base10_parse::<usize>().ok()? == 3).then_some(FieldKindPlan::Vec3)
        }
        _ => None,
    }
}
