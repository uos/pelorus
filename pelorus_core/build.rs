//! Resolves `default.rl` into the `LioConfig` that `LioConfig::defaults()`
//! returns, so the library can start from the defaults without parsing
//! Ratslang at runtime. The configuration types and the resolver are the
//! crate's own source files, compiled here with the same `Real`.

#![allow(dead_code)]

extern crate alloc;

#[cfg(not(feature = "f32"))]
pub type Real = f64;
#[cfg(feature = "f32")]
pub type Real = f32;

pub fn real<T: ToReal>(x: T) -> Real {
    x.to_real()
}

pub trait ToReal: Copy {
    fn to_real(self) -> Real;
}

impl ToReal for f32 {
    fn to_real(self) -> Real {
        nalgebra::convert(self)
    }
}

impl ToReal for f64 {
    fn to_real(self) -> Real {
        nalgebra::convert(self)
    }
}

#[path = "src/settings.rs"]
mod settings;
pub use settings::*;

#[path = "src/config.rs"]
mod config;

fn main() {
    let source = "default.rl";
    println!("cargo::rerun-if-changed={source}");
    println!("cargo::rerun-if-changed=src/settings.rs");
    println!("cargo::rerun-if-changed=src/config.rs");
    println!("cargo::rerun-if-changed=src/config");

    let code = std::fs::read_to_string(source).expect("default.rl is readable");
    let defaults = ratslang::compile_code(&code).expect("default.rl compiles");
    let user = ratslang::compile_code("").expect("an empty configuration compiles");
    let resolved = config::ast_to_config(defaults, user).expect("default.rl resolves");
    let bytes = postcard::to_allocvec(&resolved).expect("LioConfig encodes");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(out.join("default_config.postcard"), bytes).expect("OUT_DIR is writable");
}
