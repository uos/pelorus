//! Passes the sources to the build scripts of the crates that depend on this
//! one: `DEP_PELORUS_GPU_KERNELS_ROOT` is the source directory, with the
//! headers in include/, and `DEP_PELORUS_GPU_KERNELS_SOURCES` lists the files
//! in src/ to compile, separated by commas.

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut sources: Vec<String> = std::fs::read_dir(root.join("src"))
        .expect("kernels/src exists")
        .map(|entry| entry.expect("kernels/src is readable").file_name())
        .map(|name| name.into_string().expect("source names are UTF-8"))
        .filter(|name| name.ends_with(".cu"))
        .collect();
    sources.sort();
    println!("cargo::rerun-if-changed=kernels/src");
    println!("cargo::metadata=root={}", root.display());
    println!("cargo::metadata=sources={}", sources.join(","));
}
