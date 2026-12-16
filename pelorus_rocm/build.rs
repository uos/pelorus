#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use walkdir::WalkDir;

/// The HIP compiler: `HIPCC`, then `$ROCM_PATH/bin/hipcc`, then `hipcc` on the
/// `PATH`, in /opt/rocm, or in the newest /opt/rocm/core-<version> that AMD's
/// packages install.
fn hipcc() -> Option<PathBuf> {
    if let Ok(path) = env::var("HIPCC") {
        let path = PathBuf::from(path);
        assert!(
            path.exists(),
            "HIPCC is set to {}, which does not exist",
            path.display()
        );
        return Some(path);
    }
    if let Ok(root) = env::var("ROCM_PATH") {
        let path = PathBuf::from(&root).join("bin").join("hipcc");
        assert!(
            path.exists(),
            "ROCM_PATH is set to {root}, but {} was not found",
            path.display()
        );
        return Some(path);
    }
    env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| env::split_paths(&paths).collect::<Vec<_>>())
        .chain([PathBuf::from("/opt/rocm/bin")])
        .chain(packaged_rocm_bins())
        .map(|dir| dir.join("hipcc"))
        .find(|path| path.exists())
}

/// The bin directories of /opt/rocm/core-<major>.<minor>, newest first.
fn packaged_rocm_bins() -> Vec<PathBuf> {
    let mut found: Vec<(Vec<u32>, PathBuf)> = std::fs::read_dir("/opt/rocm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let version = name.strip_prefix("core-")?;
            let version = version
                .split('.')
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()
                .ok()?;
            Some((version, entry.path().join("bin")))
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().map(|(_, bin)| bin).collect()
}

/// The directory of libamdhip64, from `hipconfig --rocmpath`.
fn hip_library_dir(hipcc: &Path) -> Option<PathBuf> {
    let hipconfig = hipcc.with_file_name("hipconfig");
    let output = Command::new(hipconfig).arg("--rocmpath").output().ok()?;
    let root = PathBuf::from(String::from_utf8(output.stdout).ok()?.trim());
    [
        "lib",
        "lib64",
        "lib/x86_64-linux-gnu",
        "lib/aarch64-linux-gnu",
    ]
    .into_iter()
    .map(|dir| root.join(dir))
    .find(|dir| dir.join("libamdhip64.so").exists())
}

/// `PELORUS_ROCM_ARCHS`, or the GPUs `rocminfo` reports: the one next to
/// hipcc, else the one on the `PATH`.
fn gpu_architectures(hipcc: &Path) -> Vec<String> {
    if let Ok(list) = env::var("PELORUS_ROCM_ARCHS") {
        return list
            .split(',')
            .map(str::trim)
            .filter(|arch| !arch.is_empty())
            .map(str::to_string)
            .collect();
    }
    let beside = hipcc.with_file_name("rocminfo");
    let rocminfo = if beside.exists() {
        beside
    } else {
        PathBuf::from("rocminfo")
    };
    let found: BTreeSet<String> = Command::new(rocminfo)
        .output()
        .ok()
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.trim().strip_prefix("Name:"))
        .map(str::trim)
        .filter(|name| name.starts_with("gfx") && *name != "gfx000")
        .map(str::to_string)
        .collect();
    assert!(
        !found.is_empty(),
        "rocminfo found no AMD GPU to build the ROCm kernels for. \
         Set PELORUS_ROCM_ARCHS, for example to gfx1151,gfx1100."
    );
    found.into_iter().collect()
}

fn main() {
    if env::var("CARGO_FEATURE_ROCM_ENABLE").is_err() {
        return;
    }
    for name in ["HIPCC", "ROCM_PATH", "PELORUS_ROCM_ARCHS"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let Some(hipcc) = hipcc() else {
        println!(
            "cargo:warning=hipcc not found. Skipping the ROCm build. Install ROCm or set ROCM_PATH."
        );
        std::fs::write(out_dir.join("bindings.rs"), "")
            .expect("Could not write empty bindings file.");
        return;
    };
    println!("cargo:rustc-cfg=rocm_available");

    let source_files = [
        "src/hip/lib.hip",
        "src/hip/hip_context.hip",
        "src/hip/hip_debug.hip",
        "src/hip/memory_hip.hip",
        "src/hip/exceptions.hip",
        "src/hip/hip_stream.hip",
        "src/hip/localmap.hip",
        "src/hip/multiresolution.hip",
        "src/hip/downsample.hip",
        "src/hip/photometric.hip",
    ];
    let include_dir = "src/include";
    for path in source_files {
        println!("cargo:rerun-if-changed={path}");
    }
    for entry in WalkDir::new(include_dir).into_iter().filter_map(Result::ok) {
        if entry.file_type().is_file() {
            println!("cargo:rerun-if-changed={}", entry.path().display());
        }
    }

    let arch_args: Vec<String> = gpu_architectures(&hipcc)
        .into_iter()
        .map(|arch| format!("--offload-arch={arch}"))
        .collect();
    let profile = env::var("PROFILE").unwrap();
    let optimize = profile == "release" || profile == "dbg-release";

    #[cfg(feature = "rayon")]
    let sources = source_files.par_iter();
    #[cfg(not(feature = "rayon"))]
    let sources = source_files.iter();
    // The headers of the ROCm that hipcc belongs to. hipcc searches /usr/include
    // first, so with a distribution ROCm also installed, a ROCm in another
    // prefix would compile against the distribution's HIP and hipCUB headers.
    let rocm_include = hipcc
        .parent()
        .and_then(Path::parent)
        .filter(|root| *root != Path::new("/usr"))
        .map(|root| root.join("include"))
        .filter(|dir| dir.join("hip").is_dir());
    let objects: Vec<PathBuf> = sources
        .map(|source| {
            let stem = Path::new(source).file_stem().unwrap().to_str().unwrap();
            let object = out_dir.join(format!("{stem}.o"));
            let mut cmd = Command::new(&hipcc);
            cmd.args(["-x", "hip", "-c", "-fPIC", "-fvisibility=hidden"])
                .arg(format!("-I{include_dir}"))
                .args(
                    rocm_include
                        .iter()
                        .map(|dir| format!("-isystem{}", dir.display())),
                )
                .args(if optimize {
                    &["-O3"][..]
                } else {
                    // Checks that cost a GPU sync run only in debug builds.
                    &["-O1", "-g", "-DPELORUS_ROCM_SYNC_CHECKS"][..]
                })
                .args(&arch_args);
            if source.ends_with("multiresolution.hip")
                || source.ends_with("photometric.hip")
                || source.ends_with("downsample.hip")
            {
                // Preserve the f32 expression rounding of the CPU reference, as
                // --fmad=false does for CUDA. downsample.hip needs it too: HIP
                // defines __fadd_rn and __fmul_rn as plain operators, which
                // clang would contract into an FMA, where CUDA keeps them apart.
                cmd.arg("-ffp-contract=off");
            }
            let output = cmd
                .arg(source)
                .arg("-o")
                .arg(&object)
                .output()
                .unwrap_or_else(|err| panic!("Failed to spawn {}: {err}", hipcc.display()));
            if output.status.success() {
                Ok(object)
            } else {
                Err(format!(
                    "hipcc failed for {source}:\n{}",
                    String::from_utf8_lossy(&output.stderr)
                ))
            }
        })
        .collect::<Result<_, String>>()
        .unwrap_or_else(|err| panic!("{err}"));

    // One relocatable object with every symbol but the C API made local, so
    // the library's C++ internals cannot clash with pelorus_cuda's, which
    // share their names, when a binary has both backends.
    let combined = out_dir.join("pelorus_rocm_kernels.o");
    let status = Command::new("ld")
        .arg("-r")
        .arg("-o")
        .arg(&combined)
        .args(&objects)
        .status()
        .expect("Failed to run ld");
    assert!(status.success(), "ld -r failed for the ROCm objects");
    let status = Command::new("objcopy")
        .arg("--localize-hidden")
        .arg(&combined)
        .status()
        .expect("Failed to run objcopy");
    assert!(status.success(), "objcopy --localize-hidden failed");

    let library = out_dir.join("libpelorus_rocm_kernels.a");
    let _ = std::fs::remove_file(&library);
    let status = Command::new("ar")
        .arg("crs")
        .arg(&library)
        .arg(&combined)
        .status()
        .expect("Failed to run ar");
    assert!(status.success(), "ar failed for the ROCm library");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=pelorus_rocm_kernels");
    if let Some(dir) = hip_library_dir(&hipcc) {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=stdc++");

    bindgen::Builder::default()
        .header(format!("{include_dir}/rocm.h"))
        .clang_arg(format!("-I{include_dir}"))
        .allowlist_function("rocm_.*")
        .allowlist_type("Point|PointNormal|Pose|Vector3|Quaternion|Matrix3|NearbyType|RocmDownsampleTimings|Intensity.*|ScanNormalization")
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings")
        .write_to_file(out_dir.join("bindings.rs"))
        .expect("Couldn't write bindings!");
}
