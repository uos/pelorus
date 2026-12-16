#[cfg(feature = "rayon")]
use rayon::prelude::*;
use std::env;
use std::path::PathBuf;
use std::process::Command;

use walkdir::WalkDir;

fn cuda_home() -> Option<PathBuf> {
    for env_name in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(cuda_path) = env::var(env_name) {
            let path = PathBuf::from(&cuda_path);
            if path.join("bin").join("nvcc").exists() {
                return Some(path);
            }
            panic!(
                "{} is set to {}, but {}/bin/nvcc was not found.",
                env_name,
                cuda_path,
                path.display()
            );
        }
    }

    ["/usr/local/cuda", "/opt/cuda"]
        .into_iter()
        .map(PathBuf::from)
        .find(|path| path.join("bin").join("nvcc").exists())
}

fn main() {
    if env::var("CARGO_FEATURE_CUDA_ENABLE").is_ok() {
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        println!("cargo:rerun-if-env-changed=CUDA_ARCHS");
        println!("cargo:rerun-if-env-changed=PELORUS_CUDA_NATIVE");

        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        if let Some(cuda_path) = cuda_home() {
            println!("cargo:rustc-cfg=cuda_available");

            // The kernels shared with pelorus_rocm, and the CUDA runtime code of
            // this crate.
            let shared = PathBuf::from(
                env::var("DEP_PELORUS_GPU_KERNELS_ROOT")
                    .expect("pelorus_gpu_kernels sets its root"),
            );
            let shared_sources = env::var("DEP_PELORUS_GPU_KERNELS_SOURCES")
                .expect("pelorus_gpu_kernels lists its sources");
            let source_files: Vec<PathBuf> = shared_sources
                .split(',')
                .map(|name| shared.join("src").join(name))
                .chain(
                    [
                        "cuda_context",
                        "cuda_driver",
                        "cuda_debug",
                        "memory_cuda",
                        "exceptions",
                        "cuda_stream",
                    ]
                    .into_iter()
                    .map(|stem| PathBuf::from(format!("src/src/{stem}.cu"))),
                )
                .collect();
            // This crate's headers come first: they provide core/gpu_backend.cuh.
            let include_paths = vec![PathBuf::from("src/include"), shared.join("include")];

            // orin: 87
            // rtx 40xx: 89
            // jetson nano: 5.3
            // jetson tx2: 6.2
            // jetson xavier: 7.2
            // jetson tegra k1/tk1: 3.2

            let arch_list = env::var("CUDA_ARCHS").unwrap_or_else(|_| "75,80,86,87,89".to_string());

            let arches: Vec<u32> = arch_list
                .split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect();

            // CUDA Toolkit directory, TODO check jetson specific folders
            let cuda_lib_path = cuda_path.join("lib64");
            let cuda_bin_path = cuda_path.join("bin");
            let nvcc_bin = cuda_bin_path.join("nvcc");

            let gencode_args = if env::var("PELORUS_CUDA_NATIVE").is_ok() {
                vec!["-arch=native".to_string()]
            } else {
                arches
                    .iter()
                    .map(|arch| {
                        // Include native code for deployed devices and PTX for newer GPUs.
                        format!("-gencode=arch=compute_{arch},code=[sm_{arch},compute_{arch}]")
                    })
                    .collect()
            };

            for path in source_files.iter() {
                println!("cargo:rerun-if-changed={}", path.display());
            }

            let header_extensions = ["h", "hh", "hpp", "cuh"];
            for path in &include_paths {
                for entry in WalkDir::new(path).into_iter().filter_map(|e| e.ok()) {
                    let is_file = entry.file_type().is_file();
                    let relevant_file = if let Some(extension) =
                        entry.path().extension().and_then(|s| s.to_str())
                    {
                        header_extensions.contains(&extension)
                    } else {
                        false
                    };
                    if is_file && relevant_file {
                        println!("cargo:rerun-if-changed={}", entry.path().display());
                    }
                }
            }

            #[cfg(feature = "rayon")]
            let source_files_iter = source_files.par_iter();
            #[cfg(not(feature = "rayon"))]
            let source_files_iter = source_files.iter();

            let object_files: Vec<PathBuf> = source_files_iter
                .map(|source_file| {
                    let filename = source_file.file_stem().unwrap().to_str().unwrap();
                    let obj_path = out_dir.join(format!("{}.o", filename));

                    let mut nvcc_compile_cmd = Command::new(nvcc_bin.to_string_lossy().to_string());
                    let profile = env::var("PROFILE").unwrap();

                    if profile == "release" || profile == "dbg-release" {
                        nvcc_compile_cmd.arg("-O3");
                    } else {
                        // Checks that cost a GPU sync run only in debug builds.
                        nvcc_compile_cmd
                            .arg("-G")
                            .arg("-g")
                            .arg("-DPELORUS_GPU_SYNC_CHECKS");
                    }

                    for path in &include_paths {
                        nvcc_compile_cmd.arg(format!("-I{}", path.display()));
                    }

                    let cmd = nvcc_compile_cmd
                        .arg("-c")
                        .arg("-Xcompiler")
                        .arg("-fPIC")
                        .arg(source_file)
                        .arg("-o")
                        .arg(&obj_path)
                        .arg("-rdc=true"); // needed for device‑link later

                    if ["multiresolution", "photometric"].contains(&filename) {
                        // Preserve f32 expression rounding used by the CPU reference.
                        cmd.arg("--fmad=false");
                    }
                    for g in &gencode_args {
                        cmd.arg(g);
                    }

                    let output = cmd.output().unwrap_or_else(|err| {
                        panic!("Failed to spawn {}: {}", nvcc_bin.display(), err)
                    });

                    if !output.status.success() {
                        return Err(format!(
                            "nvcc compilation for {} failed:\n{}",
                            source_file.display(),
                            String::from_utf8_lossy(&output.stderr)
                        ));
                    }
                    Ok(obj_path)
                })
                .collect::<Result<Vec<_>, String>>()
                .unwrap_or_else(|err| panic!("{}", err));

            // Device link all generated object files
            let dlink_obj_path = out_dir.join("kernel.dlink.o");
            let mut dlink_cmd = Command::new(nvcc_bin.to_string_lossy().to_string());
            dlink_cmd
                .arg("-dlink")
                .arg("-o")
                .arg(&dlink_obj_path)
                .arg(format!("-L{}", cuda_lib_path.display()))
                .arg("-lcudadevrt"); // link against the device‑runtime library

            for g in &gencode_args {
                dlink_cmd.arg(g);
            }

            for obj in &object_files {
                dlink_cmd.arg(obj);
            }
            let status_dlink = dlink_cmd.status().unwrap_or_else(|err| {
                panic!(
                    "Failed to execute {} for device link: {}",
                    nvcc_bin.display(),
                    err
                )
            });

            if !status_dlink.success() {
                panic!("nvcc device link (Stage 2) failed");
            }

            // Archive all object files into a single static library
            let lib_path = out_dir.join("libkernel.a");
            let mut ar_cmd = Command::new("ar");
            ar_cmd.arg("crus").arg(&lib_path).arg(&dlink_obj_path);
            for obj in &object_files {
                ar_cmd.arg(obj);
            }
            let status_ar = ar_cmd
                .status()
                .expect("Failed to execute 'ar' to create static library.");

            if !status_ar.success() {
                panic!("'ar' archiving (Stage 3) failed");
            }

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-search=native={}", cuda_lib_path.display());
            println!("cargo:rustc-link-lib=static=kernel");
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=dl");
            println!("cargo:rustc-link-lib=cudadevrt");
            println!("cargo:rustc-link-lib=static=cudart_static");

            bindgen::Builder::default()
                .header(shared.join("include/pelorus_gpu.h").display().to_string())
                .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
                .generate()
                .expect("Unable to generate bindings")
                .write_to_file(out_dir.join("bindings.rs"))
                .expect("Couldn't write bindings!");

            println!("CUDA library compiled and bindings generated successfully.");
        } else {
            println!(
                "CUDA toolkit not found. Skipping CUDA build. Set CUDA_HOME to the toolkit location if installed."
            );

            let bindings_path = out_dir.join("bindings.rs");
            std::fs::write(&bindings_path, "").expect("Could not write empty bindings file.");
        }
    }
}
