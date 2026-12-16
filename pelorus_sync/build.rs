//! Sets `cfg(device_backend)` when a GPU backend feature is on, so code shared
//! by all GPU backends needs one cfg.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(device_backend)");
    let device = ["CUDA", "ROCM", "METAL", "VULKAN"]
        .iter()
        .any(|backend| std::env::var_os(format!("CARGO_FEATURE_{backend}")).is_some());
    if device {
        println!("cargo::rustc-cfg=device_backend");
    }
}
