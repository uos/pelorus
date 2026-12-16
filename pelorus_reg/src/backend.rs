use alloc::{format, string::String};
use pelorus_core::{ComputeBackend, LioConfig};

/// Runtime-selected GPU backend.
///
/// Constructed once at startup via `ActiveBackend::detect` and then held
/// for the lifetime of the processing thread. Contains the backend stream
/// by value (streams are `Arc`-backed internally so moving them is cheap).
pub enum ActiveBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(pelorus_cuda::Stream),
    #[cfg(feature = "metal")]
    Metal(pelorus_metal::Stream),
    #[cfg(feature = "vulkan")]
    Vulkan(pelorus_vulkan::Stream),
    #[cfg(feature = "rocm")]
    Rocm(pelorus_rocm::Stream),
}

impl ActiveBackend {
    /// Registration backends included in this build, regardless of device availability.
    pub fn compiled_backends() -> impl Iterator<Item = ComputeBackend> {
        [
            ComputeBackend::Cpu,
            ComputeBackend::Cuda,
            ComputeBackend::Vulkan,
            ComputeBackend::Rocm,
            ComputeBackend::Metal,
        ]
        .into_iter()
        .filter(|&backend| Self::compiled(backend))
    }

    /// The backend `parallelism.backend` selects on this machine, or why the
    /// named one is not available. Creates no device resources.
    pub fn check(config: &LioConfig) -> Result<ComputeBackend, String> {
        if config.cpu_only {
            return Ok(ComputeBackend::Cpu);
        }
        match config.backend {
            ComputeBackend::Auto => Ok(Self::first_available(config)),
            ComputeBackend::Cpu => Ok(ComputeBackend::Cpu),
            named => {
                if Self::available(named, config) {
                    Ok(named)
                } else if !Self::compiled(named) {
                    Err(format!(
                        "parallelism.backend = {named}, but this build of Pelorus has no {named} support"
                    ))
                } else {
                    Err(format!(
                        "parallelism.backend = {named}, but no usable {named} device or driver was found"
                    ))
                }
            }
        }
    }

    /// The backend [`check`](Self::check) selects, with its stream. A named
    /// backend that is not available logs the reason and runs on the CPU, so
    /// callers that can report errors call `check` first.
    pub fn detect(config: &LioConfig) -> Self {
        match Self::check(config) {
            Ok(backend) => Self::create(backend),
            Err(reason) => {
                log::error!("{reason}. Registration runs on the CPU");
                Self::Cpu
            }
        }
    }

    fn first_available(config: &LioConfig) -> ComputeBackend {
        // Intensity images live in the cells of the multiresolution map, which
        // CUDA, Vulkan, ROCm and Metal hold on the device.
        if config.intensity.enabled() && !config.map_multiresolution {
            return ComputeBackend::Cpu;
        }
        // ROCm after Vulkan: AMD GPUs keep running on Vulkan unless ROCm is named.
        [
            ComputeBackend::Cuda,
            ComputeBackend::Vulkan,
            ComputeBackend::Rocm,
            ComputeBackend::Metal,
        ]
        .into_iter()
        .find(|&backend| Self::available(backend, config))
        .unwrap_or(ComputeBackend::Cpu)
    }

    fn compiled(backend: ComputeBackend) -> bool {
        match backend {
            ComputeBackend::Cuda => cfg!(feature = "cuda"),
            ComputeBackend::Vulkan => cfg!(feature = "vulkan"),
            ComputeBackend::Rocm => cfg!(feature = "rocm"),
            ComputeBackend::Metal => cfg!(all(feature = "metal", target_os = "macos")),
            ComputeBackend::Auto | ComputeBackend::Cpu => true,
        }
    }

    #[allow(unused_variables)]
    fn available(backend: ComputeBackend, config: &LioConfig) -> bool {
        match backend {
            #[cfg(feature = "cuda")]
            ComputeBackend::Cuda => pelorus_cuda::is_available(),
            #[cfg(feature = "rocm")]
            ComputeBackend::Rocm => pelorus_rocm::is_available(),
            #[cfg(feature = "vulkan")]
            ComputeBackend::Vulkan => {
                if config.map_multiresolution {
                    pelorus_vulkan::is_multiresolution_available()
                } else {
                    pelorus_vulkan::is_available()
                }
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBackend::Metal => {
                !config.map_multiresolution || pelorus_metal::is_multiresolution_available()
            }
            ComputeBackend::Cpu => true,
            _ => false,
        }
    }

    fn create(backend: ComputeBackend) -> Self {
        // The preprocessing runs on the same device, so a build with several
        // device backends never splits the scan across two GPUs or APIs.
        pelorus_sync::set_preprocessing_device(backend);
        match backend {
            #[cfg(feature = "cuda")]
            ComputeBackend::Cuda => Self::Cuda(pelorus_cuda::Stream::new()),
            #[cfg(feature = "vulkan")]
            ComputeBackend::Vulkan => Self::Vulkan(pelorus_vulkan::Stream::new()),
            #[cfg(feature = "rocm")]
            ComputeBackend::Rocm => Self::Rocm(pelorus_rocm::Stream::new()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            ComputeBackend::Metal => Self::Metal(pelorus_metal::Stream::new()),
            _ => Self::Cpu,
        }
    }

    pub fn stream_sync(&self) {
        match self {
            Self::Cpu => {}
            #[cfg(feature = "cuda")]
            Self::Cuda(s) => s.sync(),
            #[cfg(feature = "metal")]
            Self::Metal(s) => s.sync(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(s) => s.sync(),
            #[cfg(feature = "rocm")]
            Self::Rocm(s) => s.sync(),
        }
    }
}
