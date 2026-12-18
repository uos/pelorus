fn main() {
    // macOS resolves CPython symbols from the interpreter. Explicitly allow
    // unresolved symbols when the extension-module linker flag is not propagated.
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rustc-link-arg=-undefined");
        println!("cargo:rustc-link-arg=dynamic_lookup");
    }
}
