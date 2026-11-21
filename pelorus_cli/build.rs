use core::error::Error as CoreError;

fn main() -> Result<(), Box<dyn CoreError>> {
    let default_ast = ratslang::compile_code(pelorus_core::DEFAULT_CONFIG_STR)
        .map_err(|e| anyhow::anyhow!("Failed to compile default config: {}", e))?;
    let empty_user_ast = ratslang::compile_code("")?;

    let (_config, (assigned_vars, evaluated_vars)) =
        pelorus_core::config::ast_to_config_with_usage(default_ast, empty_user_ast)
            .map_err(|e| anyhow::anyhow!("Default configuration is invalid: {}", e))?;

    for var in assigned_vars.iter() {
        if !evaluated_vars.contains(var) {
            println!(
                "cargo:warning=Warning: Variable '{}' is not recognized by Pelorus",
                var
            );
        }
    }

    minot_requirement()?;
    Ok(())
}

/// Pass the version requirement of the Minot dependency to the offline mode,
/// which checks the `minot` binary it spawns against it. The requirement is
/// the one of `mt_pubsub` in this crate's manifest, or in the workspace's when
/// this crate inherits it. A packaged crate carries it inlined.
fn minot_requirement() -> Result<(), Box<dyn CoreError>> {
    let crate_dir = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let manifests = [
        crate_dir.join("Cargo.toml"),
        crate_dir.join("..").join("Cargo.toml"),
    ];
    for manifest in &manifests {
        println!("cargo:rerun-if-changed={}", manifest.display());
    }
    let requirement = manifests
        .iter()
        .filter_map(|manifest| std::fs::read_to_string(manifest).ok())
        .filter_map(|text| text.parse::<toml::Table>().ok())
        .find_map(|table| {
            let dependency = table
                .get("dependencies")
                .and_then(|deps| deps.get("mt_pubsub"))
                .or_else(|| {
                    table
                        .get("workspace")
                        .and_then(|workspace| workspace.get("dependencies"))
                        .and_then(|deps| deps.get("mt_pubsub"))
                })?;
            match dependency {
                toml::Value::String(version) => Some(version.clone()),
                toml::Value::Table(fields) => fields
                    .get("version")
                    .and_then(|version| version.as_str())
                    .map(str::to_owned),
                _ => None,
            }
        })
        .ok_or("No version requirement for mt_pubsub in the manifests")?;
    println!("cargo:rustc-env=PELORUS_MINOT_REQUIREMENT={requirement}");
    Ok(())
}
