//! The `minot` binary of an offline run has to speak the protocol of the Minot
//! crates Pelorus is built with. Nodes of incompatible versions still find
//! each other but misread what they exchange, so a mismatch is refused before
//! the replay starts.

use anyhow::{Context, Result, anyhow, bail};
use semver::{Version, VersionReq};
use std::{path::Path, process::Command};

/// The requirement on the Minot dependency, from the manifest. Cargo's
/// default caret requirement admits the versions without a breaking change.
const REQUIREMENT: &str = env!("PELORUS_MINOT_REQUIREMENT");

/// Fail unless the `minot` binary at `minot_path` is compatible.
pub fn check(minot_path: &Path) -> Result<()> {
    let output = Command::new(minot_path)
        .arg("--version")
        .output()
        .with_context(|| format!("Failed to run '{} --version'", minot_path.display()))?;
    if !output.status.success() {
        bail!(
            "'{} --version' failed with {}",
            minot_path.display(),
            output.status
        );
    }
    let reported = String::from_utf8_lossy(&output.stdout);
    let version = parse(&reported).ok_or_else(|| {
        anyhow!(
            "Cannot read the version of '{}' from '{}'",
            minot_path.display(),
            reported.trim()
        )
    })?;
    let requirement = VersionReq::parse(REQUIREMENT)
        .with_context(|| format!("Invalid Minot requirement '{REQUIREMENT}'"))?;
    if !compatible(&requirement, &version) {
        bail!(
            "'{}' is Minot {version}, but this Pelorus needs Minot {requirement}. \
             Install a matching Minot or pass its path with --minot-path.",
            minot_path.display()
        );
    }
    log::info!("Minot {version} at '{}'", minot_path.display());
    Ok(())
}

/// The version in the output of `minot --version`, such as `minot 0.15.2`.
fn parse(reported: &str) -> Option<Version> {
    reported
        .split_whitespace()
        .find_map(|word| Version::parse(word.trim_start_matches('v')).ok())
}

/// Whether `version` meets `requirement`. A prerelease of a compatible version
/// counts too, as a locally built Minot ahead of its release is one.
fn compatible(requirement: &VersionReq, version: &Version) -> bool {
    let mut release = version.clone();
    release.pre = semver::Prerelease::EMPTY;
    requirement.matches(version) || requirement.matches(&release)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admits(requirement: &str, reported: &str) -> bool {
        compatible(
            &VersionReq::parse(requirement).unwrap(),
            &parse(reported).unwrap(),
        )
    }

    #[test]
    fn versions_without_a_breaking_change_are_compatible() {
        assert!(admits("0.15.2", "minot 0.15.2"));
        assert!(admits("0.15.2", "minot 0.15.9\n"));
        assert!(admits("0.15.2", "minot 0.15.3-dev"));
        assert!(!admits("0.15.2", "minot 0.15.1"));
        assert!(!admits("0.15.2", "minot 0.16.0"));
        assert!(!admits("0.15.2", "minot 0.14.9"));
        assert!(admits("1.2", "minot 1.9.0"));
        assert!(!admits("1.2", "minot 2.0.0"));
    }
}
