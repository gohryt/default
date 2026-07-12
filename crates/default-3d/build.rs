use std::{path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=shaders/scene.slang");
    println!("cargo:rerun-if-changed=shaders/cull.slang");
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let scene_out = out_dir.join("scene.spv");
    let cull_out = out_dir.join("cull.spv");

    let mut cmd = Command::new("slangc");
    cmd.arg("shaders/scene.slang")
        .args(["-target", "spirv", "-profile", "sm_6_10"])
        .args(["-entry", "vs_main", "-stage", "vertex"])
        .args(["-entry", "fs_opaque", "-stage", "fragment"])
        .args(["-entry", "fs_water", "-stage", "fragment"])
        .args(["-fvk-use-entrypoint-name", "-matrix-layout-column-major"])
        .args(["-o"])
        .arg(&scene_out);

    let status = cmd
        .status()
        .expect("failed to execute slangc — is it installed? Install Vulkan SDK / shader-slang");
    if !status.success() {
        panic!("slangc failed to compile shaders/scene.slang");
    }
    validate_spirv(&scene_out);

    // Compile cull.slang
    let mut cmd2 = Command::new("slangc");
    cmd2.arg("shaders/cull.slang")
        .args(["-target", "spirv", "-profile", "sm_6_10"])
        .args(["-entry", "cull", "-stage", "compute"])
        .args(["-fvk-use-entrypoint-name", "-matrix-layout-column-major"])
        .args(["-o"])
        .arg(&cull_out);

    let status2 = cmd2.status().expect("failed to execute slangc for cull");
    if !status2.success() {
        panic!("slangc failed to compile shaders/cull.slang");
    }
    validate_spirv(&cull_out);
}

fn validate_spirv(path: &std::path::Path) {
    match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4"])
        .arg(path)
        .status()
    {
        Ok(status) if status.success() => {}
        Ok(_) => panic!("spirv-val rejected {}", path.display()),
        Err(_) => println!("cargo:warning=spirv-val not found; skipping validation"),
    }
}
