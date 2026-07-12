use std::{path::PathBuf, process::Command};

fn main() {
    let src = "shaders/composite.slang";
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let out = out_dir.join("composite.spv");

    println!("cargo:rerun-if-changed={}", src);
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=FORCE_RECOMPILE");

    // Run slangc to compile the shader to OUT_DIR
    let mut cmd = Command::new("slangc");
    cmd.arg(src)
        .args(["-target", "spirv", "-profile", "sm_6_10"])
        .args(["-entry", "vs_main", "-stage", "vertex"])
        .args(["-entry", "fs_main", "-stage", "fragment"])
        .args(["-fvk-use-entrypoint-name", "-matrix-layout-column-major"])
        .arg("-o")
        .arg(&out);

    let status = cmd
        .status()
        .expect("failed to execute slangc — is it installed? Install Vulkan SDK / shader-slang");
    if !status.success() {
        panic!("slangc failed to compile {}", src);
    }

    // Optional validation with spirv-val
    match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.4"])
        .arg(&out)
        .status()
    {
        Ok(val_status) if val_status.success() => {}
        Ok(_) => {
            panic!("spirv-val rejected compiled shader {}", out.display());
        }
        Err(_) => {
            println!("cargo:warning=spirv-val not found; skipping SPIR-V validation");
        }
    }
}
