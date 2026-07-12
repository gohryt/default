//! The on-disk Vulkan pipeline cache: reuses pipelines compiled on earlier runs,
//! so startup (and a mid-session capacity rebuild) skips the shader compile.
//! Loaded once per [`RenderContext`](crate::RenderContext), saved on drop.

use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::vk;

/// Where this device's cache blob lives: the platform cache directory, one
/// file per `(vendor, device)` pair so switching GPUs never feeds a foreign
/// blob to a driver.
fn cache_file(properties: &vk::PhysicalDeviceProperties) -> Option<PathBuf> {
    let base = if cfg!(windows) {
        PathBuf::from(std::env::var_os("LOCALAPPDATA")?)
    } else {
        match std::env::var_os("XDG_CACHE_HOME") {
            Some(cache) => PathBuf::from(cache),
            None => PathBuf::from(std::env::var_os("HOME")?).join(".cache"),
        }
    };
    Some(base.join("default-vulkan").join(format!(
        "pipeline-cache-{:08x}-{:08x}.bin",
        properties.vendor_id, properties.device_id
    )))
}

/// Whether `data` opens with a valid `VkPipelineCacheHeaderVersionOne` for
/// this exact device. Drivers are required to reject foreign blobs
/// themselves, but the check is cheap and keeps us off any driver's less
/// tested path (the file may also be truncated or from another driver
/// version — the UUID catches that).
pub(crate) fn header_matches(data: &[u8], properties: &vk::PhysicalDeviceProperties) -> bool {
    if data.len() < 32 {
        return false;
    }
    let word = |offset: usize| {
        u32::from_le_bytes(
            data[offset..offset + 4]
                .try_into()
                .expect("4-byte slice of a >= 32-byte buffer"),
        )
    };
    word(0) >= 32
        && word(4) == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && word(8) == properties.vendor_id
        && word(12) == properties.device_id
        && data[16..32] == properties.pipeline_cache_uuid
}

/// Creates the device's pipeline cache, seeded from disk when a blob for this
/// exact device exists. Returns the cache and the path to save it back to.
/// Failures degrade, never fail the caller: a rejected blob seeds nothing, a
/// failed creation yields a null cache (valid everywhere a cache is passed —
/// pipelines then just compile uncached).
pub(crate) fn load(
    device: &ash::Device,
    properties: &vk::PhysicalDeviceProperties,
) -> (vk::PipelineCache, Option<PathBuf>) {
    let path = cache_file(properties);
    if path.is_none() {
        tracing::info!(
            "no cache directory resolved (XDG_CACHE_HOME/HOME/LOCALAPPDATA unset); \
             the pipeline cache will not persist across runs"
        );
    }
    // A missing file is the normal first run; a *rejected* one is worth a note.
    let initial = match path.as_ref().and_then(|path| fs::read(path).ok()) {
        Some(data) if header_matches(&data, properties) => Some(data),
        Some(_) => {
            tracing::info!(
                "on-disk pipeline cache is stale or from another device/driver; starting empty"
            );
            None
        }
        None => None,
    };
    if let Some(data) = initial.as_ref() {
        tracing::info!(bytes = data.len(), "seeding the pipeline cache from disk");
    }

    let mut info = vk::PipelineCacheCreateInfo::default();
    if let Some(data) = initial.as_deref() {
        info = info.initial_data(data);
    }
    let cache = unsafe { device.create_pipeline_cache(&info, None) }
        .or_else(|error| {
            // The blob displeased the driver after all; start empty.
            tracing::info!(
                ?error,
                "driver rejected the pipeline-cache blob; starting empty"
            );
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
        })
        .unwrap_or_else(|error| {
            tracing::warn!(
                ?error,
                "failed to create a pipeline cache; pipelines will compile uncached"
            );
            vk::PipelineCache::null()
        });
    (cache, path)
}

/// Writes the cache back to `path` (best-effort — a failure costs the next
/// run its warm start, nothing more).
pub(crate) fn save(device: &ash::Device, cache: vk::PipelineCache, path: &Path) {
    if cache == vk::PipelineCache::null() {
        return;
    }
    let data = match unsafe { device.get_pipeline_cache_data(cache) } {
        Ok(data) if !data.is_empty() => data,
        Ok(_) => return,
        Err(error) => {
            tracing::warn!(?error, "failed to read the pipeline cache back");
            return;
        }
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(error) = fs::write(path, &data) {
        tracing::warn!(?error, path = %path.display(), "failed to save the pipeline cache");
    }
}
