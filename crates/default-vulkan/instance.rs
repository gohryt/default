use std::ffi::{CStr, c_char};

use crate::{
    Context, ENABLE_VALIDATION, Entry, REQUIRED_API_VERSION, RawDisplayHandle, Result, bail,
    extension_listed, vk,
};

/// Owns the debug-utils messenger together with the loader needed to destroy
/// it. Present only in validation-enabled (debug) builds.
pub(crate) struct DebugMessenger {
    loader: ash::ext::debug_utils::Instance,
    handle: vk::DebugUtilsMessengerEXT,
}

impl DebugMessenger {
    pub(crate) unsafe fn destroy(&mut self) {
        unsafe {
            self.loader.destroy_debug_utils_messenger(self.handle, None);
        }
    }
}

/// Which optional instance-level capabilities [`create_instance`] managed to
/// enable — the prerequisites the device selection gates its own optional
/// extensions on.
pub(crate) struct InstanceCaps {
    /// `VK_KHR/EXT_surface_maintenance1` (+ its capabilities2 dependency):
    /// the device-side swapchain-maintenance1 present fences need it.
    pub surface_maintenance1: bool,
    /// `VK_KHR_get_surface_capabilities2`: the per-surface queries both
    /// swapchain-maintenance1 and present-wait2 build on.
    pub surface_capabilities2: bool,
}

/// Loads the Vulkan entry point and creates an instance with the surface
/// extensions required for `display_handle`, plus validation in debug builds
/// and whichever optional capabilities the loader offers (reported back as
/// [`InstanceCaps`]).
pub(crate) fn create_instance(
    display_handle: RawDisplayHandle,
) -> Result<(Entry, ash::Instance, Option<DebugMessenger>, InstanceCaps)> {
    let entry = unsafe { Entry::load().context("failed to load the Vulkan loader")? };

    let loader_version = unsafe {
        entry
            .try_enumerate_instance_version()
            .context("failed to query Vulkan instance version")?
            .unwrap_or(vk::API_VERSION_1_0)
    };
    if loader_version < REQUIRED_API_VERSION {
        bail!(
            "Vulkan {}.{} loader is too old; this build requires {}.{}",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version),
            vk::api_version_major(REQUIRED_API_VERSION),
            vk::api_version_minor(REQUIRED_API_VERSION),
        );
    }

    let app_name = c"Nebula Editor";
    let engine_name = c"Nebula";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(engine_name)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(REQUIRED_API_VERSION);

    let mut extensions = ash_window::enumerate_required_extensions(display_handle)
        .context("failed to enumerate required Vulkan surface extensions")?
        .to_vec();

    // Optional instance extensions, when the loader offers them:
    // get-surface-capabilities2 (the per-surface query both
    // swapchain-maintenance1 and present-wait2 build on) and
    // surface-maintenance1 (KHR, or its EXT predecessor), which gates the
    // device-side swapchain-maintenance1 present fences.
    let available = unsafe {
        entry
            .enumerate_instance_extension_properties(None)
            .context("failed to enumerate Vulkan instance extensions")?
    };
    let surface_capabilities2 =
        extension_listed(&available, ash::khr::get_surface_capabilities2::NAME);
    if surface_capabilities2 {
        extensions.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
    }
    // surface_maintenance1 builds on get-surface-capabilities2, so it is only
    // worth probing for once that dependency is present.
    let surface_maintenance1 = surface_capabilities2
        .then(|| {
            [
                ash::khr::surface_maintenance1::NAME,
                ash::ext::surface_maintenance1::NAME,
            ]
            .into_iter()
            .find(|&name| extension_listed(&available, name))
        })
        .flatten();
    match surface_maintenance1 {
        Some(name) => {
            extensions.push(name.as_ptr());
        }
        None => {
            // Name exactly what is missing; the renderer logs the
            // consequence (the idle-wait swapchain fallback) when it engages.
            tracing::info!(
                "instance lacks VK_KHR/EXT_surface_maintenance1 (or its \
                 VK_KHR_get_surface_capabilities2 dependency); present fences unavailable"
            );
        }
    }

    let validation_layer = c"VK_LAYER_KHRONOS_validation";
    let want_validation = ENABLE_VALIDATION && has_layer(&entry, validation_layer)?;
    let layers: Vec<*const c_char> = if want_validation {
        extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        vec![validation_layer.as_ptr()]
    } else {
        Vec::new()
    };

    let instance_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);
    let instance = unsafe {
        entry
            .create_instance(&instance_info, None)
            .context("failed to create the Vulkan instance")?
    };

    let debug = if want_validation {
        Some(create_debug_messenger(&entry, &instance)?)
    } else {
        None
    };

    Ok((
        entry,
        instance,
        debug,
        InstanceCaps {
            surface_maintenance1: surface_maintenance1.is_some(),
            surface_capabilities2,
        },
    ))
}

/// Like [`create_instance`] but with no window-surface extensions — the headless instance for the
/// Wayland dmabuf present path, where the renderer exports a dmabuf instead of presenting
/// through a `VK_KHR_wayland_surface` swapchain. No `InstanceCaps`: the surface-capabilities/
/// maintenance probes are present-only and unused when nothing is presented.
#[cfg(target_os = "linux")]
pub(crate) fn create_headless_instance() -> Result<(Entry, ash::Instance, Option<DebugMessenger>)> {
    let entry = unsafe { Entry::load().context("failed to load the Vulkan loader")? };
    let loader_version = unsafe {
        entry
            .try_enumerate_instance_version()
            .context("failed to query Vulkan instance version")?
            .unwrap_or(vk::API_VERSION_1_0)
    };
    if loader_version < REQUIRED_API_VERSION {
        bail!(
            "Vulkan {}.{} loader is too old; this build requires {}.{}",
            vk::api_version_major(loader_version),
            vk::api_version_minor(loader_version),
            vk::api_version_major(REQUIRED_API_VERSION),
            vk::api_version_minor(REQUIRED_API_VERSION),
        );
    }
    let app_info = vk::ApplicationInfo::default()
        .application_name(c"Nebula Editor")
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(c"Nebula")
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        // 1.4 like the windowed path: it makes the dmabuf-export extensions' dependencies
        // (`image_format_list`, `bind_memory2`, `external_memory`, …) core, so enabling the four
        // export extensions alone is spec-valid (no missing-dependency validation error).
        .api_version(REQUIRED_API_VERSION);

    let validation_layer = c"VK_LAYER_KHRONOS_validation";
    let want_validation = ENABLE_VALIDATION && has_layer(&entry, validation_layer)?;
    let mut extensions: Vec<*const c_char> = Vec::new();
    let layers: Vec<*const c_char> = if want_validation {
        extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        vec![validation_layer.as_ptr()]
    } else {
        Vec::new()
    };
    let instance_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);
    let instance = unsafe {
        entry
            .create_instance(&instance_info, None)
            .context("failed to create the headless Vulkan instance")?
    };
    let debug = if want_validation {
        Some(create_debug_messenger(&entry, &instance)?)
    } else {
        None
    };
    Ok((entry, instance, debug))
}

fn has_layer(entry: &Entry, layer: &CStr) -> Result<bool> {
    let properties = unsafe {
        entry
            .enumerate_instance_layer_properties()
            .context("failed to enumerate Vulkan instance layers")?
    };
    Ok(properties.iter().any(|property| {
        let name = unsafe { CStr::from_ptr(property.layer_name.as_ptr()) };
        name == layer
    }))
}

fn create_debug_messenger(entry: &Entry, instance: &ash::Instance) -> Result<DebugMessenger> {
    let loader = ash::ext::debug_utils::Instance::load(entry, instance);
    let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(debug_callback));
    let handle = unsafe {
        loader
            .create_debug_utils_messenger(&info, None)
            .context("failed to create the Vulkan debug messenger")?
    };
    Ok(DebugMessenger { loader, handle })
}

unsafe extern "system" fn debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user_data: *mut std::os::raw::c_void,
) -> vk::Bool32 {
    let message = unsafe {
        let data = &*callback_data;
        if data.p_message.is_null() {
            std::borrow::Cow::Borrowed("")
        } else {
            CStr::from_ptr(data.p_message).to_string_lossy()
        }
    };
    let kind = type_label(message_type);
    match severity {
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => {
            tracing::error!(target: "vulkan", kind, "{message}");
        }
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => {
            tracing::warn!(target: "vulkan", kind, "{message}");
        }
        vk::DebugUtilsMessageSeverityFlagsEXT::INFO => {
            tracing::info!(target: "vulkan", kind, "{message}");
        }
        _ => {
            tracing::debug!(target: "vulkan", kind, "{message}");
        }
    }
    vk::FALSE
}

fn type_label(message_type: vk::DebugUtilsMessageTypeFlagsEXT) -> &'static str {
    match message_type {
        vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION => "validation",
        vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE => "performance",
        _ => "general",
    }
}
