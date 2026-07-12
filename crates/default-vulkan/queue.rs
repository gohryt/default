use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use runner::sync::Mutex;

use crate::Device;

/// A thread-safe wrapper around a Vulkan queue, providing external synchronization
/// for submission and presentation calls.
#[derive(Clone)]
pub struct SharedQueue {
    pub(crate) handle: vk::Queue,
    lock: Arc<Mutex<()>>,
}

impl SharedQueue {
    pub(crate) fn new(handle: vk::Queue) -> Self {
        Self {
            handle,
            lock: Arc::new(Mutex::new(())),
        }
    }

    pub fn submit(
        &self,
        device: &ash::Device,
        submits: &[vk::SubmitInfo],
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self.lock.lock();
        unsafe {
            device
                .queue_submit(self.handle, submits, fence)
                .context("failed to submit to queue")
        }
    }

    pub fn submit2(
        &self,
        device: &Device,
        submits: &[vk::SubmitInfo2],
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self.lock.lock();
        unsafe {
            device
                .queue_submit2(self.handle, submits, fence)
                .context("failed to submit to queue")
        }
    }

    pub fn present(
        &self,
        loader: &ash::khr::swapchain::Device,
        present_info: &vk::PresentInfoKHR,
    ) -> Result<bool, vk::Result> {
        let _guard = self.lock.lock();
        unsafe { loader.queue_present(self.handle, present_info) }
    }

    pub fn handle(&self) -> vk::Queue {
        self.handle
    }
}
