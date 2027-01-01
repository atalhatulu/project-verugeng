//! Vulkan 1.3 instance, validation messenger, device, queue, and allocator context.

use std::ffi::{CStr, CString, c_void};
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::ext::debug_utils;
use ash::khr::{surface, swapchain};
use ash::vk;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::core::error::EngineError;

const VALIDATION_LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";

#[derive(Debug, Clone, Default)]
pub struct ValidationCounters {
    errors: Arc<AtomicU64>,
    warnings: Arc<AtomicU64>,
}

impl ValidationCounters {
    pub fn record_error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_warning(&self) {
        self.warnings.fetch_add(1, Ordering::Relaxed);
    }

    pub fn counts(&self) -> (u64, u64) {
        (
            self.errors.load(Ordering::Relaxed),
            self.warnings.load(Ordering::Relaxed),
        )
    }
}

pub struct VulkanContext {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub debug_utils: Option<debug_utils::Instance>,
    pub debug_messenger: vk::DebugUtilsMessengerEXT,
    pub surface_loader: surface::Instance,
    pub surface: vk::SurfaceKHR,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub graphics_queue: vk::Queue,
    pub graphics_queue_family: u32,
    pub allocator: ManuallyDrop<Allocator>,
    pub has_memory_budget: bool,
    pub hdr_format: vk::Format,
    pub device_name: String,
    pub wireframe_supported: bool,
    pub anisotropy_supported: bool,
    pub validation_enabled: bool,
    pub validation: ValidationCounters,
    /// Owns the callback user data handed to the debug messenger; kept alive until Drop.
    #[allow(dead_code)]
    debug_user_data: Option<Arc<ValidationCounters>>,
    allocator_dropped: bool,
}

impl VulkanContext {
    pub fn new(
        window_handle: RawWindowHandle,
        display_handle: RawDisplayHandle,
        enable_validation: bool,
    ) -> Result<Self, EngineError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| EngineError::Vulkan(format!("failed to load Vulkan library: {e}")))?;

        let validation = ValidationCounters::default();
        let validation_available =
            enable_validation && has_instance_layer(&entry, VALIDATION_LAYER_NAME);
        if enable_validation && !validation_available {
            log::warn!("VK_LAYER_KHRONOS_validation requested but not available on this system");
        }

        let app_name = c"Project Verugeng";
        let engine_name = c"Verugeng";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut ext_ptrs = ash_window::enumerate_required_extensions(display_handle)
            .map_err(|e| EngineError::Vulkan(format!("surface extensions failed: {e}")))?
            .to_vec();
        if validation_available {
            ext_ptrs.push(debug_utils::NAME.as_ptr());
        }

        let layer_names: Vec<CString> = if validation_available {
            vec![VALIDATION_LAYER_NAME.to_owned()]
        } else {
            Vec::new()
        };
        let layer_ptrs: Vec<*const i8> = layer_names.iter().map(|c| c.as_ptr()).collect();

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);

        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_instance failed: {e}")))?;

        let mut debug_user_data: Option<Arc<ValidationCounters>> = None;
        let (debug_utils_loader, debug_messenger) = if validation_available {
            let loader = debug_utils::Instance::new(&entry, &instance);
            // Owned by the context for as long as the messenger exists (Drop destroys the
            // messenger before the fields go away), so the callback pointer stays valid
            // without leaking a raw Arc.
            let counter_arc = Arc::new(validation.clone());
            let user_data = Arc::as_ptr(&counter_arc) as *mut c_void;
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vulkan_debug_callback))
                .user_data(user_data);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .map_err(|e| {
                    EngineError::Vulkan(format!("create_debug_utils_messenger failed: {e}"))
                })?;
            debug_user_data = Some(counter_arc);
            (Some(loader), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        let surface_loader = surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
        }
        .map_err(|e| EngineError::Vulkan(format!("create_surface failed: {e}")))?;

        let (physical_device, graphics_queue_family, device_name) =
            pick_physical_device(&instance, &surface_loader, surface)?;

        let has_memory_budget =
            has_device_extension(&instance, physical_device, ash::ext::memory_budget::NAME);

        let hdr_format = pick_hdr_format(&instance, physical_device);

        let queue_priorities = [1.0_f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&queue_priorities)];

        let mut device_ext_ptrs = vec![swapchain::NAME.as_ptr()];
        if has_memory_budget {
            device_ext_ptrs.push(ash::ext::memory_budget::NAME.as_ptr());
        }

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .draw_indirect_count(true);
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true);
        let supported_features = unsafe { instance.get_physical_device_features(physical_device) };
        let wireframe_supported = supported_features.fill_mode_non_solid == vk::TRUE;
        let anisotropy_supported = supported_features.sampler_anisotropy == vk::TRUE;
        let features = vk::PhysicalDeviceFeatures::default()
            .fill_mode_non_solid(wireframe_supported)
            .sampler_anisotropy(anisotropy_supported)
            .multi_draw_indirect(supported_features.multi_draw_indirect == vk::TRUE);

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&device_ext_ptrs)
            .enabled_features(&features)
            .push_next(&mut features12)
            .push_next(&mut features13);

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_device failed: {e}")))?;

        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .map_err(|e| EngineError::Vulkan(format!("gpu-allocator init failed: {e}")))?;

        log::info!(
            "Vulkan 1.3 initialized on `{device_name}` (validation: {validation_available}, memory_budget: {has_memory_budget}, HDR: {hdr_format:?})"
        );

        Ok(Self {
            entry,
            instance,
            debug_utils: debug_utils_loader,
            debug_messenger,
            surface_loader,
            surface,
            physical_device,
            device,
            graphics_queue,
            graphics_queue_family,
            allocator: ManuallyDrop::new(allocator),
            has_memory_budget,
            hdr_format,
            device_name,
            wireframe_supported,
            anisotropy_supported,
            validation_enabled: validation_available,
            validation,
            debug_user_data,
            allocator_dropped: false,
        })
    }

    /// Queries the driver-reported DEVICE_LOCAL `(budget_bytes, usage_bytes)` if supported.
    pub fn query_vram_budget_bytes(&self) -> Option<(u64, u64)> {
        if !self.has_memory_budget {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut mem_props);
        }

        let props = mem_props.memory_properties;
        let mut best_budget = 0u64;
        let mut best_usage = 0u64;
        for i in 0..props.memory_heap_count as usize {
            let heap = props.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && budget_props.heap_budget[i] > best_budget
            {
                best_budget = budget_props.heap_budget[i];
                best_usage = budget_props.heap_usage[i];
            }
        }
        (best_budget > 0).then_some((best_budget, best_usage))
    }

    pub fn drop_allocator(&mut self) {
        if !self.allocator_dropped {
            unsafe { ManuallyDrop::drop(&mut self.allocator) };
            self.allocator_dropped = true;
        }
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        self.drop_allocator();
        unsafe {
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            if let Some(loader) = &self.debug_utils
                && self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
            {
                loader.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

unsafe extern "system" fn vulkan_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _msg_type: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if callback_data.is_null() {
        return vk::FALSE;
    }
    let data = unsafe { &*callback_data };
    let message = unsafe { data.message_as_c_str() }
        .map(|c| c.to_string_lossy())
        .unwrap_or_default();

    if !user_data.is_null() {
        let counters = unsafe { &*(user_data as *const ValidationCounters) };
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            counters.record_error();
            log::error!("[VK_VALIDATION] {message}");
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            counters.record_warning();
            log::warn!("[VK_VALIDATION] {message}");
        }
    }
    vk::FALSE
}

fn has_instance_layer(entry: &ash::Entry, layer_name: &CStr) -> bool {
    let Ok(layers) = (unsafe { entry.enumerate_instance_layer_properties() }) else {
        return false;
    };
    layers
        .iter()
        .any(|l| l.layer_name_as_c_str().is_ok_and(|name| name == layer_name))
}

fn has_device_extension(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    ext_name: &CStr,
) -> bool {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(physical_device) })
    else {
        return false;
    };
    exts.iter().any(|e| {
        e.extension_name_as_c_str()
            .is_ok_and(|name| name == ext_name)
    })
}

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32, String), EngineError> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| EngineError::Vulkan(format!("enumerate_physical_devices failed: {e}")))?;

    let mut fallback = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some((q_idx, _)) = families.iter().enumerate().find(|(i, fam)| {
            let graphics = fam.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let compute = fam.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(pd, *i as u32, surface)
                    .unwrap_or(false)
            };
            graphics && compute && present
        }) else {
            continue;
        };

        let name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "Unknown GPU".to_string());

        if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            return Ok((pd, q_idx as u32, name));
        }
        if fallback.is_none() {
            fallback = Some((pd, q_idx as u32, name));
        }
    }

    fallback.ok_or_else(|| {
        EngineError::Vulkan("no Vulkan 1.3 GPU with graphics/compute/present queue found".into())
    })
}

fn pick_hdr_format(instance: &ash::Instance, physical_device: vk::PhysicalDevice) -> vk::Format {
    let preferred = vk::Format::B10G11R11_UFLOAT_PACK32;
    let props =
        unsafe { instance.get_physical_device_format_properties(physical_device, preferred) };
    let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    if props.optimal_tiling_features.contains(required) {
        preferred
    } else {
        vk::Format::R16G16B16A16_SFLOAT
    }
}
