//! GPU-only Vulkan image wrapper tracked by `VramBudgetTracker`.

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};

pub struct GpuImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    allocation: Option<Allocation>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub category: VramCategory,
    pub size_bytes: u64,
}

impl GpuImage {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { device.create_image(&image_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_image `{name}` failed: {e}")))?;

        let requirements = unsafe { device.get_image_memory_requirements(image) };
        budget.allocate(category, requirements.size)?;

        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| {
                budget.release(category, requirements.size);
                unsafe { device.destroy_image(image, None) };
                EngineError::Vulkan(format!("allocate image `{name}` failed: {e}"))
            })?;

        if let Err(e) =
            unsafe { device.bind_image_memory(image, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            budget.release(category, requirements.size);
            unsafe { device.destroy_image(image, None) };
            return Err(EngineError::Vulkan(format!(
                "bind_image_memory `{name}` failed: {e}"
            )));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                let _ = allocator.free(allocation);
                budget.release(category, requirements.size);
                unsafe { device.destroy_image(image, None) };
                return Err(EngineError::Vulkan(format!(
                    "create_image_view `{name}` failed: {e}"
                )));
            }
        };

        Ok(Self {
            image,
            view,
            allocation: Some(allocation),
            format,
            extent,
            category,
            size_bytes: requirements.size,
        })
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        if let Some(allocation) = self.allocation.take() {
            unsafe {
                device.destroy_image_view(self.view, None);
                device.destroy_image(self.image, None);
            }
            let _ = allocator.free(allocation);
            budget.release(self.category, self.size_bytes);
        }
    }
}
