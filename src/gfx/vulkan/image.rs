//! GPU-only Vulkan image wrapper tracked by `VramBudgetTracker`.

use ash::vk;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};

pub struct GpuImage {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub layer_views: Vec<vk::ImageView>,
    pub mip_views: Vec<vk::ImageView>,
    allocation: Option<Allocation>,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub mip_levels: u32,
    pub array_layers: u32,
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
        Self::create_internal(
            device,
            allocator,
            budget,
            name,
            vk::ImageType::TYPE_2D,
            vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            },
            format,
            1,
            1,
            usage,
            aspect,
            vk::ImageViewType::TYPE_2D,
            false,
            false,
            category,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_2d_array(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        extent: vk::Extent2D,
        array_layers: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::new_2d_array_mips(
            device,
            allocator,
            budget,
            name,
            extent,
            array_layers,
            1,
            format,
            usage,
            aspect,
            category,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_2d_array_mips(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        extent: vk::Extent2D,
        array_layers: u32,
        mip_levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::create_internal(
            device,
            allocator,
            budget,
            name,
            vk::ImageType::TYPE_2D,
            vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            },
            format,
            mip_levels.max(1),
            array_layers.max(1),
            usage,
            aspect,
            vk::ImageViewType::TYPE_2D_ARRAY,
            true,
            false,
            category,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_3d(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        extent: vk::Extent3D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::create_internal(
            device,
            allocator,
            budget,
            name,
            vk::ImageType::TYPE_3D,
            vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: extent.depth.max(1),
            },
            format,
            1,
            1,
            usage,
            aspect,
            vk::ImageViewType::TYPE_3D,
            false,
            false,
            category,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_mip_chain(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        extent: vk::Extent2D,
        mip_levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::create_internal(
            device,
            allocator,
            budget,
            name,
            vk::ImageType::TYPE_2D,
            vk::Extent3D {
                width: extent.width.max(1),
                height: extent.height.max(1),
                depth: 1,
            },
            format,
            mip_levels.max(1),
            1,
            usage,
            aspect,
            vk::ImageViewType::TYPE_2D,
            false,
            true,
            category,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn create_internal(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        image_type: vk::ImageType,
        extent3d: vk::Extent3D,
        format: vk::Format,
        mip_levels: u32,
        array_layers: u32,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        view_type: vk::ImageViewType,
        create_layer_views: bool,
        create_mip_views: bool,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(image_type)
            .format(format)
            .extent(extent3d)
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { device.create_image(&image_info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_image `{name}` failed: {e}")))?;

        let requirements = unsafe { device.get_image_memory_requirements(image) };
        if let Err(e) = budget.allocate(category, requirements.size) {
            // Rejected by the VRAM budget: the image was already created, so destroy it
            // instead of leaking a vkImage.
            unsafe { device.destroy_image(image, None) };
            return Err(e);
        }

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
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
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

        let mut layer_views: Vec<vk::ImageView> = Vec::new();
        let mut mip_views: Vec<vk::ImageView> = Vec::new();
        let views_result: Result<(), EngineError> = (|| {
            if create_layer_views {
                for layer in 0..array_layers {
                    let info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: layer,
                            layer_count: 1,
                        });
                    let lv = unsafe { device.create_image_view(&info, None) }.map_err(|e| {
                        EngineError::Vulkan(format!(
                            "create layer view {layer} for `{name}` failed: {e}"
                        ))
                    })?;
                    layer_views.push(lv);
                }
            }

            if create_mip_views {
                for mip in 0..mip_levels {
                    let info = vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    let mv = unsafe { device.create_image_view(&info, None) }.map_err(|e| {
                        EngineError::Vulkan(format!(
                            "create mip view {mip} for `{name}` failed: {e}"
                        ))
                    })?;
                    mip_views.push(mv);
                }
            }
            Ok(())
        })();

        if let Err(e) = views_result {
            // A view failed to create: tear down everything this call acquired so a failed
            // image never leaks views, the image, its allocation or its budget entry.
            unsafe {
                for lv in layer_views.drain(..) {
                    device.destroy_image_view(lv, None);
                }
                for mv in mip_views.drain(..) {
                    device.destroy_image_view(mv, None);
                }
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
            }
            let _ = allocator.free(allocation);
            budget.release(category, requirements.size);
            return Err(e);
        }

        Ok(Self {
            image,
            view,
            layer_views,
            mip_views,
            allocation: Some(allocation),
            format,
            extent: vk::Extent2D {
                width: extent3d.width,
                height: extent3d.height,
            },
            mip_levels,
            array_layers,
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
                for lv in self.layer_views.drain(..) {
                    device.destroy_image_view(lv, None);
                }
                for mv in self.mip_views.drain(..) {
                    device.destroy_image_view(mv, None);
                }
                device.destroy_image_view(self.view, None);
                device.destroy_image(self.image, None);
            }
            let _ = allocator.free(allocation);
            budget.release(self.category, self.size_bytes);
        }
    }
}
