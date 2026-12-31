//! Host-visible Vulkan buffer wrapper tracked by `VramBudgetTracker`.

use ash::vk;
use bytemuck::Pod;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};

use crate::core::error::EngineError;
use crate::gfx::budget::{VramBudgetTracker, VramCategory};

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    allocation: Option<Allocation>,
    pub size_bytes: u64,
    pub category: VramCategory,
}

impl GpuBuffer {
    pub fn new_host_visible(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::new_with_location(
            device,
            allocator,
            budget,
            name,
            size_bytes,
            usage,
            category,
            MemoryLocation::CpuToGpu,
        )
    }

    /// Cached host-visible readback buffer (`GpuToCpu`) so CPU reads avoid slow WC PCIe stalls.
    pub fn new_readback(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        category: VramCategory,
    ) -> Result<Self, EngineError> {
        Self::new_with_location(
            device,
            allocator,
            budget,
            name,
            size_bytes,
            usage,
            category,
            MemoryLocation::GpuToCpu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_location(
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
        name: &str,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
        category: VramCategory,
        location: MemoryLocation,
    ) -> Result<Self, EngineError> {
        let info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { device.create_buffer(&info, None) }
            .map_err(|e| EngineError::Vulkan(format!("create_buffer `{name}` failed: {e}")))?;

        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        budget.allocate(category, requirements.size)?;

        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| {
                budget.release(category, requirements.size);
                unsafe { device.destroy_buffer(buffer, None) };
                EngineError::Vulkan(format!("allocate buffer `{name}` failed: {e}"))
            })?;

        if let Err(e) =
            unsafe { device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset()) }
        {
            let _ = allocator.free(allocation);
            budget.release(category, requirements.size);
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(EngineError::Vulkan(format!(
                "bind_buffer_memory `{name}` failed: {e}"
            )));
        }

        Ok(Self {
            buffer,
            allocation: Some(allocation),
            size_bytes: requirements.size,
            category,
        })
    }

    pub fn write_pod<T: Pod>(&mut self, data: &T) -> Result<(), EngineError> {
        self.write_slice(std::slice::from_ref(data))
    }

    pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), EngineError> {
        let bytes = bytemuck::cast_slice(data);
        let allocation = self
            .allocation
            .as_mut()
            .ok_or_else(|| EngineError::Vulkan("write to destroyed buffer".into()))?;
        let dst = allocation
            .mapped_slice_mut()
            .ok_or_else(|| EngineError::Vulkan("buffer memory is not mapped".into()))?;
        if bytes.len() > dst.len() {
            return Err(EngineError::Vulkan(
                "data larger than buffer allocation".into(),
            ));
        }
        dst[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    pub fn mapped_bytes(&self) -> Option<&[u8]> {
        self.allocation.as_ref()?.mapped_slice()
    }

    pub fn read_slice_f32(&self, count: usize) -> Result<Vec<f32>, EngineError> {
        let allocation = self
            .allocation
            .as_ref()
            .ok_or_else(|| EngineError::Vulkan("read from destroyed buffer".into()))?;
        let src = allocation
            .mapped_slice()
            .ok_or_else(|| EngineError::Vulkan("buffer memory is not mapped".into()))?;
        let byte_len = count * std::mem::size_of::<f32>();
        if byte_len > src.len() {
            return Err(EngineError::Vulkan(
                "readback range exceeds buffer allocation".into(),
            ));
        }
        Ok(bytemuck::cast_slice::<u8, f32>(&src[..byte_len]).to_vec())
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        allocator: &mut Allocator,
        budget: &mut VramBudgetTracker,
    ) {
        if let Some(allocation) = self.allocation.take() {
            unsafe { device.destroy_buffer(self.buffer, None) };
            let _ = allocator.free(allocation);
            budget.release(self.category, self.size_bytes);
        }
    }
}
