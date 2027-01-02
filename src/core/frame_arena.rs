//! Frame-scoped bump allocator over a single reused, growable `Vec<u8>`.
//!
//! Per-frame CPU scratch (formatted labels, HUD strings, small temporary vectors) normally
//! allocates and frees through the system allocator every frame. A frame arena turns that into
//! one rewind: [`FrameArena::reset`] moves the bump cursor back to zero and keeps the backing
//! storage, so after the first few frames a steady-state frame does **zero** heap allocations.
//!
//! # Why slices cannot outlive a frame
//!
//! Every allocation returns a slice borrowed from `&mut self`. Holding that slice keeps the
//! exclusive borrow of the arena alive, so the borrow checker rejects both
//! [`FrameArena::reset`] and a second [`FrameArena::alloc`] while any earlier slice is still
//! in scope (see the `compile_fail` doctest below). A stale pointer into a rewound frame is
//! therefore a compile error, not a runtime footgun — there is no epoch/token to check by hand.
//! The trade-off is that only one arena-backed slice can be live at a time; when several
//! buffers must coexist (e.g. a HUD label list *and* its formatted strings), give each its own
//! arena or copy the values out before requesting the next slice.
//!
//! # Memory model
//!
//! [`FrameArena::reset`] keeps capacity and never shrinks. The backing `Vec<u8>` grows
//! geometrically on overflow (so growth is amortized) and reallocation is safe because no slice
//! can be alive across an [`FrameArena::alloc`] call. Freed bytes are not zeroed: a slice from
//! [`FrameArena::alloc`] holds whatever the previous frame left there, so use the typed helpers
//! ([`FrameArena::alloc_slice`], [`FrameArena::alloc_str`]) when you need initialised memory.
//!
//! ```compile_fail
//! use verugeng::core::frame_arena::FrameArena;
//! let mut arena = FrameArena::with_capacity(64);
//! let scratch = arena.alloc(16, 4);
//! arena.reset(); // rejected: `scratch` still borrows the arena
//! scratch[0] = 1;
//! ```

/// Statistics for one [`FrameArena`], cheap to snapshot for logs and perf panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameArenaStats {
    /// Bytes handed out since the last reset (aligned sizes included).
    pub bytes_allocated: usize,
    /// Number of allocations since the last reset (zero-sized requests count too).
    pub allocations: u32,
    /// Bytes reserved in the backing store (kept across resets).
    pub capacity: usize,
    /// Largest `bytes_allocated` observed when a frame was reset.
    pub high_water: usize,
    /// Number of resets so far (one per frame).
    pub frames: u64,
}

/// A bump allocator whose contents are reset once per frame.
///
/// See the [module docs](self) for the borrowing contract.
#[derive(Debug, Default)]
pub struct FrameArena {
    buf: Vec<u8>,
    cursor: usize,
    allocations: u32,
    high_water: usize,
    frames: u64,
}

impl FrameArena {
    /// Creates an empty arena (no backing storage yet; the first frame grows it).
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an arena with `capacity` bytes of backing storage pre-reserved.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            ..Self::default()
        }
    }

    /// Rewinds the bump cursor to zero for the next frame, keeping the backing storage.
    ///
    /// The previous frame's byte count is folded into [`FrameArenaStats::high_water`].
    /// Requires `&mut self`, so it cannot run while any slice from [`FrameArena::alloc`] is
    /// still alive (that is the whole safety story of this type).
    pub fn reset(&mut self) {
        self.high_water = self.high_water.max(self.cursor);
        self.cursor = 0;
        self.allocations = 0;
        self.frames += 1;
    }

    /// Allocates `bytes` with the requested `align` (power of two) and returns the slice.
    ///
    /// A zero-byte request returns an empty slice without moving the cursor. Overflow grows
    /// the backing store geometrically and never shrinks it.
    ///
    /// # Panics
    ///
    /// Panics if `align` is zero or not a power of two.
    pub fn alloc(&mut self, bytes: usize, align: usize) -> &mut [u8] {
        assert!(
            align.is_power_of_two(),
            "FrameArena alignment must be a power of two, got {align}"
        );
        self.allocations += 1;
        if bytes == 0 {
            return &mut [];
        }
        let start = align_up(self.cursor, align);
        let end = start
            .checked_add(bytes)
            .expect("FrameArena allocation size overflow");
        if end > self.buf.len() {
            // `Vec::resize` grows geometrically (amortized), and growing here cannot
            // invalidate another slice because `&mut self` rules out any live slice.
            self.buf.resize(end, 0);
        }
        self.cursor = end;
        debug_assert!(end <= self.buf.len());
        &mut self.buf[start..end]
    }

    /// Copies `src` into the arena and returns it as a mutable slice (any `Copy` type).
    ///
    /// The stride is rounded up to a multiple of `align_of::<T>()` so consecutive typed
    /// allocations stay aligned.
    pub fn alloc_slice<T: Copy>(&mut self, src: &[T]) -> &mut [T] {
        if src.is_empty() {
            return &mut [];
        }
        let size = std::mem::size_of_val(src);
        let align = std::mem::align_of::<T>();
        let bytes = self.alloc(size, align);
        // SAFETY: `bytes` is aligned to `align_of::<T>()` and at least `size` bytes long,
        // so it is a valid `[T]` of `src.len()` elements; every T: Copy is bit-valid.
        let out =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<T>(), src.len()) };
        out.copy_from_slice(src);
        out
    }

    /// Copies a string into the arena and returns it as a mutable `str`.
    pub fn alloc_str(&mut self, src: &str) -> &mut str {
        let bytes = self.alloc(src.len(), 1);
        bytes.copy_from_slice(src.as_bytes());
        // SAFETY: the copied bytes came from a `&str`, so they are valid UTF-8.
        unsafe { std::str::from_utf8_unchecked_mut(bytes) }
    }

    /// Bytes handed out in the current frame.
    pub fn bytes_allocated(&self) -> usize {
        self.cursor
    }

    /// Allocations served in the current frame.
    pub fn allocations(&self) -> u32 {
        self.allocations
    }

    /// Bytes reserved in the backing store (kept across resets).
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Largest per-frame byte count seen so far (updated on each reset).
    pub fn high_water(&self) -> usize {
        self.high_water.max(self.cursor)
    }

    /// Frames elapsed (number of [`FrameArena::reset`] calls).
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Snapshot of all counters.
    pub fn stats(&self) -> FrameArenaStats {
        FrameArenaStats {
            bytes_allocated: self.cursor,
            allocations: self.allocations,
            capacity: self.capacity(),
            high_water: self.high_water(),
            frames: self.frames,
        }
    }
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + (align - 1)) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_respects_alignment() {
        let mut arena = FrameArena::with_capacity(64);
        assert_eq!(arena.alloc(1, 1).len(), 1);
        let b = arena.alloc(4, 16);
        assert_eq!(b.as_ptr() as usize % 16, 0, "16-byte alignment requested");
        let c = arena.alloc(8, 8);
        assert_eq!(c.as_ptr() as usize % 8, 0);
        // 1 byte + 15 pad = 16, + 4 = 20, align to 8 = 24, + 8 = 32.
        assert_eq!(arena.bytes_allocated(), 32);
        assert_eq!(arena.allocations(), 3);
    }

    #[test]
    fn alloc_writes_are_visible_and_disjoint() {
        let mut arena = FrameArena::new();
        arena.alloc(5, 1).copy_from_slice(b"hello");
        let w = arena.alloc(4, 4);
        w.copy_from_slice(&[1, 2, 3, 4]);
        // 5 bytes at 0..5, next 4-aligned start is 8, so the frame ends at 12.
        assert_eq!(arena.bytes_allocated(), 12);
        assert_eq!(&arena.buf[0..5], b"hello");
        assert_eq!(&arena.buf[8..12], &[1, 2, 3, 4]);
    }

    #[test]
    fn reset_rewinds_cursor_and_keeps_capacity() {
        let mut arena = FrameArena::new();
        arena.alloc(128, 8);
        arena.alloc(64, 8);
        let cap_before = arena.capacity();
        assert!(cap_before >= 192);
        assert_eq!(arena.bytes_allocated(), 192);

        arena.reset();
        assert_eq!(arena.bytes_allocated(), 0);
        assert_eq!(arena.allocations(), 0);
        assert_eq!(arena.capacity(), cap_before, "capacity kept across reset");
        assert_eq!(arena.high_water(), 192);
        assert_eq!(arena.frames(), 1);

        // Same request after reset reuses the same backing bytes (no growth).
        let again = arena.alloc(128, 8);
        again[0] = 7;
        // The slice must be dead before the arena can be inspected again: that is the
        // borrowck rule that also forbids reusing it after `reset`.
        assert_eq!(arena.capacity(), cap_before, "no growth on reuse");
        assert_eq!(arena.bytes_allocated(), 128);
    }

    #[test]
    fn overflow_grows_geometrically() {
        let mut arena = FrameArena::with_capacity(8);
        assert_eq!(arena.capacity(), 8);
        let s = arena.alloc(64, 1);
        assert_eq!(s.len(), 64);
        let cap_after = arena.capacity();
        assert!(
            cap_after >= 64,
            "backing store grew to hold the request: {cap_after}"
        );
        assert!(arena.bytes_allocated() == 64);

        // A much larger request grows again and preserves nothing from earlier frames by
        // design (caller re-initialises through the typed helpers).
        let d = arena.alloc(10_000, 4);
        assert_eq!(d.len(), 10_000);
        assert_eq!(d.as_ptr() as usize % 4, 0);
        assert_eq!(d[0], 0, "grown bytes are zeroed");
        assert!(arena.capacity() >= 10_064);
        assert_eq!(arena.bytes_allocated(), 10_064);
    }

    #[test]
    fn stats_counters_track_bytes_allocations_and_high_water() {
        let mut arena = FrameArena::with_capacity(32);
        assert_eq!(FrameArena::new().stats(), FrameArenaStats::default());
        assert_eq!(arena.bytes_allocated(), 0);
        assert_eq!(arena.allocations(), 0);
        assert_eq!(arena.capacity(), 32);

        arena.alloc(10, 2); // 10 bytes, aligned at 0 -> 10
        arena.alloc(3, 1); // 13
        assert_eq!(arena.bytes_allocated(), 13);
        assert_eq!(arena.allocations(), 2);
        arena.reset();

        arena.alloc(40, 4); // 40 bytes, grows past capacity
        let stats = arena.stats();
        assert_eq!(stats.bytes_allocated, 40);
        assert_eq!(stats.allocations, 1);
        assert_eq!(stats.frames, 1);
        assert_eq!(stats.high_water, 40, "high-water is the max of both frames");
        assert!(stats.capacity >= 40);
        arena.reset();
        assert_eq!(arena.high_water(), 40);
        assert_eq!(arena.frames(), 2);
        assert_eq!(arena.bytes_allocated(), 0);
    }

    #[test]
    fn zero_size_alloc_does_not_move_the_cursor() {
        let mut arena = FrameArena::with_capacity(16);
        let before = arena.bytes_allocated();
        let empty = arena.alloc(0, 16);
        assert!(empty.is_empty());
        assert_eq!(arena.bytes_allocated(), before);
        assert_eq!(arena.allocations(), 1);

        // Even a misaligned cursor is left untouched by a zero-byte request.
        arena.alloc(1, 1);
        let cursor = arena.bytes_allocated();
        let empty = arena.alloc(0, 8);
        assert!(empty.is_empty());
        assert_eq!(arena.bytes_allocated(), cursor);
    }

    #[test]
    fn typed_alloc_slice_and_str_round_trip() {
        let mut arena = FrameArena::new();
        let values = [1.5_f32, 2.5, 3.5];
        let copied = arena.alloc_slice(&values);
        assert_eq!(copied, &values);
        assert_eq!(copied.as_ptr() as usize % std::mem::align_of::<f32>(), 0);

        let empty: &mut [u32] = arena.alloc_slice(&[]);
        assert!(empty.is_empty());

        arena.reset();
        let text = arena.alloc_str("OK (F5)");
        assert_eq!(text, "OK (F5)");
        let cap_before = arena.capacity();
        arena.reset();
        let again = arena.alloc_str("OK");
        assert_eq!(again, "OK");
        let cap_after = arena.capacity();
        assert_eq!(cap_after, cap_before, "reused backing store");
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn non_power_of_two_alignment_panics() {
        let mut arena = FrameArena::new();
        let _ = arena.alloc(8, 3);
    }
}
