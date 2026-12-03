//! A batched CUDA backend for rs-poker's generated seven-card rank tables.
use super::{Card, Rankable, eval};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::NonNull;

const _: () = assert!(eval::CARDS_KEY.len() == 64 && eval::CARDS_MASK.len() == 64);

#[repr(C)]
struct RankTables {
    card_keys: *const u64,
    card_masks: *const u64,
    offsets: *const u32,
    ranks: *const u16,
    flushes: *const u16,
    default_key: u64,
    row_shift: u32,
    offsets_len: u32,
    ranks_len: u32,
    flushes_len: u32,
}

unsafe extern "C" {
    fn rsp_cuda_new(tables: &RankTables, capacity: u32, out: &mut *mut c_void) -> c_int;
    fn rsp_cuda_rank(handle: *mut c_void, hands: *const u8, count: u32, scores: *mut u16) -> c_int;
    fn rsp_cuda_free(handle: *mut c_void);
    fn rsp_cuda_error(status: c_int) -> *const c_char;
}

/// Reusable CUDA buffers. Create and use the ranker on the same thread.
pub struct CudaRanker {
    handle: NonNull<c_void>,
    capacity: u32,
    encoded: Vec<[u8; 7]>,
}

impl CudaRanker {
    pub fn new(capacity: u32) -> Result<Self, String> {
        if !(1..=1_048_576).contains(&capacity) {
            return Err("invalid CUDA rank batch capacity".into());
        }
        let tables = RankTables {
            card_keys: eval::CARDS_KEY.as_ptr(),
            card_masks: eval::CARDS_MASK.as_ptr(),
            offsets: eval::ROW_OFFSETS.as_ptr(),
            ranks: eval::LOOKUP.as_ptr(),
            flushes: eval::FLUSH_LOOKUP.as_ptr(),
            default_key: eval::DEFAULT_KEY,
            row_shift: eval::ROW_SHIFT,
            offsets_len: eval::ROW_OFFSETS_LEN as u32,
            ranks_len: eval::LOOKUP_LEN as u32,
            flushes_len: eval::FLUSH_LEN as u32,
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: the generated tables are static and the native call copies them synchronously.
        check(
            unsafe { rsp_cuda_new(&tables, capacity, &mut handle) },
            "initialization",
        )?;
        let handle = NonNull::new(handle).ok_or("CUDA returned a null ranker")?;
        let mut ranker = Self {
            handle,
            capacity,
            encoded: Vec::new(),
        };
        // Check driver/architecture compatibility and both evaluator paths
        // before any training work starts.
        let hands = [
            [0, 1, 2, 3, 4, 17, 30].map(Card::from),
            [0, 13, 26, 39, 3, 18, 30].map(Card::from),
        ];
        let mut scores = Vec::new();
        for hand in hands {
            ranker.rank(&[hand], &mut scores)?;
            if scores[0] != hand.as_slice().rank().to_raw() {
                return Err("CUDA startup hand rank differs from rs-poker CPU".into());
            }
        }
        Ok(ranker)
    }

    pub fn rank(&mut self, hands: &[[Card; 7]], scores: &mut Vec<u16>) -> Result<(), String> {
        if hands.is_empty() || hands.len() > self.capacity as usize {
            return Err("invalid CUDA rank batch length".into());
        }
        self.encoded.clear();
        self.encoded
            .extend(hands.iter().map(|hand| hand.map(u8::from)));
        if self.encoded.iter().flatten().any(|&card| card >= 52) {
            return Err("invalid card index in CUDA rank batch".into());
        }
        scores.resize(hands.len(), 0);
        // SAFETY: the arrays are contiguous (7 bytes per hand), scores has one
        // entry per hand, and the native upload and download finish before return.
        check(
            unsafe {
                rsp_cuda_rank(
                    self.handle.as_ptr(),
                    self.encoded.as_ptr().cast(),
                    hands.len() as u32,
                    scores.as_mut_ptr(),
                )
            },
            "hand ranking",
        )
    }
}

impl Drop for CudaRanker {
    fn drop(&mut self) {
        // SAFETY: the ranker owns this handle exclusively.
        unsafe { rsp_cuda_free(self.handle.as_ptr()) };
    }
}

fn check(status: c_int, operation: &str) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    // SAFETY: CUDA documents this as a static, null-terminated error string.
    let message = unsafe { CStr::from_ptr(rsp_cuda_error(status)) }.to_string_lossy();
    Err(format!("CUDA {operation}: {message} ({status})"))
}
