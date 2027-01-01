//! Zero-dependency per-frame CPU profiler.
//!
//! Call sites wrap work in [`scope`], which returns a guard that accumulates elapsed time into a
//! thread-local table on drop. Once per frame [`take_frame`] swaps the table out and returns it
//! sorted by cost, so HUD/log code can print a breakdown without pulling in an external profiler.
//!
//! Nested scopes are supported: the parent's inclusive time includes the children, which is what
//! you want for "egui took X ms of the frame" questions. Costs ~50 ns per scope on a warm path.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

thread_local! {
    static ACC: RefCell<BTreeMap<&'static str, (u32, f64)>> = const { RefCell::new(BTreeMap::new()) };
}

pub struct Scope {
    name: &'static str,
    start: Instant,
}

impl Drop for Scope {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.0;
        let name = self.name;
        ACC.with(|acc| {
            if let Ok(mut map) = acc.try_borrow_mut() {
                let slot = map.entry(name).or_insert((0, 0.0));
                slot.0 += 1;
                slot.1 += ms;
            }
        });
    }
}

/// Starts a named CPU scope; time is recorded when the guard is dropped.
pub fn scope(name: &'static str) -> Scope {
    Scope {
        name,
        start: Instant::now(),
    }
}

/// Drains the scopes accumulated since the last call: `(name, calls, total_ms)`, heaviest first.
pub fn take_frame() -> Vec<(&'static str, u32, f64)> {
    let raw = ACC.with(|acc| std::mem::take(&mut *acc.borrow_mut()));
    let mut out: Vec<(&'static str, u32, f64)> =
        raw.into_iter().map(|(n, (c, ms))| (n, c, ms)).collect();
    out.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Formats a drained frame as `frame=12.34 egui=3.21 render=2.10` for logs.
pub fn format_spans(spans: &[(&'static str, u32, f64)]) -> String {
    spans
        .iter()
        .map(|(name, calls, ms)| {
            if *calls > 1 {
                format!("{name}={ms:.2}({calls}x)")
            } else {
                format!("{name}={ms:.2}")
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_accumulate_per_name_and_take_frame_drains_them() {
        let _ = take_frame(); // start clean even if another test ran first
        {
            let _outer = scope("outer");
            {
                let _inner = scope("inner");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            {
                let _inner2 = scope("inner");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let spans = take_frame();
        let inner = spans
            .iter()
            .find(|(n, _, _)| *n == "inner")
            .expect("inner scope recorded");
        assert_eq!(inner.1, 2, "two calls must be merged into one row");
        assert!(
            inner.2 >= 3.0,
            "two 2 ms sleeps must total >= 3 ms: {}",
            inner.2
        );
        let outer = spans
            .iter()
            .find(|(n, _, _)| *n == "outer")
            .expect("outer scope recorded");
        assert!(outer.2 >= inner.2, "parent is inclusive of children");
        assert!(
            spans[0].2 >= spans[spans.len() - 1].2,
            "sorted heaviest first"
        );
        assert!(take_frame().is_empty(), "take_frame drains the table");
        let text = format_spans(&[("a", 1, 1.5), ("b", 3, 2.0)]);
        assert_eq!(text, "a=1.50 b=2.00(3x)");
    }
}
