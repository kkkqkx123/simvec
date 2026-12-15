use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

const LATENCY_BUCKETS: usize = 64;

/// Wait-free latency histogram with power-of-two nanosecond buckets.
///
/// Trades percentile precision (factor-of-two bucket bounds) for wait-free
/// recording on hot search paths. Exact min/max are tracked alongside, so
/// outliers are never lost to bucket rounding.
///
/// Any duration fits without dynamic allocation. Percentile estimates are
/// reported as the upper bound of the bucket holding the target rank, i.e.
/// within a factor of two of the true value.
#[derive(Debug)]
pub struct PowerLatencyHistogram {
    count: AtomicU64,
    total_nanos: AtomicU64,
    min_nanos: AtomicU64,
    max_nanos: AtomicU64,
    buckets: [AtomicU64; LATENCY_BUCKETS],
}

impl Default for PowerLatencyHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerLatencyHistogram {
    pub(crate) const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_nanos: AtomicU64::new(0),
            min_nanos: AtomicU64::new(u64::MAX),
            max_nanos: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; LATENCY_BUCKETS],
        }
    }

    /// Record one observation.
    pub(crate) fn record(&self, nanos: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total_nanos.fetch_add(nanos, Ordering::Relaxed);
        self.min_nanos.fetch_min(nanos, Ordering::Relaxed);
        self.max_nanos.fetch_max(nanos, Ordering::Relaxed);
        let idx = if nanos == 0 {
            0
        } else {
            63 - nanos.leading_zeros() as usize
        };
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
    }

    /// Fold `other` into `self` (window-snapshot merging).
    pub(crate) fn merge_from(&self, other: &PowerLatencyHistogram) {
        let count = other.count.load(Ordering::Relaxed);
        if count == 0 {
            return;
        }
        self.count.fetch_add(count, Ordering::Relaxed);
        self.total_nanos
            .fetch_add(other.total_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        self.min_nanos
            .fetch_min(other.min_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        self.max_nanos
            .fetch_max(other.max_nanos.load(Ordering::Relaxed), Ordering::Relaxed);
        for (dst, src) in self.buckets.iter().zip(other.buckets.iter()) {
            dst.fetch_add(src.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
    pub(crate) fn percentile(&self, total: u64, q: f64) -> Option<u64> {
        if total == 0 {
            return None;
        }
        let target = ((total as f64) * q).ceil() as u64;
        let mut cum = 0u64;
        for (i, bucket) in self.buckets.iter().enumerate() {
            cum += bucket.load(Ordering::Relaxed);
            if cum >= target {
                return Some(if i + 1 >= LATENCY_BUCKETS {
                    u64::MAX
                } else {
                    1u64 << (i + 1)
                });
            }
        }
        Some(u64::MAX)
    }

    pub(crate) fn summary(&self) -> LatencySummary {
        let count = self.count.load(Ordering::Relaxed);
        let total_nanos = self.total_nanos.load(Ordering::Relaxed);
        let (min_nanos, max_nanos) = if count == 0 {
            (None, None)
        } else {
            (
                Some(self.min_nanos.load(Ordering::Relaxed)),
                Some(self.max_nanos.load(Ordering::Relaxed)),
            )
        };
        LatencySummary {
            count,
            total_nanos,
            min_nanos,
            max_nanos,
            p50_nanos: self.percentile(count, 0.50),
            p95_nanos: self.percentile(count, 0.95),
            p99_nanos: self.percentile(count, 0.99),
        }
    }

    /// Zero every observation. Used by [`Metrics::reset`].
    pub(crate) fn reset(&self) {
        self.count.store(0, Ordering::Relaxed);
        self.total_nanos.store(0, Ordering::Relaxed);
        self.min_nanos.store(u64::MAX, Ordering::Relaxed);
        self.max_nanos.store(0, Ordering::Relaxed);
        for bucket in &self.buckets {
            bucket.store(0, Ordering::Relaxed);
        }
    }
}

/// Aggregate view of one latency histogram.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct LatencySummary {
    /// Number of observations recorded.
    pub count: u64,
    /// Sum of all observations, in nanoseconds.
    pub total_nanos: u64,
    /// Smallest observation, or `None` when nothing was recorded.
    pub min_nanos: Option<u64>,
    /// Largest observation, or `None` when nothing was recorded.
    pub max_nanos: Option<u64>,
    /// 50th percentile, in nanoseconds.
    pub p50_nanos: Option<u64>,
    /// 95th percentile, in nanoseconds.
    pub p95_nanos: Option<u64>,
    /// 99th percentile, in nanoseconds.
    pub p99_nanos: Option<u64>,
}

impl LatencySummary {
    /// Mean latency in nanoseconds, or `None` when nothing was recorded.
    pub fn avg_nanos(&self) -> Option<u64> {
        (self.count != 0).then(|| self.total_nanos / self.count)
    }
}

/// Number of time slices in a [`WindowedHistogram`] ring. Six slices make a
/// single stale-pollution event (the CAS-loser case below) cost at most
/// one sixth of the window.
const WINDOW_SLOTS: usize = 6;

#[derive(Debug)]
struct WindowSlot {
    /// Slice epoch + 1; 0 = empty slot.
    stamp: AtomicU64,
    hist: PowerLatencyHistogram,
}

/// Time-sliced ring of histograms covering the trailing `window_ms`.
///
/// Recording is wait-free within a slice (plain atomic ops). Rotation at a
/// slice boundary uses one CAS: the winner clears the slot and stamps the
/// new epoch, a loser records into the fresh slice without clearing — that
/// pollutes at most one slice of the window, the documented precision bound
/// of this P2 feature. Snapshots merge the buckets of every slot still
/// inside the window and recompute percentiles on the merged distribution.
#[derive(Debug)]
pub struct WindowedHistogram {
    /// Window length in milliseconds; 0 disables windowing entirely.
    window_ms: u64,
    slice_ms: u64,
    /// Monotonic-millis anchor (see [`mono_now_ms`]).
    origin_ms: AtomicU64,
    slots: [WindowSlot; WINDOW_SLOTS],
}

/// Windowed view of one latency series.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct WindowedSummary {
    /// Configured window length, milliseconds; 0 = windowing disabled.
    pub window_ms: u64,
    /// How much of the window actually holds samples — right after start or
    /// reset this is below `window_ms`.
    pub coverage_ms: u64,
    /// Merged summary across the active slices.
    pub summary: LatencySummary,
}

impl WindowedHistogram {
    pub(crate) fn new(window_ms: u64) -> Self {
        Self {
            window_ms,
            slice_ms: (window_ms / WINDOW_SLOTS as u64).max(1),
            origin_ms: AtomicU64::new(mono_now_ms()),
            slots: [const {
                WindowSlot {
                    stamp: AtomicU64::new(0),
                    hist: PowerLatencyHistogram::new(),
                }
            }; WINDOW_SLOTS],
        }
    }

    /// Record one observation, or drop it when windowing is disabled.
    pub(crate) fn record(&self, nanos: u64) {
        if self.window_ms == 0 {
            return;
        }
        let epoch =
            mono_now_ms().saturating_sub(self.origin_ms.load(Ordering::Relaxed)) / self.slice_ms;
        let slot = &self.slots[epoch as usize % WINDOW_SLOTS];
        let stamp = epoch + 1;
        let old = slot.stamp.load(Ordering::Relaxed);
        if old != stamp {
            // Slice boundary: the CAS winner clears the stale histogram and
            // stamps the new epoch; losers record anyway (≤ one slice of
            // stale-sample pollution).
            if slot
                .stamp
                .compare_exchange(old, stamp, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                slot.hist.reset();
            }
        }
        slot.hist.record(nanos);
    }

    /// Merge every slot still inside the window into one summary.
    pub(crate) fn summary(&self) -> WindowedSummary {
        if self.window_ms == 0 {
            return WindowedSummary::default();
        }
        let current_epoch =
            mono_now_ms().saturating_sub(self.origin_ms.load(Ordering::Relaxed)) / self.slice_ms;
        let merged = PowerLatencyHistogram::new();
        let mut active = 0u64;
        for slot in &self.slots {
            let stamp = slot.stamp.load(Ordering::Relaxed);
            if stamp == 0 {
                continue;
            }
            let epoch = stamp - 1;
            if current_epoch.saturating_sub(epoch) < WINDOW_SLOTS as u64 {
                merged.merge_from(&slot.hist);
                active += 1;
            }
        }
        WindowedSummary {
            window_ms: self.window_ms,
            coverage_ms: active * self.slice_ms,
            summary: merged.summary(),
        }
    }

    /// Drop every observation and restart the window origin.
    pub(crate) fn reset(&self) {
        self.origin_ms.store(mono_now_ms(), Ordering::Relaxed);
        for slot in &self.slots {
            slot.stamp.store(0, Ordering::Relaxed);
            slot.hist.reset();
        }
    }
}

/// Monotonic milliseconds since process start (0 on wasm32, which has no
/// `Instant`). Tests may pin the value through the thread-local override.
pub(crate) fn mono_now_ms() -> u64 {
    #[cfg(test)]
    {
        let pinned = CLOCK_MS.with(|c| c.get());
        if let Some(ms) = pinned {
            return ms;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_millis() as u64
    }
}

// Test-only wall clock pin for deterministic window rotation tests.
#[cfg(test)]
thread_local! {
    pub(crate) static CLOCK_MS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Trailing window length for [`WindowedHistogram`], from
/// `SIMVEC_METRICS_WINDOW_SECS` (default 300 s; 0 disables windowing).
pub(crate) fn window_ms_from_env() -> u64 {
    std::env::var("SIMVEC_METRICS_WINDOW_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|secs| secs.saturating_mul(1000))
        .unwrap_or(300_000)
}

/// Wall-clock millis since the unix epoch, or 0 on platforms without a
/// usable clock (wasm32-unknown-unknown panics in `SystemTime::now`).
pub(crate) fn unix_ms_now() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}
