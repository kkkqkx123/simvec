//! Fuzzy snapshot support: mutability classification, seal tokens and the
//! lock-free copy of the stable file set.
//!
//! The classification table is the V-S3 audit product (shared with V-C1):
//! while the snapshot holds `compact_mutex` only, the commit applier may
//! still append the WAL, the tail segment, payload stores and `meta.bin`, and
//! `drain_pending_*` (under `build_mutex` only) may replace derived index
//! files. Everything else in the generation is frozen for the duration of
//! the lock and can be copied outside the queue gate after sealing it with
//! a `(dev, ino, len, mtime_ns, ctime_ns)` token.

use std::collections::HashMap;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::{checked_path, CopySession, CopyTask, SnapshotFile, WalCopy};

/// Minimum volatile payload (in bytes) that may be copied inside the gate.
/// Collections with more volatile bytes (payload-heavy or fresh stores) use
/// the full gated S-A path instead; the other half of the threshold is 25%
/// of the total snapshot bytes.
pub(crate) const VOLATILE_ADMISSION_MIN_BYTES: u64 = 8 * 1024 * 1024;
/// How many catch-up rounds the protocol allows before falling back to S-A.
pub(crate) const CATCHUP_ROUNDS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mutability {
    /// May be written while the snapshot holds `compact_mutex`; copied inside
    /// the queue gate in both Gate#1 and Gate#2.
    Volatile,
    /// Frozen while `compact_mutex` is held; copied outside the gate against
    /// a seal token and recopied under Gate#2 if the seal changed.
    Stable,
}

/// Layout facts needed by [`classify`].
pub(crate) struct Layout {
    /// `generations/g<20-digit id>` prefix (without trailing slash).
    pub(crate) generation_prefix: String,
    /// First slot (`segments/<start>` name) of the appendable tail segment.
    pub(crate) tail_start: u32,
}

/// Explicit classification table. `None` means "unknown path" — the caller
/// treats it as [`Mutability::Volatile`], and the table-driven test asserts
/// that every path a real fixture produces has an explicit class.
pub(crate) fn classify(rel: &str, layout: &Layout) -> Option<Mutability> {
    use Mutability::{Stable, Volatile};
    if rel == "generation.bin" {
        return Some(Volatile);
    }
    if rel.starts_with("wal/") {
        return Some(Volatile);
    }
    if rel == "segments.json" || rel == "field_indexes.bin" {
        return Some(Stable);
    }
    if rel == "payload_indexes.json" || rel == "spaces.json" {
        return Some(Volatile);
    }
    let prefix = format!("{}/", layout.generation_prefix);
    let rest = rel.strip_prefix(&prefix)?;
    if rest == "meta.bin"
        || rest == "payload_indexes.json"
        || rest == "quant.bin"
        || rest == "quant_meta.bin"
        || rest == "spaces.json"
    {
        return Some(Volatile);
    }
    if rest == "segments.json" || rest == "field_indexes.bin" {
        return Some(Stable);
    }
    // Derived ANN/quantization artifacts are rebuilt by `drain_pending_*`
    // while only `build_mutex` is held.
    if (rest.starts_with("hnsw_") || rest.starts_with("ivf_") || rest.starts_with("quant_seg_"))
        && rest.ends_with(".bin")
    {
        return Some(Volatile);
    }
    let seg_rest = rest.strip_prefix("segments/")?;
    let (dir_name, inner) = seg_rest.split_once('/')?;
    let start: u32 = dir_name.parse().ok()?;
    if inner.starts_with("payloads_store/") || inner == "payloads_store" {
        // Payload pages/tracker for any segment can be appended or retired by
        // the applier until the next checkpoint.
        return Some(Volatile);
    }
    if (inner.starts_with("hnsw_seg_")
        || inner.starts_with("ivf_seg_")
        || inner.starts_with("quant_seg_"))
        && inner.ends_with(".bin")
    {
        return Some(Volatile);
    }
    if start == layout.tail_start {
        // The appendable tail receives vectors, keys, tombstones and tracker
        // updates from the commit applier.
        return Some(Volatile);
    }
    match inner {
        "vectors.bin" | "keys.bin" | "vector_dtype.bin" | "tombstones.bin"
        | "id_tracker.bin" => Some(Stable),
        _ => None,
    }
}

/// Public wrapper: unknown paths are always copied inside the gate.
pub(crate) fn mutability_class(rel: &str, layout: &Layout) -> Mutability {
    classify(rel, layout).unwrap_or(Mutability::Volatile)
}

/// Admission decision for S-B: the volatile set must fit in
/// `max(8 MiB, 25% of total snapshot bytes)`.
pub(crate) fn admit_fuzzy(volatile_bytes: u64, total_bytes: u64) -> bool {
    volatile_bytes <= VOLATILE_ADMISSION_MIN_BYTES.max(total_bytes / 4)
}

/// Derive the layout marker from a file list (the only thing the
/// classifier needs besides the segment width is the tail segment start).
pub(crate) fn layout_for(generation_prefix: &str, tasks: &[CopyTask]) -> Layout {
    let lead = format!("{generation_prefix}/segments/");
    let mut tail_start = 0u32;
    for task in tasks {
        if let Some(rest) = task.rel.strip_prefix(&lead) {
            if let Some((dir, _)) = rest.split_once('/') {
                if let Ok(start) = dir.parse::<u32>() {
                    tail_start = tail_start.max(start);
                }
            }
        }
    }
    Layout {
        generation_prefix: generation_prefix.to_string(),
        tail_start,
    }
}

/// Walk the collection tree exactly like the gated path: `generation.bin`,
/// the generation directory and the WAL directory.
pub(crate) fn walk_tasks(
    root: &Path,
    generation_dir: &Path,
    generation_prefix: &str,
    wal_dir: &Path,
    wal: &WalCopy<'_>,
) -> crate::error::Result<Vec<CopyTask>> {
    let mut tasks =
        super::plan_file(&root.join("generation.bin"), "generation.bin", Some(wal)).tasks;
    let mut gen_plan = super::plan_tree(generation_dir, generation_prefix, Some(wal))?;
    tasks.append(&mut gen_plan.tasks);
    let mut wal_plan = super::plan_tree(wal_dir, "wal", Some(wal))?;
    tasks.append(&mut wal_plan.tasks);
    Ok(tasks)
}

/// Expected source size for admission accounting.
pub(crate) fn task_bytes(task: &CopyTask) -> u64 {
    if let Some(limit) = task.limit {
        return limit;
    }
    std::fs::metadata(&task.src).map(|m| m.len()).unwrap_or(0)
}

/// Strong identity of one stable file at Gate#1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SealToken {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) len: u64,
    pub(crate) mtime_ns: i128,
    pub(crate) ctime_ns: i128,
}

#[cfg(unix)]
pub(crate) fn seal_of(meta: &Metadata) -> SealToken {
    use std::os::unix::fs::MetadataExt;
    SealToken {
        dev: meta.dev(),
        ino: meta.ino(),
        len: meta.len(),
        mtime_ns: meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128,
        ctime_ns: meta.ctime() as i128 * 1_000_000_000 + meta.ctime_nsec() as i128,
    }
}

#[cfg(not(unix))]
pub(crate) fn seal_of(meta: &Metadata) -> SealToken {
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0);
    SealToken {
        dev: 0,
        ino: 0,
        len: meta.len(),
        mtime_ns: modified,
        ctime_ns: modified,
    }
}

fn seal_matches(meta: &Metadata, seal: &SealToken) -> bool {
    seal_of(meta) == *seal
}

/// One stable file together with the seal captured under Gate#1.
pub(crate) struct StableEntry {
    pub(crate) task: CopyTask,
    pub(crate) seal: SealToken,
}

/// Result of the lock-free stable copy phase.
pub(crate) struct StableOutcome {
    pub(crate) rows: Vec<SnapshotFile>,
    pub(crate) dirty: Vec<String>,
    pub(crate) reused: usize,
}

enum SealedItem {
    Dirty(String),
    Row { row: SnapshotFile, reused: bool },
}

struct SealedCtx<'a> {
    session: &'a CopySession,
    sync: super::SyncMode,
}

fn hash_from_file(file: &mut File, limit: Option<u64>) -> crate::error::Result<(u64, u32)> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = crate::checksum::Hasher::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut len = 0u64;
    loop {
        let remaining = match limit {
            Some(limit) => limit.saturating_sub(len),
            None => u64::MAX,
        };
        if remaining == 0 {
            break;
        }
        let want = remaining.min(buffer.len() as u64) as usize;
        let read = file.read(&mut buffer[..want])?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        len += read as u64;
    }
    Ok((len, hasher.finalize()))
}

fn stream_from_file(
    file: &mut File,
    target: &Path,
    limit: Option<u64>,
    sync: super::SyncMode,
) -> crate::error::Result<(u64, u32)> {
    file.seek(SeekFrom::Start(0))?;
    let mut output = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(target)?;
    let mut hasher = crate::checksum::Hasher::new();
    let mut buffer = vec![0u8; 256 * 1024];
    let mut len = 0u64;
    loop {
        let remaining = match limit {
            Some(limit) => limit.saturating_sub(len),
            None => u64::MAX,
        };
        if remaining == 0 {
            break;
        }
        let want = remaining.min(buffer.len() as u64) as usize;
        let read = file.read(&mut buffer[..want])?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output.write_all(&buffer[..read])?;
        len += read as u64;
    }
    if sync == super::SyncMode::PerFile {
        output.sync_data()?;
    }
    Ok((len, hasher.finalize()))
}

fn copy_sealed_one(
    entry: &StableEntry,
    dest: &Path,
    version: u64,
    base: Option<(&Path, &HashMap<&str, &SnapshotFile>)>,
    ctx: &SealedCtx<'_>,
) -> crate::error::Result<SealedItem> {
    let task = &entry.task;
    let target = dest.join(&task.rel);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut input = File::open(&task.src)?;
    // Check the seal on the opened handle before copying a single byte: a
    // replaced inode (rename/tmp) or rewritten file is marked dirty and left
    // for Gate#2.
    if !seal_matches(&input.metadata()?, &entry.seal) {
        return Ok(SealedItem::Dirty(task.rel.clone()));
    }

    if let Some((base_dir, index)) = base {
        let (len, crc32) = hash_from_file(&mut input, task.limit)?;
        if !seal_matches(&input.metadata()?, &entry.seal) {
            return Ok(SealedItem::Dirty(task.rel.clone()));
        }
        if let Some(row) = index.get(task.rel.as_str()) {
            if row.version == version && row.len == len && row.crc32 == crc32 {
                if let Ok(from) = checked_path(base_dir, &task.rel) {
                    if from.is_file() {
                        let _ = std::fs::remove_file(&target);
                        if std::fs::hard_link(&from, &target).is_ok() {
                            return Ok(SealedItem::Row {
                                row: SnapshotFile {
                                    path: task.rel.clone(),
                                    version,
                                    len,
                                    crc32,
                                },
                                reused: true,
                            });
                        }
                    }
                }
            }
        }
        let (len, crc32) = stream_from_file(&mut input, &target, task.limit, ctx.sync)?;
        if !seal_matches(&input.metadata()?, &entry.seal) {
            let _ = std::fs::remove_file(&target);
            return Ok(SealedItem::Dirty(task.rel.clone()));
        }
        return Ok(SealedItem::Row {
            row: SnapshotFile {
                path: task.rel.clone(),
                version,
                len,
                crc32,
            },
            reused: false,
        });
    }

    let (len, crc32) = stream_from_file(&mut input, &target, task.limit, ctx.sync)?;
    if !seal_matches(&input.metadata()?, &entry.seal) {
        let _ = std::fs::remove_file(&target);
        return Ok(SealedItem::Dirty(task.rel.clone()));
    }
    let _ = ctx.session;
    Ok(SealedItem::Row {
        row: SnapshotFile {
            path: task.rel.clone(),
            version,
            len,
            crc32,
        },
        reused: false,
    })
}

/// Copy the stable set outside the queue gate, verifying each entry's seal
/// before and after its single-open copy. Entries whose seal changed are
/// reported as dirty (their partial destination file is removed).
pub(crate) fn copy_stable(
    session: &CopySession,
    entries: &[StableEntry],
    dest: &Path,
    version: u64,
    base: Option<(&Path, &super::SnapshotInfo)>,
    sync: super::SyncMode,
) -> crate::error::Result<StableOutcome> {
    let base_index: Option<HashMap<&str, &SnapshotFile>> = base.map(|(_, info)| {
        info.files
            .iter()
            .map(|row| (row.path.as_str(), row))
            .collect()
    });
    let base_ctx = base.map(|(dir, _)| (dir, base_index.as_ref().unwrap()));
    let ctx = SealedCtx { session, sync };
    let results: Vec<crate::error::Result<SealedItem>> = if entries.len() <= 1 {
        entries
            .iter()
            .map(|entry| copy_sealed_one(entry, dest, version, base_ctx, &ctx))
            .collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(entries.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::channel::<(usize, crate::error::Result<SealedItem>)>();
        let mut slots: Vec<Option<crate::error::Result<SealedItem>>> =
            (0..entries.len()).map(|_| None).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let tx = tx.clone();
                let next = &next;
                let failed = &failed;
                let ctx = &ctx;
                scope.spawn(move || loop {
                    if failed.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= entries.len() {
                        break;
                    }
                    let result = copy_sealed_one(&entries[idx], dest, version, base_ctx, ctx);
                    let is_err = result.is_err();
                    let _ = tx.send((idx, result));
                    if is_err {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                });
            }
            drop(tx);
            for (idx, result) in rx {
                slots[idx] = Some(result);
            }
        });
        slots
            .into_iter()
            .map(|slot| {
                slot.unwrap_or_else(|| {
                    Err(crate::error::VectorSearchError::Io(std::io::Error::other(
                        "stable copy worker stopped before this file",
                    )))
                })
            })
            .collect()
    };
    let mut outcome = StableOutcome {
        rows: Vec::new(),
        dirty: Vec::new(),
        reused: 0,
    };
    for result in results {
        match result? {
            SealedItem::Dirty(rel) => outcome.dirty.push(rel),
            SealedItem::Row { row, reused } => {
                if reused {
                    outcome.reused += 1;
                }
                outcome.rows.push(row);
            }
        }
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn layout() -> Layout {
        Layout {
            generation_prefix: "generations/g00000000000000000007".to_string(),
            tail_start: 8,
        }
    }

    fn task(rel: &str) -> CopyTask {
        CopyTask {
            src: PathBuf::from(rel),
            rel: rel.to_string(),
            limit: None,
        }
    }

    #[test]
    fn mutability_table_covers_every_fixture_path() {
        let l = layout();
        let p = "generations/g00000000000000000007";
        let cases: &[(String, Mutability)] = &[
            ("generation.bin".to_string(), Mutability::Volatile),
            ("wal/log.bin".to_string(), Mutability::Volatile),
            ("wal/acked-lsn".to_string(), Mutability::Volatile),
            (format!("{p}/meta.bin"), Mutability::Volatile),
            (format!("{p}/segments.json"), Mutability::Stable),
            (format!("{p}/field_indexes.bin"), Mutability::Stable),
            (format!("{p}/payload_indexes.json"), Mutability::Volatile),
            (format!("{p}/quant.bin"), Mutability::Volatile),
            (format!("{p}/quant_meta.bin"), Mutability::Volatile),
            (format!("{p}/hnsw_grp_0000000000.bin"), Mutability::Volatile),
            (format!("{p}/segments/0000000000/vectors.bin"), Mutability::Stable),
            (format!("{p}/segments/0000000000/keys.bin"), Mutability::Stable),
            (format!("{p}/segments/0000000000/vector_dtype.bin"), Mutability::Stable),
            (format!("{p}/segments/0000000000/tombstones.bin"), Mutability::Stable),
            (format!("{p}/segments/0000000000/id_tracker.bin"), Mutability::Stable),
            (
                format!("{p}/segments/0000000000/payloads_store/page_0000.bin"),
                Mutability::Volatile,
            ),
            (
                format!("{p}/segments/0000000000/hnsw_seg_0000000000.bin"),
                Mutability::Volatile,
            ),
            (
                format!("{p}/segments/0000000000/ivf_seg_0000000000.bin"),
                Mutability::Volatile,
            ),
            (
                format!("{p}/segments/0000000000/quant_seg_0000000000.bin"),
                Mutability::Volatile,
            ),
            (format!("{p}/segments/0000000008/vectors.bin"), Mutability::Volatile),
            (format!("{p}/segments/0000000008/keys.bin"), Mutability::Volatile),
            (
                format!("{p}/segments/0000000008/payloads_store/tracker.bin"),
                Mutability::Volatile,
            ),
        ];
        for (rel, expected) in cases {
            assert_eq!(classify(rel, &l), Some(*expected), "path {rel}");
        }
        assert_eq!(
            mutability_class("generations/g9/segments/0000000000/mystery.bin", &l),
            Mutability::Volatile
        );
    }

    #[test]
    fn layout_and_admission_boundaries() {
        let tasks: Vec<CopyTask> = [
            "generations/g1/segments/0000000000/vectors.bin",
            "generations/g1/segments/0000000008/vectors.bin",
        ]
        .iter()
        .map(|rel| task(rel))
        .collect();
        let l = layout_for("generations/g1", &tasks);
        assert_eq!(l.tail_start, 8);
        assert!(admit_fuzzy(0, 0));
        assert!(admit_fuzzy(VOLATILE_ADMISSION_MIN_BYTES, 0));
        assert!(!admit_fuzzy(VOLATILE_ADMISSION_MIN_BYTES + 1, 0));
        // Below 32 MiB total the 8 MiB floor governs the 25% rule.
        assert!(admit_fuzzy(25, 100));
        assert!(admit_fuzzy(VOLATILE_ADMISSION_MIN_BYTES, 100));
        assert!(!admit_fuzzy(VOLATILE_ADMISSION_MIN_BYTES + 1, 100));
        assert!(admit_fuzzy(16_000_000, 64_000_000));
        assert!(!admit_fuzzy(16_000_001, 64_000_000));
    }
}
