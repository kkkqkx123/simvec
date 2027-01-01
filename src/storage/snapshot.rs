//! Versioned, checksummed snapshot envelope shared by exact-scan stores.
//!
//! The snapshot is a derived structure: the WAL remains the commit authority.
//! A corrupt or truncated snapshot is ignored on open and the WAL is replayed
//! from the beginning, so a failed checkpoint can never lose committed data.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;

use super::{generation, CollectionStore};
use crate::error::{Result, VectorSearchError};

pub(crate) mod fuzzy;

const SNAPSHOT_MAGIC: [u8; 4] = *b"SVPC";
const SNAPSHOT_VERSION: u16 = 1;

/// Serialize `value` into a complete 10-byte-envelope payload.
fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    let bytes = postcard::to_stdvec(value)?;
    let mut payload = Vec::with_capacity(10 + bytes.len());
    payload.extend_from_slice(&SNAPSHOT_MAGIC);
    payload.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    payload.extend_from_slice(&crate::checksum::hash(&bytes).to_le_bytes());
    payload.extend_from_slice(&bytes);
    Ok(payload)
}

/// Write `value` to a temporary file, fsync it, then publish by rename.
pub fn write<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let payload = encode(value)?;
    let temp = path.with_extension("tmp");
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&temp)?;
    file.write_all(&payload)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temp, path)?;
    if let Some(parent) = path.parent() {
        let dir = File::open(parent)?;
        dir.sync_all()?;
    }
    Ok(())
}

/// Write the same envelope to `path` **without** renaming it into place.
///
/// Used by records that a later step in the same checkpoint publishes with an
/// explicit rename: the file is durable but invisible to readers until then,
/// which is what lets a flush run outside the queue gate (see the per-segment
/// id tracker in `segments.rs`). The parent directory is not fsynced here —
/// the publish step owns that.
pub fn write_staged<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let payload = encode(value)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.write_all(&payload)?;
    file.sync_all()?;
    Ok(())
}

/// Read a published snapshot. Missing or corrupt files read as `None`.
pub fn read<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    let Ok(mut file) = File::open(path) else {
        return Ok(None);
    };
    let mut header = [0u8; 10];
    if file.read_exact(&mut header).is_err() {
        return Ok(None);
    }
    if header[0..4] != SNAPSHOT_MAGIC
        || u16::from_le_bytes(header[4..6].try_into().expect("version slice")) != SNAPSHOT_VERSION
    {
        return Ok(None);
    }
    let expected = u32::from_le_bytes(header[6..10].try_into().expect("crc slice"));
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() || crate::checksum::hash(&bytes) != expected {
        return Ok(None);
    }
    postcard::from_bytes(&bytes)
        .map(Some)
        .map_err(|e| VectorSearchError::CorruptData(e.to_string()))
}

/// Strict variant of [`read`] for commit metadata: a missing file yields
/// `Ok(None)`, but a present file with a bad magic/version/CRC is
/// `CorruptData` instead of being silently ignored. Used by dtype headers,
/// which are authoritative layout metadata rather than derived snapshots.
pub fn read_strict<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    if !path.exists() {
        return Ok(None);
    }
    let Some(value) = read(path)? else {
        return Err(VectorSearchError::CorruptData(format!(
            "corrupt metadata file {}",
            path.display()
        )));
    };
    Ok(Some(value))
}

/// Manifest file name of a copied collection snapshot.
pub const SNAPSHOT_MANIFEST_FILE: &str = "snapshot.json";

pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;

/// One copied file, addressed relative to the snapshot root.
///
/// `version` is the generation that produced the file; WAL files keep the
/// generation they were bound to. Incremental snapshots reuse a base file
/// only when all four fields agree, so a same-length rewrite is never reused.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SnapshotFile {
    pub path: String,
    pub version: u64,
    pub len: u64,
    pub crc32: u32,
}

/// Durable description of a point-in-time collection copy.
///
/// `lsn` is the generation replay floor at copy time. The snapshot also
/// carries every surviving WAL segment, so a restore can replay anything the
/// copied generation does not contain without reaching into the live store.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SnapshotInfo {
    /// Manifest format version.
    pub version: u32,
    /// Generation that produced this snapshot.
    pub generation: u64,
    /// Replay floor at copy time; the WAL below it is not needed.
    pub lsn: u64,
    /// Files linked from a verified base snapshot instead of copied.
    pub reused_files: usize,
    /// Every file belonging to this snapshot, relative to the root.
    pub files: Vec<SnapshotFile>,
}

/// Publish a snapshot manifest. The envelope gives it the same torn-write
/// protection as the generation manifest.
pub fn write_info(path: &Path, info: &SnapshotInfo) -> Result<()> {
    write(path, info)
}

/// Verify that every file named by a snapshot manifest is present, has the
/// recorded length and matches its CRC. Extra files are allowed so a caller
/// can attach its own metadata without invalidating the snapshot.
pub fn verify_snapshot(dir: &Path) -> Result<SnapshotInfo> {
    let path = dir.join(SNAPSHOT_MANIFEST_FILE);
    let Some(info) = read::<SnapshotInfo>(&path)? else {
        return Err(VectorSearchError::CorruptData(format!(
            "missing or corrupt snapshot manifest {}",
            path.display()
        )));
    };
    if info.version != SNAPSHOT_FORMAT_VERSION {
        return Err(VectorSearchError::CorruptData(format!(
            "unsupported snapshot manifest version {}",
            info.version
        )));
    }
    let generation = super::generation::Generation::open(dir)?;
    if generation.id() != info.generation || generation.lsn() != info.lsn {
        return Err(VectorSearchError::CorruptData(format!(
            "snapshot manifest describes generation {} at lsn {}, but generation.bin says {} at {}",
            info.generation,
            info.lsn,
            generation.id(),
            generation.lsn()
        )));
    }
    for file in &info.files {
        // Every file — including the single WAL log — is bound to the
        // generation that published it. A log that did not change under an
        // unchanged generation still reuses the base snapshot entry through
        // the length/checksum match below.
        if file.version != info.generation {
            return Err(VectorSearchError::CorruptData(format!(
                "snapshot file {} is bound to generation {}, expected {}",
                file.path, file.version, info.generation
            )));
        }
        let target = checked_path(dir, &file.path)?;
        let (len, crc32) = file_checksum(&target)?;
        if len != file.len || crc32 != file.crc32 {
            return Err(VectorSearchError::CorruptData(format!(
                "snapshot file {} failed verification",
                file.path
            )));
        }
    }
    Ok(info)
}

/// Resolve a manifest path without allowing it to leave `base`.
pub(crate) fn checked_path(base: &Path, rel: &str) -> Result<PathBuf> {
    let path = Path::new(rel);
    let safe = path
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    if !safe || path.as_os_str().is_empty() {
        return Err(VectorSearchError::CorruptData(format!(
            "snapshot path escapes the snapshot root: {rel}"
        )));
    }
    Ok(base.join(path))
}

/// Stream a file's length and CRC without holding the whole file in memory.
pub(crate) fn file_checksum(path: &Path) -> Result<(u64, u32)> {
    file_checksum_prefix(path, None)
}

/// Checksum the first `limit` bytes of `path` (every byte when `None`).
///
/// The log file is preallocated, so a snapshot stores only its valid
/// prefix; the manifest entry has to describe exactly those bytes.
pub(crate) fn file_checksum_prefix(path: &Path, limit: Option<u64>) -> Result<(u64, u32)> {
    let mut file = File::open(path)?;
    let mut hasher = crate::checksum::Hasher::new();
    let mut buffer = [0u8; 64 * 1024];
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

/// Restore a verified collection snapshot into a new directory.
///
/// The destination must not exist: restoring into a live collection would
/// mix two generations and two WALs under one lock file. Opening the restored
/// collection before returning exercises the same replay path a real restart
/// uses, so a snapshot with a mismatched manifest fails here rather than on
/// first use.
pub fn restore_snapshot(src: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<()> {
    let src = src.as_ref();
    let dest = dest.as_ref();
    let info = verify_snapshot(src)?;
    if dest.exists() {
        return Err(VectorSearchError::InvalidConfig(format!(
            "restore destination {} already exists",
            dest.display()
        )));
    }
    std::fs::create_dir_all(dest)?;
    for file in &info.files {
        let target = checked_path(dest, &file.path)?;
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        copy_snapshot_bytes(&checked_path(src, &file.path)?, &target)?;
    }
    generation::sync_tree(dest)?;
    let restored = CollectionStore::open(dest)?;
    drop(restored);
    Ok(())
}

/// How the WAL subtree is copied into a snapshot.
pub(crate) struct WalCopy<'a> {
    /// Directory being walked. Only `log.bin` gets log treatment; every
    /// other file stays generation-bound.
    pub(crate) root: &'a Path,
    /// Valid frontier of the single log file: the copy is limited to this
    /// valid prefix, the rest is preallocated slack (or a torn tail) that
    /// replay treats as the end of the log. `CollectionStore::open`
    /// extends a short log back to capacity.
    pub(crate) valid_end: u64,
}

/// One file scheduled for copying into the snapshot destination.
pub(crate) struct CopyTask {
    pub(crate) src: PathBuf,
    /// Manifest path relative to the snapshot root.
    pub(crate) rel: String,
    /// `Some(valid_end)` for the single WAL log file (copy its valid prefix),
    /// `None` for a whole file.
    pub(crate) limit: Option<u64>,
}

/// A whole-tree copy plan: the files to copy plus the directories that must
/// exist (and be fsynced) below the snapshot root.
pub(crate) struct CopyPlan {
    pub(crate) tasks: Vec<CopyTask>,
    pub(crate) dirs: Vec<String>,
}

/// How the destination tree is made durable before the manifest is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SyncMode {
    /// One `syncfs(2)` of the destination filesystem after every file is
    /// written (Linux only; what a fresh multi-file snapshot wants, since
    /// per-file fsync commits the journal once per file).
    Syncfs,
    /// `fdatasync` each written file inside its worker, then fsync each
    /// created directory bottom-up (non-Linux, or small file sets).
    PerFile,
}

/// Pick the durability barrier: `SIMVEC_SNAPSHOT_SYNC=perfile|syncfs`
/// overrides; otherwise `Syncfs` on Linux when the plan writes at least
/// [`SYNCFS_MIN_FILES`] files, `PerFile` below that.
pub(crate) const SYNCFS_MIN_FILES: usize = 16;

pub(crate) fn sync_mode_for(planned_files: usize) -> SyncMode {
    match std::env::var("SIMVEC_SNAPSHOT_SYNC").ok().as_deref() {
        Some("perfile") => return SyncMode::PerFile,
        Some("syncfs") if cfg!(target_os = "linux") => return SyncMode::Syncfs,
        _ => {}
    }
    if cfg!(target_os = "linux") && planned_files >= SYNCFS_MIN_FILES {
        SyncMode::Syncfs
    } else {
        SyncMode::PerFile
    }
}

fn limit_for(src: &Path, wal: Option<&WalCopy<'_>>) -> Option<u64> {
    wal.filter(|wal| {
        src.parent() == Some(wal.root) && src.file_name().is_some_and(|name| name == "log.bin")
    })
    .map(|wal| wal.valid_end)
}

/// Plan a single file copy (the `generation.bin` file copied before the
/// probe callback).
pub(crate) fn plan_file(src: &Path, rel: &str, wal: Option<&WalCopy<'_>>) -> CopyPlan {
    CopyPlan {
        tasks: vec![CopyTask {
            src: src.to_path_buf(),
            rel: rel.to_string(),
            limit: limit_for(src, wal),
        }],
        dirs: Vec::new(),
    }
}

fn walk_tree(
    root: &Path,
    rel: &str,
    wal: Option<&WalCopy<'_>>,
    plan: &mut CopyPlan,
) -> Result<()> {
    plan.dirs.push(rel.to_string());
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let child_rel = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            walk_tree(&path, &child_rel, wal, plan)?;
        } else {
            plan.tasks.push(CopyTask {
                limit: limit_for(&path, wal),
                src: path,
                rel: child_rel,
            });
        }
    }
    Ok(())
}

/// Plan copying the directory tree at `root` into `rel` under the snapshot
/// root.
pub(crate) fn plan_tree(root: &Path, rel: &str, wal: Option<&WalCopy<'_>>) -> Result<CopyPlan> {
    let mut plan = CopyPlan {
        tasks: Vec::new(),
        dirs: Vec::new(),
    };
    walk_tree(root, rel, wal, &mut plan)?;
    Ok(plan)
}

/// Probe-once clone capability for one snapshot pass: `FICLONE` is tried on
/// the first cloneable file; an "unsupported" errno latches the whole pass
/// onto the stream path so ext4-like volumes pay the probe only once instead
/// of once per file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CloneState {
    Untried,
    Supported,
    Unsupported,
}

#[cfg(test)]
thread_local! {
    /// Test-only: `FICLONE` probes issued by the snapshot passes of *this*
    /// thread. A process-global counter would be polluted by other tests
    /// taking snapshots in parallel (the lib test harness runs every test on
    /// its own thread against the same statics), so the per-pass count is
    /// accumulated into the caller thread's slot when a `CopySession` drops.
    static CLONE_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only: how many `FICLONE` probe calls the copy engine issued for the
/// snapshot passes of the current thread so far.
#[cfg(test)]
pub(crate) fn clone_attempts() -> usize {
    CLONE_ATTEMPTS.with(|attempts| attempts.get())
}

/// Test-only: reset the `FICLONE` attempt counter of the current thread.
#[cfg(test)]
pub(crate) fn reset_clone_attempts() {
    CLONE_ATTEMPTS.with(|attempts| attempts.set(0));
}

/// Clone-probe state shared by every `execute_copy` call of one snapshot
/// pass, so `FICLONE` is probed only once per pass (not once per sub-plan).
pub(crate) struct CopySession {
    clone_state: std::sync::Mutex<CloneState>,
    #[cfg(test)]
    probes: std::sync::atomic::AtomicUsize,
}

impl CopySession {
    pub(crate) fn new() -> Self {
        CopySession {
            clone_state: std::sync::Mutex::new(CloneState::Untried),
            #[cfg(test)]
            probes: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

#[cfg(test)]
impl Drop for CopySession {
    fn drop(&mut self) {
        let probes = *self.probes.get_mut();
        CLONE_ATTEMPTS.with(|attempts| attempts.set(attempts.get() + probes));
    }
}

struct CopyCtx<'a> {
    session: &'a CopySession,
    sync: SyncMode,
}

enum CloneOutcome {
    Cloned,
    Unsupported,
}

fn clone_errno_unsupported(err: &std::io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EOPNOTSUPP)
            | Some(libc::EXDEV)
            | Some(libc::EINVAL)
            | Some(libc::ENOTTY)
            | Some(libc::EISDIR)
            | Some(libc::EPERM)
    )
}

/// Try to clone `src` into `target`, consulting (and latching) the pass-wide
/// probe state. Only the probe decision is serialized; the syscall itself
/// runs under the short lock so two workers never probe twice.
fn try_clone(src: &Path, target: &Path, ctx: &CopyCtx<'_>) -> Result<CloneOutcome> {
    #[cfg(target_os = "linux")]
    {
        let mut state = ctx
            .session
            .clone_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *state == CloneState::Unsupported {
            return Ok(CloneOutcome::Unsupported);
        }
        if *state == CloneState::Untried {
            #[cfg(test)]
            ctx.session
                .probes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match clone_file_io(src, target) {
            Ok(()) => {
                *state = CloneState::Supported;
                Ok(CloneOutcome::Cloned)
            }
            Err(err) if clone_errno_unsupported(&err) => {
                *state = CloneState::Unsupported;
                Ok(CloneOutcome::Unsupported)
            }
            Err(err) => Err(err.into()),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (src, target, ctx);
        Ok(CloneOutcome::Unsupported)
    }
}

/// Copy `src` (or its first `limit` bytes) into a fresh `target` in a single
/// open of the source: read, hash and write share one pass. Returns the
/// copied length and CRC32; `fdatasync`s the destination when the pass is in
/// [`SyncMode::PerFile`].
fn stream_copy(src: &Path, target: &Path, limit: Option<u64>, sync: SyncMode) -> Result<(u64, u32)> {
    let mut input = File::open(src)?;
    let mut output = File::create(target)?;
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
        let read = input.read(&mut buffer[..want])?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        output.write_all(&buffer[..read])?;
        len += read as u64;
    }
    if sync == SyncMode::PerFile {
        output.sync_data()?;
    }
    Ok((len, hasher.finalize()))
}

/// Hash a source file first (no destination write), used by the incremental
/// path and by the clone path where the CRC still has to come from the bytes.
fn hash_only(src: &Path, limit: Option<u64>) -> Result<(u64, u32)> {
    file_checksum_prefix(src, limit)
}

/// Copy one task into `dest`. Returns the manifest row and whether the file
/// was hard-linked from the base snapshot.
fn copy_one(
    task: &CopyTask,
    dest: &Path,
    version: u64,
    base: Option<(&Path, &std::collections::HashMap<&str, &SnapshotFile>)>,
    ctx: &CopyCtx<'_>,
) -> Result<(SnapshotFile, bool)> {
    let target = dest.join(&task.rel);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Incremental pass (a verified base exists): hash the source first, then
    // claim the base hard link when all four fields agree, else stream it
    // into place. Only changed files are read twice, and they are read while
    // the snapshot gate still holds the tree stable.
    if let Some((base_dir, index)) = base {
        let (len, crc32) = hash_only(&task.src, task.limit)?;
        let mut reused = false;
        if let Some(row) = index.get(task.rel.as_str()) {
            if row.version == version && row.len == len && row.crc32 == crc32 {
                if let Ok(from) = checked_path(base_dir, &task.rel) {
                    if from.is_file() && std::fs::hard_link(&from, &target).is_ok() {
                        reused = true;
                    }
                }
            }
        }
        if !reused {
            stream_copy(&task.src, &target, task.limit, ctx.sync)?;
        }
        return Ok((
            SnapshotFile {
                path: task.rel.clone(),
                version,
                len,
                crc32,
            },
            reused,
        ));
    }

    // Whole-file non-incremental copy: clone when the volume supports it
    // (CRC still comes from reading the source once), otherwise a single
    // stream pass over the source.
    if task.limit.is_none() {
        if let CloneOutcome::Cloned = try_clone(&task.src, &target, ctx)? {
            let (len, crc32) = hash_only(&task.src, None)?;
            return Ok((
                SnapshotFile {
                    path: task.rel.clone(),
                    version,
                    len,
                    crc32,
                },
                false,
            ));
        }
    }
    let (len, crc32) = stream_copy(&task.src, &target, task.limit, ctx.sync)?;
    Ok((
        SnapshotFile {
            path: task.rel.clone(),
            version,
            len,
            crc32,
        },
        false,
    ))
}

/// Result of executing one copy plan.
pub(crate) struct CopyOutcome {
    pub(crate) files: Vec<SnapshotFile>,
    pub(crate) reused: usize,
}

/// Copy every file in `plan` into `dest` (in parallel for multi-file plans),
/// create the planned directories, then make the tree durable under `sync`.
#[cfg(test)]
pub(crate) fn execute_copy(
    plan: &CopyPlan,
    dest: &Path,
    version: u64,
    base: Option<(&Path, &SnapshotInfo)>,
    sync: SyncMode,
) -> Result<CopyOutcome> {
    execute_copy_in(&CopySession::new(), plan, dest, version, base, sync)
}

/// Like [`execute_copy`], but shares the pass-wide clone probe state in
/// `session` across sub-plans.
pub(crate) fn execute_copy_in(
    session: &CopySession,
    plan: &CopyPlan,
    dest: &Path,
    version: u64,
    base: Option<(&Path, &SnapshotInfo)>,
    sync: SyncMode,
) -> Result<CopyOutcome> {
    let index: Option<std::collections::HashMap<&str, &SnapshotFile>> = base.map(|(_, info)| {
        info.files
            .iter()
            .map(|row| (row.path.as_str(), row))
            .collect()
    });
    let base_ctx = base.map(|(dir, _)| (dir, index.as_ref().unwrap()));

    for dir in &plan.dirs {
        std::fs::create_dir_all(dest.join(dir))?;
    }
    if let Some(first) = plan.tasks.first() {
        if let Some(parent) = dest.join(&first.rel).parent() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let ctx = CopyCtx { session, sync };

    let results: Vec<Result<(SnapshotFile, bool)>> = if plan.tasks.len() <= 1 {
        plan.tasks
            .iter()
            .map(|task| copy_one(task, dest, version, base_ctx, &ctx))
            .collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(plan.tasks.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<(SnapshotFile, bool)>)>();
        let mut slots: Vec<Option<Result<(SnapshotFile, bool)>>> =
            (0..plan.tasks.len()).map(|_| None).collect();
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
                    if idx >= plan.tasks.len() {
                        break;
                    }
                    let result = {
                        let task = &plan.tasks[idx];
                        let parent_ok = match dest.join(&task.rel).parent() {
                            Some(parent) => std::fs::create_dir_all(parent),
                            None => Ok(()),
                        };
                        match parent_ok {
                            Ok(()) => copy_one(task, dest, version, base_ctx, ctx),
                            Err(e) => Err(e.into()),
                        }
                    };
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
            .map(|slot| slot.unwrap_or_else(|| Err(VectorSearchError::Io(std::io::Error::other("copy worker stopped before this file")))))
            .collect()
    };

    let mut files = Vec::with_capacity(results.len());
    let mut reused = 0usize;
    let mut first_err: Option<VectorSearchError> = None;
    for result in results {
        match result {
            Ok((row, was_reused)) => {
                if was_reused {
                    reused += 1;
                }
                files.push(row);
            }
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    // Manifest determinism: rows sorted by path (verify does not depend on
    // order, but two snapshots of the same tree produce identical manifests).
    files.sort_by(|a, b| a.path.cmp(&b.path));

    sync_tree(dest, &plan.dirs, sync)?;
    Ok(CopyOutcome { files, reused })
}

/// Make the copied tree durable. `Syncfs` issues one `syncfs(2)` against the
/// destination; `PerFile` fsyncs each created directory bottom-up (files
/// were `fdatasync`ed inside their worker).
pub(crate) fn sync_tree_public(dest: &Path, dirs: &[String], sync: SyncMode) -> Result<()> {
    sync_tree(dest, dirs, sync)
}

fn sync_tree(dest: &Path, dirs: &[String], sync: SyncMode) -> Result<()> {
    match sync {
        SyncMode::Syncfs => {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                let dir = File::open(dest)?;
                let rc = unsafe { libc::syncfs(dir.as_raw_fd()) };
                if rc != 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
                return Ok(());
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = dest;
                let _ = dirs;
                return Ok(());
            }
        }
        SyncMode::PerFile => {
            let mut all: Vec<String> = dirs.to_vec();
            all.push(String::new());
            // Deepest first, then the root.
            all.sort_by(|a, b| b.matches('/').count().cmp(&a.matches('/').count()));
            all.dedup();
            for rel in all {
                let path = if rel.is_empty() { dest.to_path_buf() } else { dest.join(&rel) };
                File::open(&path)?.sync_all()?;
            }
            Ok(())
        }
    }
}

/// Copy the first `limit` bytes of `src` into a new file at `target`.
///
/// Copy a whole file into a fresh destination, preferring a copy-on-write
/// clone: a reflink shares the source's extents instead of reading them, and
/// `std::fs::copy` covers filesystems that cannot clone. Used by
/// [`restore_snapshot`]; the snapshot copy path uses the single-pass
/// engine above instead.
fn copy_snapshot_bytes(src: &Path, target: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    if clone_file_io(src, target).is_ok() {
        return Ok(());
    }
    std::fs::copy(src, target)?;
    Ok(())
}

/// Ask the filesystem to clone `src` into `target` (`FICLONE`). On failure
/// the partially created destination is removed and the raw errno is
/// returned so the caller can tell "unsupported volume" from a real error.
#[cfg(target_os = "linux")]
fn clone_file_io(src: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;

    // `FICLONE` from <linux/fs.h>: `_IOW(0x94, 9, int)`.
    const FICLONE: libc::c_ulong = 0x4004_9409;
    let source = std::fs::File::open(src)?;
    let dest = std::fs::File::create(target)?;
    let rc = unsafe { libc::ioctl(dest.as_raw_fd(), FICLONE, source.as_raw_fd()) };
    if rc == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    drop(dest);
    let _ = std::fs::remove_file(target);
    Err(err)
}

#[cfg(test)]
mod sync_tests {
    use super::*;

    fn fixture(files: usize) -> tempfile::TempDir {
        let src = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(src.path().join("sub")).unwrap();
        for i in 0..files {
            std::fs::write(
                src.path().join(format!("sub/f{i}.bin")),
                vec![(i as u8).wrapping_mul(7); 100 + i],
            )
            .unwrap();
        }
        src
    }

    #[test]
    fn sync_modes_produce_identical_manifests() {
        let src = fixture(20);
        let mut modes = vec![SyncMode::PerFile];
        if cfg!(target_os = "linux") {
            modes.push(SyncMode::Syncfs);
        }
        let mut manifests = Vec::new();
        for (k, mode) in modes.iter().enumerate() {
            let dest = tempfile::tempdir().unwrap();
            let root = dest.path().join(format!("snap{k}"));
            std::fs::create_dir_all(&root).unwrap();
            let plan = plan_tree(&src.path().join("sub"), "sub", None).unwrap();
            assert_eq!(plan.tasks.len(), 20);
            let out = execute_copy(&plan, &root, 7, None, *mode).unwrap();
            assert_eq!(out.files.len(), 20);
            manifests.push(
                out.files
                    .iter()
                    .map(|f| (f.path.clone(), f.version, f.len, f.crc32))
                    .collect::<Vec<_>>(),
            );
            // Every file is on disk with the recorded length.
            for row in &out.files {
                assert_eq!(std::fs::metadata(root.join(&row.path)).unwrap().len(), row.len);
            }
        }
        assert_eq!(manifests[0], *manifests.last().unwrap());
        // Sorted by path.
        let mut sorted = manifests[0].clone();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(manifests[0], sorted);
    }

    #[test]
    fn clone_probe_is_latched_once_for_a_multi_file_plan() {
        reset_clone_attempts();
        let src = fixture(12);
        let dest = tempfile::tempdir().unwrap();
        let root = dest.path().join("snap");
        std::fs::create_dir_all(&root).unwrap();
        let plan = plan_tree(&src.path().join("sub"), "sub", None).unwrap();
        let out = execute_copy(&plan, &root, 1, None, SyncMode::PerFile).unwrap();
        assert_eq!(out.files.len(), 12);
        assert!(
            clone_attempts() <= 1,
            "clone probe must be latched after the first attempt, got {}",
            clone_attempts()
        );
    }

    #[test]
    fn incremental_plan_reuses_and_rewrites() {
        let src = fixture(4);
        let base = tempfile::tempdir().unwrap();
        let base_root = base.path().join("base");
        std::fs::create_dir_all(&base_root).unwrap();
        let plan = plan_tree(&src.path().join("sub"), "sub", None).unwrap();
        let first = execute_copy(&plan, &base_root, 3, None, SyncMode::PerFile).unwrap();
        assert_eq!(first.reused, 0);
        let info = SnapshotInfo {
            version: SNAPSHOT_FORMAT_VERSION,
            generation: 3,
            lsn: 0,
            reused_files: 0,
            files: first.files.clone(),
        };
        // Change one file, then copy incrementally: only that file is copied.
        std::fs::write(src.path().join("sub/f2.bin"), vec![9u8; 555]).unwrap();
        let dest = tempfile::tempdir().unwrap();
        let dest_root = dest.path().join("inc");
        std::fs::create_dir_all(&dest_root).unwrap();
        let second = execute_copy(&plan, &dest_root, 3, Some((base_root.as_path(), &info)), SyncMode::PerFile).unwrap();
        assert_eq!(second.reused, 3, "unchanged files are linked");
        let changed = second.files.iter().find(|f| f.path == "sub/f2.bin").unwrap();
        assert_eq!(changed.len, 555);
    }
}
