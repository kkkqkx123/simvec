//! 存储占用探针：空集合与写入后的文件大小。
//!
//! 用法：`cargo run --release --example storage_size_probe`
//! 默认在系统临时目录下建四个集合（dim=128/768/1536），分别打印
//! create 后与写入+checkpoint 后的文件树与总量。
//! 每行同时打印 apparent（metadata.len）与实占（块数折算），
//! 稀疏预分配的 `wal/log.bin` 与 `vectors.bin` 两列差异即为空洞。

use std::path::{Path, PathBuf};

use simvec::storage::{CollectionStore, WalPoint, WalRecord};
use simvec::types::{CollectionConfig, DistanceMetric, VectorPoint};

fn point(id: u64, dim: usize) -> VectorPoint {
    VectorPoint::new(
        id.to_string(),
        (0..dim)
            .map(|i| ((id as usize * 31 + i) % 100) as f32 / 100.0)
            .collect(),
    )
}

#[cfg(unix)]
fn real_bytes(md: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    md.blocks() * 512
}

#[cfg(not(unix))]
fn real_bytes(md: &std::fs::Metadata) -> u64 {
    md.len()
}

fn collect_files(path: &Path, out: &mut Vec<(PathBuf, u64, u64)>) {
    let Ok(md) = std::fs::metadata(path) else {
        return;
    };
    if md.is_file() {
        out.push((path.to_path_buf(), md.len(), real_bytes(&md)));
    } else if md.is_dir() {
        if let Ok(rd) = std::fs::read_dir(path) {
            for e in rd.flatten() {
                collect_files(&e.path(), out);
            }
        }
    }
}

fn report(root: &Path, title: &str, base: &Path) {
    let mut files = Vec::new();
    collect_files(root, &mut files);
    files.sort();
    let apparent: u64 = files.iter().map(|(_, n, _)| n).sum();
    let real: u64 = files.iter().map(|(_, _, n)| n).sum();
    println!("--- {title} ---");
    for (p, len, blocks) in &files {
        let rel = p.strip_prefix(base).unwrap_or(p);
        println!("{len:>12} {blocks:>12}  {}", rel.display());
    }
    println!("{apparent:>12} {real:>12}  TOTAL(apparent real)");
}

fn probe(base: &Path, dim: usize, n: usize) {
    let dir = base.join(format!("dim{dim}"));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = CollectionConfig::new(dim, DistanceMetric::Cosine);
    let store = CollectionStore::create(&dir, "c", &cfg).expect("create");
    report(&dir, &format!("dim={dim} n=0 after create"), base);
    if n > 0 {
        let ops: Vec<WalRecord> = (0..n as u64)
            .map(|id| WalRecord::Upsert {
                point: WalPoint::from_point(&point(id, dim)).unwrap(),
            })
            .collect();
        store.apply_ops(&ops).expect("upsert");
        store.checkpoint().expect("checkpoint");
        report(
            &dir,
            &format!("dim={dim} n={n} after upsert+checkpoint"),
            base,
        );
    }
    println!(
        "theory f32 payload dim={dim} n={n}: {} bytes",
        dim as u64 * 4 * n as u64
    );
    println!();
}

fn main() {
    let base = std::env::temp_dir().join(format!("simvec-size-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&base);
    println!("base={}", base.display());
    println!("columns: apparent real  path");
    probe(&base.join("empty128"), 128, 0);
    probe(&base.join("n1k-128"), 128, 1000);
    probe(&base.join("n1k-768"), 768, 1000);
    probe(&base.join("n200-1536"), 1536, 200);
}
