//! Filesystem layout helpers for the kind store.

use super::*;


pub(super) fn arena_root(gen_dir: &Path) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, KIND_SPACE, 0)
        .parent()
        .expect("segment dir has a parent")
        .join("arena")
}
