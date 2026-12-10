//! Split out of the kind-store lifecycle: layout and space metadata.

use super::*;

pub(super) fn arena_root(gen_dir: &Path) -> PathBuf {
    spaces_meta::segment_dir(gen_dir, KIND_SPACE, 0)
        .parent()
        .expect("segment dir has a parent")
        .join("arena")
}
