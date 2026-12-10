"""Dataset registry and download from the Zilliz Aliyun OSS mirror.

Downloads use the same public mirror as VectorDBBench
(`assets.zilliz.com.cn/benchmark/`, anonymous access), kept idempotent by
remote-vs-local file size comparison.
"""

import logging
import pathlib

log = logging.getLogger(__name__)

# Zilliz public benchmark mirror (Aliyun OSS, anonymous). Keys are
# `benchmark/<dataset>/<file>` against bucket "benchmark" — same layout
# VectorDBBench's AliyunOSSReader uses.
OSS_ENDPOINT = "https://assets.zilliz.com.cn"

DATASETS: dict[str, dict] = {
    "cohere_small_100k": dict(
        dim=768, metric="cosine", size=100_000, file_count=1, with_gt=True,
    ),
    "cohere_medium_1m": dict(
        dim=768, metric="cosine", size=1_000_000, file_count=1, with_gt=True,
    ),
    "cohere_large_10m": dict(
        dim=768, metric="cosine", size=10_000_000, file_count=10, with_gt=True,
    ),
    "gist_small_100k": dict(
        dim=960, metric="l2", size=100_000, file_count=1, with_gt=True,
    ),
    "gist_medium_1m": dict(
        dim=960, metric="l2", size=1_000_000, file_count=1, with_gt=True,
    ),
    "openai_small_50k": dict(
        dim=1536, metric="cosine", size=50_000, file_count=1, with_gt=True,
    ),
    # Deterministic synthetic set for low-noise methodology work: 500
    # well-separated clusters x 10 members (dim 1536, cosine), exact GT by
    # construction, recall 1.0 expected at any sane ef. Generated locally,
    # never downloaded. Use it for engine-overhead A/B, repeats and channel
    # calibration -- not for recall-ladder or scale effects, which need the
    # 50k set (too few points here to differentiate ef curves).
    "synth_clusters_5k": dict(
        dim=1536, metric="cosine", size=5_000, file_count=1, with_gt=True,
        synthetic=True,
    ),
    # NOTE: sift_* / glove_* exist on the mirror but publish no
    # neighbors.parquet, so recall cannot be computed for them; they stay
    # unregistered until a ground-truth source appears.
}

TEST_FILE = "test.parquet"
GT_FILE = "neighbors.parquet"


def numerize(size: int) -> str:
    if size >= 1_000_000:
        return f"{size // 1_000_000}m"
    if size >= 1_000:
        return f"{size // 1_000}k"
    return str(size)


def dataset_dir_name(name: str) -> str:
    """Mirror VectorDBBench's `dir_name` so both sides can share one cache."""
    ds = DATASETS[name]
    label = "large" if ds["size"] >= 10_000_000 else "medium" if ds["size"] >= 1_000_000 else "small"
    return f"{name.rsplit('_', 2)[0]}_{label}_{numerize(ds['size'])}".lower()


def dataset_files(name: str) -> list[str]:
    ds = DATASETS[name]
    n = ds["file_count"]
    files = (
        [f"train-{i:02d}-of-{n}.parquet" for i in range(n)]
        if n > 1
        else ["train.parquet"]
    )
    files.append(TEST_FILE)
    if ds["with_gt"]:
        files.append(GT_FILE)
    return files


def generate_synthetic(name: str, local_root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Generate a deterministic synthetic dataset locally (no network).

    `synth_clusters_5k`: 500 clusters x 10 members in 1536-d, cosine.
    Cluster centers are uniform on the sphere; members are the center plus
    small gaussian noise, renormalized. Separation is verified at generation
    time (every member closer to its own center than to any other point),
    so the 10 members are exactly the 10 nearest neighbors of the center
    query and recall@10 is 1.0 for a correct engine.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = DATASETS[name]
    assert ds.get("synthetic"), f"{name} is not a synthetic dataset"
    dim, n_clusters, per_cluster = ds["dim"], 500, 10
    assert ds["size"] == n_clusters * per_cluster
    rng = np.random.default_rng(20261209)
    centers = rng.standard_normal((n_clusters, dim)).astype(np.float64)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    sigma = 0.02
    members = np.empty((n_clusters, per_cluster, dim))
    for c in range(n_clusters):
        pts = centers[c] + rng.standard_normal((per_cluster, dim)) * sigma
        members[c] = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    flat = members.reshape(-1, dim).astype(np.float32)
    # Verify separation: with sigma=0.02 in 1536-d, intra-cluster dots sit
    # at ~0.9998 while inter-center dots sit at 0 +- 0.03. Regenerate with
    # the next seed on violation (deterministic; never triggers in practice).
    dots = flat @ centers.T
    own = dots[np.arange(len(flat)), np.repeat(np.arange(n_clusters), per_cluster)]
    dots[np.arange(len(flat)), np.repeat(np.arange(n_clusters), per_cluster)] = -2.0
    assert bool((own > dots.max(axis=1)).all()), "cluster separation violated"

    dir_name = dataset_dir_name(name)
    ds_root = local_root / dir_name
    ds_root.mkdir(parents=True, exist_ok=True)
    train_ids = list(range(n_clusters * per_cluster))
    pq.write_table(
        pa.table({"id": pa.array(train_ids, type=pa.int64()),
                  "emb": pa.array([v.tolist() for v in flat])}),
        ds_root / "train.parquet",
    )
    n_queries = 100
    pq.write_table(
        pa.table({"emb": pa.array([centers[q].tolist() for q in range(n_queries)])}),
        ds_root / TEST_FILE,
    )
    pq.write_table(
        pa.table({"id": pa.array(list(range(n_queries)), type=pa.int64()),
                  "neighbors_id": pa.array(
                      [list(range(q * per_cluster, (q + 1) * per_cluster))
                       for q in range(n_queries)])}),
        ds_root / GT_FILE,
    )
    log.info("generated synthetic dataset %s at %s", name, ds_root)
    return {f: ds_root / f for f in dataset_files(name)}


def download(name: str, local_root: pathlib.Path) -> dict[str, pathlib.Path]:
    """Download all files of `name` into `local_root/<dir_name>/`, skipping
    files whose local size already matches the remote object.

    Fully offline-friendly: when every file is already present locally,
    no network import happens and nothing is revalidated. Synthetic datasets
    never touch the network: they are generated deterministically instead.
    """
    if DATASETS[name].get("synthetic"):
        dir_name = dataset_dir_name(name)
        ds_root = local_root / dir_name
        files = dataset_files(name)
        if all((ds_root / f).exists() for f in files):
            log.info("all files of %s already present", dir_name)
            return {f: ds_root / f for f in files}
        return generate_synthetic(name, local_root)
    dir_name = dataset_dir_name(name)
    ds_root = local_root / dir_name
    ds_root.mkdir(parents=True, exist_ok=True)

    files = dataset_files(name)
    if all((ds_root / f).exists() for f in files):
        log.info("all files of %s already present", dir_name)
        return {f: ds_root / f for f in files}

    import oss2

    bucket = oss2.Bucket(oss2.AnonymousAuth(), OSS_ENDPOINT, "benchmark")

    todo: list[tuple[str, pathlib.Path]] = []
    for f in files:
        local = ds_root / f
        key = str(pathlib.PurePosixPath("benchmark", dir_name, f))
        if local.exists():
            try:
                meta = bucket.head_object(key)
                if meta.content_length == local.stat().st_size:
                    continue
                log.info("size mismatch on %s, re-downloading", key)
            except oss2.exceptions.NoSuchKey:
                log.warning("remote key %s missing, keeping local copy", key)
                continue
        todo.append((key, local))

    for key, local in todo:
        log.info("downloading %s", key)
        bucket.get_object_to_file(key, local.absolute().as_posix())
    if todo:
        log.info("downloaded %d files for %s", len(todo), dir_name)
    else:
        log.info("all files of %s already present", dir_name)

    return {f: ds_root / f for f in files}
