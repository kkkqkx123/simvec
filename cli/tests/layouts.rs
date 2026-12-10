//! Dense, sparse, multi and named layouts end to end.
//!
//! These tests exist because the CLI can create all four layouts from JSON but
//! the vector spelling is where users get it wrong: dense arrays, sparse
//! posting lists and multi sub-vectors must all be accepted, including through
//! the one-shot `search_vector` path.

mod common;

use common::{create_dense, simvec};
use tempfile::tempdir;

#[test]
fn sparse_collection_accepts_compact_and_typed_forms() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(
        root,
        r#"create sp '{"vector_size":1,"distance":"Dot","index":"Flat","kind":"Sparse"}'"#,
    )
    .ok()
    .out_has("{\"created\":\"sp\"}");

    // The `vector` shortcut now carries a sparse payload directly.
    simvec(
        root,
        r#"upsert sp '[{"id":"a","vector":{"Sparse":{"indices":[1,5],"values":[1.0,0.5]}}},
                       {"id":"b","vector":{"Sparse":[[3,2.0]]}}]'"#,
    )
    .ok()
    .out_has("{\"upserted\":2}");

    // Both the typed and the compact query forms resolve to the same space.
    simvec(
        root,
        r#"search_vector sp '{"Sparse":{"indices":[1],"values":[1.0]}}' --limit 2"#,
    )
    .ok()
    .out_has("\"id\":\"a\"");

    simvec(root, r#"search_vector sp '{"Sparse":[[1,1.0]]}'"#)
        .ok()
        .out_has("\"id\":\"a\"");
}

#[test]
fn multi_collection_infers_the_sub_vector_length() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(
        root,
        r#"create mv '{"vector_size":2,"distance":"Cosine","index":"Flat","kind":"Multi",
                       "multi_config":{"max_vectors_per_point":3}}'"#,
    )
    .ok();

    // Nested arrays are the natural spelling; `dim` is inferred, not typed.
    simvec(
        root,
        r#"upsert mv '[{"id":"a","vector":[[1,0],[0,1]]},
                       {"id":"b","vector":{"Multi":{"flat":[0,1,1,0],"dim":2}}}]'"#,
    )
    .ok()
    .out_has("{\"upserted\":2}");

    simvec(root, r#"search_vector mv '{"Multi":[[1,0]]}'"#)
        .ok()
        .out_has("\"id\":\"a\"");
    simvec(root, "count mv").ok().out_has("2");
}

#[test]
fn named_collection_fuses_spaces_and_lists_them() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    simvec(
        root,
        r#"create multi '{"vector_size":4,"distance":"Cosine","index":"Flat",
            "vectors":{"img":{"kind":"Dense","vector_size":4,"distance":"Cosine"},
            "txt":{"kind":"Sparse","distance":"Dot"}}}'"#,
    )
    .ok();

    simvec(
        root,
        r#"upsert multi '[{"id":"a","vectors":{"img":{"Dense":[1,0,0,0]},
              "txt":{"Sparse":{"indices":[1,2],"values":[0.5,0.5]}}}},
              {"id":"b","vectors":{"img":{"Dense":[0,1,0,0]},
              "txt":{"Sparse":{"indices":[3],"values":[1.0]}}}}]'"#,
    )
    .ok()
    .out_has("{\"upserted\":2}");

    // One-shot query against a single named space.
    simvec(
        root,
        "search_vector multi '[1,0,0,0]' --space img --limit 1",
    )
    .ok()
    .out_has("\"id\":\"a\"");

    // Fused query across both spaces through the full JSON form.
    simvec(
        root,
        r#"search multi '{"vectors":[{"space":"img","data":{"Dense":[1,0,0,0]}},
              {"space":"txt","data":{"Sparse":{"indices":[1],"values":[1.0]}}}],
              "limit":5,"fusion":{"Rrf":{"k":2,"weights":[]}}}'"#,
    )
    .ok()
    .out_has("\"id\":\"a\"");

    // `spaces` reports both spaces with their kind and live counts.
    simvec(root, "spaces multi")
        .ok()
        .out_has("\"space\":\"img\"")
        .out_has("\"space\":\"txt\"")
        .out_has("\"kind\":\"sparse\"")
        .out_has("\"live_count\":2");
}

#[test]
fn dense_point_keeps_the_vector_shortcut() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    create_dense(root, "docs", 2);

    simvec(
        root,
        r#"upsert docs '[{"id":"a","vector":[1,0]},{"id":"b","vector":{"Dense":[0,1]}}]'"#,
    )
    .ok();

    // Both spellings land in the default space.
    simvec(root, "get docs a")
        .ok()
        .out_has("\"Dense\":[1.0,0.0]");
    simvec(root, "get docs b")
        .ok()
        .out_has("\"Dense\":[0.0,1.0]");
}
