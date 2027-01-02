import { test } from "node:test";
import assert from "node:assert/strict";

test("wasm binding requires a wasm-pack build", async () => {
  let Engine = null;
  try {
    ({ Engine } = await import("../src/index.js"));
  } catch (error) {
    assert.match(
      String(error),
      /pkg\/simvec/,
      "missing pkg should mention the wasm-pack output directory",
    );
    return;
  }
  const engine = await Engine.create();
  engine.createCollection("docs", { vector_size: 2, distance: "Dot" });
  engine.upsert("docs", "a", [1, 0], { color: "red" });
  engine.upsertBatch("docs", [{ id: "b", vector: [0, 1], payload: { color: "blue" } }]);
  engine.upsertBatchRaw("docs", ["a"], [1, 0], 2);
  assert.equal(engine.count("docs"), 2);
  assert.equal(engine.collectionConfig("docs").vector_size, 2);
  assert.equal(engine.health().is_healthy, true);
  assert.deepEqual(engine.engineInfo().supported_kinds, ["Dense", "Sparse", "Multi"]);
  assert.equal(engine.engineInfo().supports_named_spaces, true);

  const results = engine.search("docs", { vector: [1, 0], limit: 10 });
  assert.equal(results[0].id, "a");
  const shortcut = engine.searchVector("docs", [1, 0], 10);
  assert.equal(shortcut[0].id, "a");
  const ex = engine.searchVectorEx("docs", [1, 0], { limit: 10, maxResults: 1 });
  assert.equal(ex.length, 1);
  const packed = engine.searchVectorPacked("docs", [1, 0], { limit: 10, withVector: true });
  assert.equal(packed.ids[0], "a");
  assert.equal(packed.dim, 2);
  engine.setBulkLoading("docs", true);

  engine.mergePayload("docs", "a", { size: "large" });
  engine.setPayloadField("docs", "b", "size", "small");
  assert.equal(engine.get("docs", "a").payload.size, "large");

  engine.createPayloadIndex("docs", "color", "keyword");
  assert.equal(engine.deletePayloadIndex("docs", "color"), true);

  const page = engine.scroll("docs", 1);
  assert.equal(page.points.length, 1);
  assert.ok(page.next_offset);

  assert.equal(engine.deleteByFilter("docs", { must: [] }), 0);
  engine.deleteBatch("docs", ["b"]);
  assert.equal(engine.count("docs"), 1);

  engine.applyTxn([{ op: "upsert", collection: "docs", point: { id: "c", vector: [1, 0] } }]);
  assert.equal(engine.count("docs"), 2);

  assert.equal(engine.buildIndex("docs"), false);
  assert.equal(engine.hasIndex("docs"), false);
  assert.equal(engine.buildQuantization("docs"), false);
  assert.equal(engine.hasQuantization("docs"), false);
  assert.equal(engine.compact("docs"), 2);
  engine.drainPending("docs");
  engine.runMaintenanceSweep();
  assert.ok(engine.collectionMetrics("docs"));
  assert.match(engine.collectionMetricsOpenMetrics("docs"), /# EOF/);
  assert.match(engine.processMetricsOpenMetrics(), /# EOF/);
  assert.ok(engine.processMetrics());
  assert.ok(engine.searchStats("docs", { vector: [1, 0, 0, 0], limit: 2 }));
  engine.resetMetrics("docs");

  const snapshot = engine.exportSnapshot();
  const restored = await Engine.create();
  restored.importSnapshot(snapshot);
  assert.equal(restored.count("docs"), 2);

  const before = engine.revision();
  engine.upsert("docs", "rev-check", [1, 0]);
  assert.ok(engine.revision() > before);
  const entry = engine.exportCollection("docs");
  assert.equal(entry.name, "docs");
  const shard = await Engine.create();
  shard.createCollection("docs", { vector_size: 2, distance: "Dot" });
  shard.importCollection(entry);
  assert.equal(shard.count("docs"), engine.count("docs"));
  shard.close();

  assert.throws(() => restored.importSnapshot({ version: 999, collections: [] }), /\[simvec:16\]/);
  assert.throws(() => restored.importSnapshot("not json"), /\[simvec:20\]/);
  assert.equal(restored.count("docs"), 2);

  const { saveSnapshotToOpfs, loadSnapshotToOpfs } = await import("../src/persist.js");
  await assert.rejects(saveSnapshotToOpfs(engine), /OPFS/);
  await assert.rejects(loadSnapshotToOpfs(engine), /OPFS/);

  engine.createCollection("named", {
    vector_size: 2,
    distance: "Dot",
    index: "Flat",
    vectors: {
      text: { kind: "Dense", vector_size: 2, distance: "Dot" },
      tags: { kind: "Sparse", distance: "Dot" },
    },
  });
  engine.upsertBatch("named", [{
    id: "n1",
    vectors: {
      text: { Dense: [1, 0] },
      tags: { Sparse: { indices: [1], values: [2] } },
    },
  }]);
  engine.upsertBatch("named", [{
    id: "n2",
    vectors: {
      text: { Dense: [0, 1] },
      tags: { Sparse: { indices: [1], values: [1] } },
    },
  }]);
  assert.equal(engine.searchNamed("named", "text", { Dense: [1, 0] }, 10)[0].id, "n1");
  engine.createCollection("sparse", { kind: "Sparse", distance: "Dot", index: "Flat" });
  engine.upsertBatch("sparse", [{
    id: "s1",
    vectors: { "": { Sparse: { indices: [1, 5], values: [2, 3] } } },
  }]);
  assert.equal(engine.searchSparse("sparse", [1, 5], [1, 1], 10)[0].id, "s1");
  engine.updateNamedVectors("named", "n1", { text: { Dense: [0, 0.5] } });
  assert.equal(
    engine.search("named", {
      vectors: [{ space: "tags", data: { Sparse: { indices: [1], values: [1] } } }],
      limit: 10,
    })[0].id,
    "n1",
  );
  const fused = engine.search("named", {
    vectors: [
      { space: "text", data: { Dense: [1, 0] } },
      { space: "tags", data: { Sparse: { indices: [1], values: [1] } } },
    ],
    limit: 10,
  });
  assert.equal(fused.length, 2);
  assert.ok(engine.maintenanceStatus("named").healthy);
  assert.deepEqual(engine.listTempCollections(), []);
  assert.deepEqual(engine.listOldBackups("named"), []);
  assert.throws(() => engine.promoteTempCollection("named", "tmp", ".old"), /\[simvec:16\]/);
  assert.throws(
    () => engine.updateIndexAndQuantization("named", engine.collectionConfig("named")),
    /\[simvec:16\]/,
  );
  assert.equal(engine.getDefaultHnswConfig(), null);
  assert.throws(() => engine.setDefaultHnswConfig({ m: 8 }), /\[simvec:16\]/);

  engine.createCollection("multi", {
    vector_size: 2,
    distance: "Dot",
    index: "Flat",
    kind: "Multi",
    multi_config: { max_vectors_per_point: 4 },
  });
  engine.upsertBatch("multi", [{
    id: "m1",
    vectors: { "": { Multi: { flat: [1, 0, 0, 1], dim: 2 } } },
  }]);
  assert.equal(
    engine.search("multi", {
      vectors: [{ space: "", data: { Multi: { flat: [1, 0, 0, 1], dim: 2 } } }],
      limit: 10,
    })[0].id,
    "m1",
  );

  assert.throws(() => engine.get("docs", "missing"), /\[simvec:12\]/);
  engine.close();
  engine.close();
  assert.equal(engine.closed, true);
  assert.throws(() => engine.count("docs"), /\[simvec:20\]/);
  restored.close();
  restored.close();
  assert.equal(restored.closed, true);
});
