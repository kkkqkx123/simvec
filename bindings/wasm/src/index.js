import init, { WasmEngine } from "../pkg/simvec.js";
import { InvalidConfigError, MisuseError, raiseForWasm } from "./errors.js";

let started = null;

async function ensureReady() {
  if (!started) {
    started = init();
  }
  await started;
}

function encodeJson(value) {
  if (value === undefined || value === null) {
    return null;
  }
  return JSON.stringify(value);
}

function toArray(vector) {
  if (vector instanceof Float32Array) {
    return Array.from(vector);
  }
  return Array.from(vector, (v) => Number(v));
}

function callWasm(fn) {
  try {
    return fn();
  } catch (error) {
    raiseForWasm(error);
  }
}

function parseWasmJson(fn) {
  const text = callWasm(fn);
  return JSON.parse(text);
}

export class Engine {
  static async create() {
    await ensureReady();
    return new Engine();
  }

  constructor() {
    this._handle = new WasmEngine();
    this._closed = false;
  }

  get closed() {
    return this._closed;
  }

  _requireOpen() {
    if (this._closed || this._handle === null || this._handle === undefined) {
      throw new MisuseError("[simvec:20] engine is closed", 20);
    }
    return this._handle;
  }

  close() {
    if (this._closed || this._handle === null || this._handle === undefined) {
      return;
    }
    if (typeof this._handle.free === "function") {
      this._handle.free();
    }
    this._handle = null;
    this._closed = true;
  }

  [Symbol.dispose]() {
    this.close();
  }

  health() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.health());
  }

  engineInfo() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.engine_info());
  }

  createCollection(name, config = null) {
    const handle = this._requireOpen();
    callWasm(() => handle.create_collection(String(name), encodeJson(config)));
  }

  deleteCollection(name) {
    const handle = this._requireOpen();
    callWasm(() => handle.delete_collection(String(name)));
  }

  collectionExists(name) {
    const handle = this._requireOpen();
    return callWasm(() => handle.collection_exists(String(name)));
  }

  listCollections() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.list_collections());
  }

  collectionInfo(name) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.collection_info(String(name)));
  }

  collectionConfig(name) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.collection_config(String(name)));
  }

  upsert(collection, id, vector, payload = null) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.upsert(String(collection), String(id), toArray(vector), encodeJson(payload)),
    );
  }

  upsertBatch(collection, points) {
    const handle = this._requireOpen();
    callWasm(() => handle.upsert_batch(String(collection), JSON.stringify(points)));
  }

  upsertBatchRaw(collection, ids, vectors, dim) {
    const handle = this._requireOpen();
    const idList = Array.from(ids, (id) => String(id));
    const flat = toArray(vectors);
    const width = Number(dim);
    if (!Number.isInteger(width) || width <= 0) {
      throw new MisuseError("[simvec:20] dim must be a positive integer", 20);
    }
    if (flat.length !== idList.length * width) {
      throw new MisuseError("[simvec:20] vector buffer length does not match ids * dim", 20);
    }
    const points = idList.map((id, index) => ({
      id,
      vector: flat.slice(index * width, (index + 1) * width),
    }));
    callWasm(() => handle.upsert_batch(String(collection), JSON.stringify(points)));
  }

  /** Replace selected named spaces of an existing point. */
  updateNamedVectors(collection, id, vectors) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.update_named_vectors(String(collection), String(id), JSON.stringify(vectors)),
    );
  }

  delete(collection, id) {
    const handle = this._requireOpen();
    callWasm(() => handle.delete(String(collection), String(id)));
  }

  deleteBatch(collection, ids) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.delete_batch(String(collection), JSON.stringify(Array.from(ids, (id) => String(id)))),
    );
  }

  deleteByFilter(collection, filter) {
    const handle = this._requireOpen();
    return callWasm(() => handle.delete_by_filter(String(collection), JSON.stringify(filter)));
  }

  applyTxn(ops) {
    const handle = this._requireOpen();
    callWasm(() => handle.apply_txn(JSON.stringify(ops)));
  }

  setPayload(collection, id, payload) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.set_payload(String(collection), String(id), JSON.stringify(payload)),
    );
  }

  mergePayload(collection, id, fields) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.merge_payload(String(collection), String(id), JSON.stringify(fields)),
    );
  }

  setPayloadField(collection, id, key, value) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.set_payload_field(
        String(collection),
        String(id),
        String(key),
        JSON.stringify(value),
      ),
    );
  }

  deletePayloadKeys(collection, id, keys) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.delete_payload_keys(
        String(collection),
        String(id),
        JSON.stringify(Array.from(keys)),
      ),
    );
  }

  createPayloadIndex(collection, field, schema) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.create_payload_index(String(collection), String(field), String(schema)),
    );
  }

  deletePayloadIndex(collection, field) {
    const handle = this._requireOpen();
    return callWasm(() => handle.delete_payload_index(String(collection), String(field)));
  }

  listPayloadIndexes(collection) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.list_payload_indexes(String(collection)));
  }

  search(collection, query) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.search(String(collection), JSON.stringify(query)));
  }

  searchNamed(collection, space, data, limit, options = {}) {
    return this.search(collection, {
      vectors: [{ space, data }],
      limit,
      ...options,
    });
  }

  searchSparse(collection, indices, values, limit, options = {}) {
    return this.search(collection, {
      vectors: [{ space: "", data: { Sparse: { indices, values } } }],
      limit,
      ...options,
    });
  }

  searchVector(
    collection,
    vector,
    limit,
    filter = null,
    scoreThreshold = -1,
    withPayload = true,
    withVector = false,
  ) {
    const query = { vector: toArray(vector), limit: Number(limit) };
    if (filter !== null && filter !== undefined) {
      query.filter = filter;
    }
    if (Number(scoreThreshold) >= 0) {
      query.score_threshold = Number(scoreThreshold);
    }
    query.with_payload = Boolean(withPayload);
    query.with_vector = Boolean(withVector);
    return this.search(collection, query);
  }

  searchVectorEx(collection, vector, options = {}) {
    const {
      limit = 10,
      offset = 0,
      hasScoreThreshold = false,
      scoreThreshold = 0,
      maxResults = 0,
      withPayload = true,
      withVector = false,
      filter = null,
    } = options;
    const query = {
      vector: toArray(vector),
      limit: Number(limit),
      with_payload: Boolean(withPayload),
      with_vector: Boolean(withVector),
    };
    if (Number(offset) > 0) {
      query.offset = Number(offset);
    }
    if (filter !== null && filter !== undefined) {
      query.filter = filter;
    }
    if (hasScoreThreshold) {
      query.score_threshold = Number(scoreThreshold);
    }
    if (Number(maxResults) > 0) {
      query.search_mode = hasScoreThreshold
        ? { Range: { radius: Number(scoreThreshold), max_results: Number(maxResults) } }
        : { TopK: Number(maxResults) };
    }
    return this.search(collection, query);
  }

  /** In-memory packed-shape search compatibility. Emits the same envelope as
   *  the native packed channel without manufacturing a binary buffer. */
  searchVectorPackedEx(collection, vector, options = {}) {
    return this.searchVectorPacked(collection, vector, options);
  }

  searchVectorPacked(collection, vector, options = {}) {
    const {
      limit = 10,
      offset = 0,
      hasScoreThreshold = false,
      scoreThreshold = 0,
      maxResults = 0,
      withVector = false,
      filter = null,
    } = options;
    const hits = this.searchVectorEx(collection, vector, {
      limit,
      offset,
      hasScoreThreshold,
      scoreThreshold,
      maxResults,
      withPayload: false,
      withVector: Boolean(withVector),
      filter,
    });
    const ids = hits.map((hit) => String(hit.id));
    const scores = hits.map((hit) => Number(hit.score));
    if (!withVector) {
      return { ids, scores, vectors: null, dim: 0 };
    }
    const rows = hits.map((hit) => (hit.vector === undefined ? null : hit.vector));
    const first = rows.find((row) => Array.isArray(row));
    return { ids, scores, vectors: rows, dim: first ? first.length : 0 };
  }

  get(collection, id) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.get(String(collection), String(id)));
  }

  count(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.count(String(collection)));
  }

  countByFilter(collection, filter) {
    const handle = this._requireOpen();
    return callWasm(() => handle.count_by_filter(String(collection), JSON.stringify(filter)));
  }

  scroll(collection, limit, offset = null, withPayload = true, withVector = false) {
    const handle = this._requireOpen();
    return parseWasmJson(() =>
      handle.scroll(
        String(collection),
        Number(limit),
        offset === null || offset === undefined ? null : String(offset),
        Boolean(withPayload),
        Boolean(withVector),
      ),
    );
  }

  scrollByFilter(collection, filter, limit, offset = null, withPayload = true, withVector = false) {
    const handle = this._requireOpen();
    return parseWasmJson(() =>
      handle.scroll_by_filter(
        String(collection),
        JSON.stringify(filter),
        Number(limit),
        offset === null || offset === undefined ? null : String(offset),
        Boolean(withPayload),
        Boolean(withVector),
      ),
    );
  }

  buildIndex(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.build_index(String(collection)));
  }

  buildQuantization(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.build_quantization(String(collection)));
  }

  hasIndex(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.has_index(String(collection)));
  }

  hasQuantization(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.has_quantization(String(collection)));
  }

  dropIndex(collection) {
    const handle = this._requireOpen();
    callWasm(() => handle.drop_index(String(collection)));
  }

  dropPublishedIndex(collection) {
    const handle = this._requireOpen();
    callWasm(() => handle.drop_published_index(String(collection)));
  }

  compact(collection) {
    const handle = this._requireOpen();
    return callWasm(() => handle.compact(String(collection)));
  }

  drainPending(collection) {
    const handle = this._requireOpen();
    callWasm(() => handle.drain_pending(String(collection)));
  }

  /** No-op in memory form; still validates that the collection exists. */
  setBulkLoading(collection, enabled) {
    const handle = this._requireOpen();
    callWasm(() => handle.set_bulk_loading(String(collection), Boolean(enabled)));
  }

  collectionMetrics(collection) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.collection_metrics(String(collection)));
  }

  /** Engine-level process gauges. Memory form: page faults and disk are null. */
  processMetrics() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.process_metrics());
  }

  /** Render one collection's metrics as OpenMetrics text. */
  collectionMetricsOpenMetrics(collection) {
    const handle = this._requireOpen();
    return callWasm(() =>
      handle.collection_metrics_openmetrics(String(collection)));
  }

  /** Render engine-level process metrics as OpenMetrics text. OS fields are
   *  absent in the memory form. */
  processMetricsOpenMetrics() {
    const handle = this._requireOpen();
    return callWasm(() => handle.process_metrics_openmetrics());
  }

  /** Zero a collection's operational metrics and restart its window. */
  resetMetrics(collection) {
    const handle = this._requireOpen();
    callWasm(() => handle.reset_metrics(String(collection)));
  }

  /** Run one query and return its execution stats (always an exact scan
   *  in memory form). */
  searchStats(collection, query) {
    const handle = this._requireOpen();
    const text = typeof query === "string" ? query : JSON.stringify(query);
    return parseWasmJson(() => handle.search_stats(String(collection), text));
  }

  runMaintenanceSweep() {
    const handle = this._requireOpen();
    callWasm(() => handle.run_maintenance_sweep());
  }

  maintenanceStatus(collection) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.maintenance_status(String(collection)));
  }

  /** Online index/quantization tuning is not supported by the memory form. */
  updateIndexAndQuantization(collection, config) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.update_index_and_quantization(String(collection), JSON.stringify(config)),
    );
  }

  promoteTempCollection(live, temp, backupSuffix) {
    const handle = this._requireOpen();
    callWasm(() =>
      handle.promote_temp_collection(String(live), String(temp), String(backupSuffix)),
    );
  }

  restorePromoteBackup(live) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.restore_promote_backup(String(live)));
  }

  listTempCollections() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.list_temp_collections());
  }

  listOldBackups(live) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.list_old_backups(String(live)));
  }

  setDefaultHnswConfig() {
    this._requireOpen();
    throw new InvalidConfigError(
      "[simvec:16] engine default configs are not supported by the in-memory engine",
      16,
    );
  }

  getDefaultHnswConfig() {
    this._requireOpen();
    return null;
  }

  setDefaultIvfConfig() {
    this._requireOpen();
    throw new InvalidConfigError(
      "[simvec:16] engine default configs are not supported by the in-memory engine",
      16,
    );
  }

  getDefaultIvfConfig() {
    this._requireOpen();
    return null;
  }

  setDefaultQuantizationConfig() {
    this._requireOpen();
    throw new InvalidConfigError(
      "[simvec:16] engine default configs are not supported by the in-memory engine",
      16,
    );
  }

  getDefaultQuantizationConfig() {
    this._requireOpen();
    return null;
  }

  exportSnapshot() {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.export_snapshot());
  }

  importSnapshot(snapshot) {
    const handle = this._requireOpen();
    const text = typeof snapshot === "string" ? snapshot : JSON.stringify(snapshot);
    callWasm(() => handle.import_snapshot(text));
  }

  revision() {
    const handle = this._requireOpen();
    return callWasm(() => handle.revision());
  }

  exportCollection(name) {
    const handle = this._requireOpen();
    return parseWasmJson(() => handle.export_collection(String(name)));
  }

  importCollection(snapshot) {
    const handle = this._requireOpen();
    const text = typeof snapshot === "string" ? snapshot : JSON.stringify(snapshot);
    callWasm(() => handle.import_collection(text));
  }
}
