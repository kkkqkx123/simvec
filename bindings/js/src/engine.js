import { ffi, functions } from "./native.js";
import { MisuseError, SIMVEC_OK, raiseForCode } from "./errors.js";

function encodeJson(value) {
  if (value === undefined || value === null) {
    return null;
  }
  return JSON.stringify(value);
}

function takeString(ptr) {
  if (ptr === 0n || ptr === null || ptr === undefined) {
    return "";
  }
  try {
    return ffi.toString(ptr) ?? "";
  } finally {
    functions.simvec_free_string(ptr);
  }
}

function takeJson(ptr) {
  const text = takeString(ptr);
  if (!text) {
    return null;
  }
  return JSON.parse(text);
}

function check(code, handle) {
  if (code === SIMVEC_OK) {
    return;
  }
  let message = "";
  if (handle !== null && handle !== undefined) {
    const out = Buffer.alloc(8);
    if (functions.simvec_last_error(handle, out) === SIMVEC_OK) {
      message = takeString(out.readBigUInt64LE(0));
    }
  }
  raiseForCode(code, message);
}

function checkNoHandle(code) {
  if (code === SIMVEC_OK) {
    return;
  }
  let message = "";
  const ptr = functions.simvec_last_error_text();
  try {
    message = ptr === 0n ? "" : (ffi.toString(ptr) ?? "");
  } finally {
    if (ptr !== 0n) {
      functions.simvec_free_string(ptr);
    }
  }
  raiseForCode(code, message);
}

function toFloat32(vector) {
  if (vector instanceof Float32Array) {
    return vector;
  }
  return Float32Array.from(vector, (v) => Number(v));
}

const PACKED_MAGIC = 0x4b505653;
const PACKED_VERSION = 1;
const PACKED_FLAG_VECTOR = 0x0001;
const PACKED_HEADER_LEN = 40;

const CRC32C_TABLE = (() => {
  const poly = 0x82f63b78;
  const table = new Uint32Array(256);
  for (let index = 0; index < 256; index++) {
    let value = index;
    for (let bit = 0; bit < 8; bit++) {
      value = value & 1 ? (value >>> 1) ^ poly : value >>> 1;
    }
    table[index] = value >>> 0;
  }
  return table;
})();

function crc32c(bytes, start, end) {
  let crc = 0xffffffff;
  for (let idx = start; idx < end; idx++) {
    crc = CRC32C_TABLE[(crc ^ bytes[idx]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function parsePacked(buffer) {
  if (buffer.length < PACKED_HEADER_LEN) {
    throw new MisuseError("[simvec:20] packed buffer shorter than header", 20);
  }
  const magic = buffer.readUInt32LE(0);
  const version = buffer.readUInt16LE(4);
  const flags = buffer.readUInt16LE(6);
  const total = Number(buffer.readBigUInt64LE(8));
  const count = Number(buffer.readBigUInt64LE(16));
  const dim = Number(buffer.readBigUInt64LE(24));
  const crc = buffer.readUInt32LE(32);
  if (magic !== PACKED_MAGIC) {
    throw new MisuseError("[simvec:20] packed buffer has bad magic", 20);
  }
  if (version !== PACKED_VERSION) {
    throw new MisuseError("[simvec:20] unsupported packed buffer version", 20);
  }
  if (total !== buffer.length) {
    throw new MisuseError("[simvec:20] packed buffer length mismatch", 20);
  }
  if (crc32c(buffer, PACKED_HEADER_LEN, buffer.length) !== crc) {
    throw new MisuseError("[simvec:20] packed buffer checksum mismatch", 20);
  }
  let off = PACKED_HEADER_LEN;
  const scores = [];
  for (let idx = 0; idx < count; idx++, off += 4) {
    scores.push(buffer.readFloatLE(off));
  }
  let vectors = null;
  if (flags & PACKED_FLAG_VECTOR) {
    vectors = [];
    for (let row = 0; row < count; row++) {
      const one = [];
      for (let col = 0; col < dim; col++, off += 4) {
        one.push(buffer.readFloatLE(off));
      }
      vectors.push(one);
    }
  }
  const ids = [];
  for (let idx = 0; idx < count; idx++) {
    const length = Number(buffer.readBigUInt64LE(off));
    off += 8;
    ids.push(buffer.subarray(off, off + length).toString("utf-8"));
    off += length;
  }
  if (off !== buffer.length) {
    throw new MisuseError("[simvec:20] packed buffer has trailing bytes", 20);
  }
  return { ids, scores, vectors, dim };
}

function assertSearchOptionsSize(buf) {
  if (buf.length !== 48) {
    throw new MisuseError("[simvec:20] search options layout mismatch", 20);
  }
}

function outPointer() {
  return Buffer.alloc(8);
}

function readPointer(out) {
  return out.readBigUInt64LE(0);
}

function outInt32() {
  return Buffer.alloc(4);
}

export class Engine {
  constructor(dirPath, options = {}) {
    const out = outPointer();
    const storage = options && typeof options === "object" ? options.storage : undefined;
    let code;
    if (storage === undefined || storage === null) {
      code = functions.simvec_open(String(dirPath), out);
    } else {
      const payload = typeof storage === "string" ? storage : JSON.stringify(storage);
      code = functions.simvec_open_with_storage_json(String(dirPath), payload, out);
    }
    if (code !== SIMVEC_OK) {
      checkNoHandle(code);
    }
    this._handle = readPointer(out);
    this._closed = false;
  }

  get closed() {
    return this._closed;
  }

  _requireOpen() {
    if (this._closed || this._handle === null) {
      throw new MisuseError("[simvec:20] engine is closed", 20);
    }
    return this._handle;
  }

  close() {
    if (this._closed || this._handle === null) {
      return;
    }
    functions.simvec_close(this._handle);
    this._handle = null;
    this._closed = true;
  }

  get lastCode() {
    if (this._closed || this._handle === null) {
      return 20;
    }
    return functions.simvec_errcode(this._handle);
  }

  get lastMessage() {
    if (this._closed || this._handle === null) {
      return "engine is closed";
    }
    const out = outPointer();
    if (functions.simvec_last_error(this._handle, out) !== SIMVEC_OK) {
      return "";
    }
    return takeString(readPointer(out));
  }

  health() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_health(handle, out), handle);
    return takeJson(readPointer(out));
  }

  engineInfo() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_engine_info(handle, out), handle);
    return takeJson(readPointer(out));
  }

  [Symbol.dispose]() {
    this.close();
  }

  createCollection(name, config = null) {
    const handle = this._requireOpen();
    check(functions.simvec_create_collection(handle, String(name), encodeJson(config)), handle);
  }

  deleteCollection(name) {
    const handle = this._requireOpen();
    check(functions.simvec_delete_collection(handle, String(name)), handle);
  }

  collectionExists(name) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(functions.simvec_collection_exists(handle, String(name), out), handle);
    return out.readInt32LE(0) !== 0;
  }

  listCollections() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_list_collections(handle, out), handle);
    return takeJson(readPointer(out));
  }

  collectionInfo(name) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_collection_info(handle, String(name), out), handle);
    return takeJson(readPointer(out));
  }

  collectionConfig(name) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_collection_config(handle, String(name), out), handle);
    return takeJson(readPointer(out));
  }

  updateIndexAndQuantization(collection, config) {
    const handle = this._requireOpen();
    check(
      functions.simvec_update_index_and_quantization(handle, String(collection), encodeJson(config)),
      handle,
    );
  }

  upsert(collection, id, vector, payload = null) {
    const handle = this._requireOpen();
    const data = toFloat32(vector);
    check(
      functions.simvec_upsert(
        handle,
        String(collection),
        String(id),
        data,
        BigInt(data.length),
        encodeJson(payload),
      ),
      handle,
    );
  }

  upsertBatch(collection, points) {
    const handle = this._requireOpen();
    check(
      functions.simvec_upsert_batch(handle, String(collection), encodeJson(points)),
      handle,
    );
  }

  upsertBatchRaw(collection, ids, vectors, dim) {
    const handle = this._requireOpen();
    const names = Array.from(ids, (id) => String(id));
    let width = dim;
    let flat = vectors;
    if (width === undefined && Array.isArray(vectors) && vectors.length > 0 && Array.isArray(vectors[0])) {
      width = vectors[0].length;
      for (const row of vectors) {
        if (!Array.isArray(row) || row.length !== width) {
          throw new MisuseError("[simvec:20] vectors rows must share one non-zero dim", 20);
        }
      }
      flat = vectors.flat();
    }
    const data = toFloat32(flat?.flat ? flat.flat() : flat);
    width = width ?? (names.length <= 1 ? data.length : 0);
    if (names.length > 0 && (!Number.isInteger(width) || width <= 0)) {
      throw new MisuseError("[simvec:20] vectors must be a 2D float array with non-zero dim", 20);
    }
    check(
      functions.simvec_upsert_batch_raw(
        handle,
        String(collection),
        encodeJson(names),
        data,
        BigInt(data.length),
        BigInt(names.length === 0 ? 0 : width),
      ),
      handle,
    );
  }

  setBulkLoading(collection, enabled) {
    const handle = this._requireOpen();
    check(
      functions.simvec_set_bulk_loading(handle, String(collection), enabled ? 1 : 0),
      handle,
    );
  }

  updateNamedVectors(collection, id, vectors) {
    const handle = this._requireOpen();
    check(
      functions.simvec_update_named_vectors(
        handle,
        String(collection),
        String(id),
        encodeJson(vectors),
      ),
      handle,
    );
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

  delete(collection, id) {
    const handle = this._requireOpen();
    check(functions.simvec_delete(handle, String(collection), String(id)), handle);
  }

  deleteBatch(collection, ids) {
    const handle = this._requireOpen();
    check(
      functions.simvec_delete_batch(
        handle,
        String(collection),
        encodeJson(Array.from(ids, (id) => String(id))),
      ),
      handle,
    );
  }

  deleteByFilter(collection, filter) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_delete_by_filter(handle, String(collection), encodeJson(filter), out),
      handle,
    );
    return Number(out.readBigUInt64LE(0));
  }

  setPayload(collection, id, payload) {
    const handle = this._requireOpen();
    check(
      functions.simvec_set_payload(
        handle,
        String(collection),
        String(id),
        encodeJson(payload),
      ),
      handle,
    );
  }

  mergePayload(collection, id, fields) {
    const handle = this._requireOpen();
    check(
      functions.simvec_merge_payload(
        handle,
        String(collection),
        String(id),
        encodeJson(fields),
      ),
      handle,
    );
  }

  setPayloadField(collection, id, key, value) {
    const handle = this._requireOpen();
    check(
      functions.simvec_set_payload_field(
        handle,
        String(collection),
        String(id),
        String(key),
        encodeJson(value),
      ),
      handle,
    );
  }

  applyTxn(ops) {
    const handle = this._requireOpen();
    check(functions.simvec_apply_txn(handle, encodeJson(ops)), handle);
  }

  deletePayloadKeys(collection, id, keys) {
    const handle = this._requireOpen();
    check(
      functions.simvec_delete_payload_keys(
        handle,
        String(collection),
        String(id),
        encodeJson(Array.from(keys)),
      ),
      handle,
    );
  }

  createPayloadIndex(collection, field, schema) {
    const handle = this._requireOpen();
    check(
      functions.simvec_create_payload_index(
        handle,
        String(collection),
        String(field),
        String(schema),
      ),
      handle,
    );
  }

  deletePayloadIndex(collection, field) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(
      functions.simvec_delete_payload_index(handle, String(collection), String(field), out),
      handle,
    );
    return out.readInt32LE(0) !== 0;
  }

  listPayloadIndexes(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_list_payload_indexes(handle, String(collection), out), handle);
    return takeJson(readPointer(out));
  }

  search(collection, query) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_search(handle, String(collection), encodeJson(query), out),
      handle,
    );
    return takeJson(readPointer(out));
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
    const handle = this._requireOpen();
    const data = toFloat32(vector);
    const out = outPointer();
    check(
      functions.simvec_search_vector(
        handle,
        String(collection),
        data,
        BigInt(data.length),
        BigInt(limit),
        encodeJson(filter),
        Number(scoreThreshold),
        withPayload ? 1 : 0,
        withVector ? 1 : 0,
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  searchVectorEx(
    collection,
    vector,
    options = {},
  ) {
    const handle = this._requireOpen();
    const data = toFloat32(vector);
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

    // Layout of simvec_search_options_t (repr(C), 48 bytes, 8-byte aligned).
    const buf = Buffer.alloc(48);
    assertSearchOptionsSize(buf);
    buf.writeUInt32LE(buf.length, 0); // struct_size
    buf.writeUInt32LE(1, 4); // abi_version
    buf.writeBigUInt64LE(BigInt(limit), 8);
    buf.writeBigUInt64LE(BigInt(offset), 16);
    buf.writeInt32LE(hasScoreThreshold ? 1 : 0, 24);
    buf.writeFloatLE(Number(scoreThreshold), 28);
    buf.writeBigUInt64LE(BigInt(maxResults), 32);
    buf.writeInt32LE(withPayload ? 1 : 0, 40);
    buf.writeInt32LE(withVector ? 1 : 0, 44);

    const out = outPointer();
    check(
      functions.simvec_search_vector_ex(
        handle,
        String(collection),
        data,
        BigInt(data.length),
        buf,
        encodeJson(filter),
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  searchVectorPacked(collection, vector, options = {}) {
    const handle = this._requireOpen();
    const data = toFloat32(vector);
    const {
      limit = 10,
      scoreThreshold = -1,
      withVector = false,
      filter = null,
    } = options;
    const buf = Buffer.alloc(48);
    assertSearchOptionsSize(buf);
    buf.writeUInt32LE(buf.length, 0);
    buf.writeUInt32LE(1, 4);
    buf.writeBigUInt64LE(BigInt(limit), 8);
    buf.writeBigUInt64LE(0n, 16);
    buf.writeInt32LE(Number(scoreThreshold) >= 0 ? 1 : 0, 24);
    buf.writeFloatLE(Number(scoreThreshold), 28);
    buf.writeBigUInt64LE(0n, 32);
    buf.writeInt32LE(0, 40);
    buf.writeInt32LE(withVector ? 1 : 0, 44);
    const out = outPointer();
    const outLen = outPointer();
    check(
      functions.simvec_search_packed(
        handle,
        String(collection),
        data,
        BigInt(data.length),
        buf,
        encodeJson(filter),
        out,
        outLen,
      ),
      handle,
    );
    const addr = readPointer(out);
    const length = Number(outLen.readBigUInt64LE(0));
    let raw;
    try {
      raw = Buffer.from(ffi.toBuffer(addr, length));
    } finally {
      functions.simvec_free_buffer(addr, BigInt(length));
    }
    return parsePacked(raw);
  }

  searchVectorPackedEx(collection, vector, options = {}) {
    const handle = this._requireOpen();
    const data = toFloat32(vector);
    const {
      limit = 10,
      offset = 0,
      hasScoreThreshold = false,
      scoreThreshold = 0,
      maxResults = 0,
      withVector = false,
      filter = null,
    } = options;
    const buf = Buffer.alloc(48);
    assertSearchOptionsSize(buf);
    buf.writeUInt32LE(buf.length, 0);
    buf.writeUInt32LE(1, 4);
    buf.writeBigUInt64LE(BigInt(limit), 8);
    buf.writeBigUInt64LE(BigInt(offset), 16);
    buf.writeInt32LE(hasScoreThreshold ? 1 : 0, 24);
    buf.writeFloatLE(Number(scoreThreshold), 28);
    buf.writeBigUInt64LE(BigInt(maxResults), 32);
    buf.writeInt32LE(0, 40);
    buf.writeInt32LE(withVector ? 1 : 0, 44);
    const out = outPointer();
    const outLen = outPointer();
    check(
      functions.simvec_search_packed(
        handle,
        String(collection),
        data,
        BigInt(data.length),
        buf,
        encodeJson(filter),
        out,
        outLen,
      ),
      handle,
    );
    const addr = readPointer(out);
    const length = Number(outLen.readBigUInt64LE(0));
    let raw;
    try {
      raw = Buffer.from(ffi.toBuffer(addr, length));
    } finally {
      functions.simvec_free_buffer(addr, BigInt(length));
    }
    return parsePacked(raw);
  }

  get(collection, id) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_get(handle, String(collection), String(id), out), handle);
    return takeJson(readPointer(out));
  }

  count(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_count(handle, String(collection), out), handle);
    return Number(out.readBigUInt64LE(0));
  }

  countByFilter(collection, filter) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_count_by_filter(handle, String(collection), encodeJson(filter), out),
      handle,
    );
    return Number(out.readBigUInt64LE(0));
  }

  scroll(collection, limit, offset = null, withPayload = true, withVector = false) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_scroll(
        handle,
        String(collection),
        BigInt(limit),
        offset === null || offset === undefined ? null : String(offset),
        withPayload ? 1 : 0,
        withVector ? 1 : 0,
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  scrollByFilter(collection, filter, limit, offset = null, withPayload = true, withVector = false) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_scroll_by_filter(
        handle,
        String(collection),
        BigInt(limit),
        offset === null || offset === undefined ? null : String(offset),
        encodeJson(filter),
        withPayload ? 1 : 0,
        withVector ? 1 : 0,
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  buildIndex(collection) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(functions.simvec_build_index(handle, String(collection), out), handle);
    return out.readInt32LE(0) !== 0;
  }

  buildQuantization(collection) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(functions.simvec_build_quantization(handle, String(collection), out), handle);
    return out.readInt32LE(0) !== 0;
  }

  hasIndex(collection) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(functions.simvec_has_index(handle, String(collection), out), handle);
    return out.readInt32LE(0) !== 0;
  }

  hasQuantization(collection) {
    const handle = this._requireOpen();
    const out = outInt32();
    check(functions.simvec_has_quantization(handle, String(collection), out), handle);
    return out.readInt32LE(0) !== 0;
  }

  dropIndex(collection) {
    const handle = this._requireOpen();
    check(functions.simvec_drop_index(handle, String(collection)), handle);
  }

  dropPublishedIndex(collection) {
    const handle = this._requireOpen();
    check(functions.simvec_drop_published_index(handle, String(collection)), handle);
  }

  compact(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_compact(handle, String(collection), out), handle);
    return Number(out.readBigUInt64LE(0));
  }

  drainPending(collection) {
    const handle = this._requireOpen();
    check(functions.simvec_drain_pending(handle, String(collection)), handle);
  }

  collectionMetrics(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_collection_metrics(handle, String(collection), out), handle);
    return takeJson(readPointer(out));
  }

  maintenanceStatus(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_maintenance_status(handle, String(collection), out), handle);
    return takeJson(readPointer(out));
  }

  /** Engine-level process gauges: window anchor, queue depth, page faults
   *  and root-filesystem disk usage (unix). */
  processMetrics() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_process_metrics(handle, out), handle);
    return takeJson(readPointer(out));
  }

  /** Render one collection's metrics as OpenMetrics text. */
  collectionMetricsOpenMetrics(collection) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_collection_metrics_openmetrics(handle, String(collection), out), handle);
    return takeString(readPointer(out));
  }

  /** Render engine-level process metrics as OpenMetrics text. */
  processMetricsOpenMetrics() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_process_metrics_openmetrics(handle, out), handle);
    return takeString(readPointer(out));
  }

  /** Zero a collection's operational metrics and restart its window. */
  resetMetrics(collection) {
    const handle = this._requireOpen();
    check(functions.simvec_collection_reset_metrics(handle, String(collection)), handle);
  }

  /** Run one query and return its execution stats (path, probe counts,
   *  retries) without building result payloads. */
  searchStats(collection, query) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_collection_search_stats(
        handle,
        String(collection),
        JSON.stringify(query),
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  runMaintenanceSweep() {
    const handle = this._requireOpen();
    check(functions.simvec_run_maintenance_sweep(handle), handle);
  }

  promoteTempCollection(live, temp, backupSuffix) {
    const handle = this._requireOpen();
    check(
      functions.simvec_promote_temp_collection(
        handle,
        String(live),
        String(temp),
        String(backupSuffix),
      ),
      handle,
    );
  }

  restorePromoteBackup(live) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_restore_promote_backup(handle, String(live), out),
      handle,
    );
    return takeJson(readPointer(out));
  }

  listTempCollections() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_list_temp_collections(handle, out), handle);
    return takeJson(readPointer(out));
  }

  listOldBackups(live) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_list_old_backups(handle, String(live), out), handle);
    return takeJson(readPointer(out));
  }

  snapshotCollection(collection, dest) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_snapshot_collection(handle, String(collection), String(dest), out),
      handle,
    );
    return takeJson(readPointer(out));
  }

  snapshotCollectionIncremental(collection, base, dest) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(
      functions.simvec_snapshot_collection_incremental(
        handle,
        String(collection),
        String(base),
        String(dest),
        out,
      ),
      handle,
    );
    return takeJson(readPointer(out));
  }

  verifySnapshot(src) {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_verify_snapshot(handle, String(src), out), handle);
    return takeJson(readPointer(out));
  }

  restoreSnapshot(src, dest) {
    const handle = this._requireOpen();
    check(functions.simvec_restore_snapshot(handle, String(src), String(dest)), handle);
  }

  setDefaultHnswConfig(config) {
    const handle = this._requireOpen();
    check(functions.simvec_set_default_hnsw_config(handle, encodeJson(config)), handle);
  }

  getDefaultHnswConfig() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_get_default_hnsw_config(handle, out), handle);
    return takeJson(readPointer(out));
  }

  setDefaultIvfConfig(config) {
    const handle = this._requireOpen();
    check(functions.simvec_set_default_ivf_config(handle, encodeJson(config)), handle);
  }

  getDefaultIvfConfig() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_get_default_ivf_config(handle, out), handle);
    return takeJson(readPointer(out));
  }

  setDefaultQuantizationConfig(config) {
    const handle = this._requireOpen();
    check(
      functions.simvec_set_default_quantization_config(handle, encodeJson(config)),
      handle,
    );
  }

  getDefaultQuantizationConfig() {
    const handle = this._requireOpen();
    const out = outPointer();
    check(functions.simvec_get_default_quantization_config(handle, out), handle);
    return takeJson(readPointer(out));
  }
}
