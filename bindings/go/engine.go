package simvec

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo LDFLAGS: -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -lsimvec -Wl,-rpath,${SRCDIR}/../../target/debug -Wl,-rpath,${SRCDIR}/../../target/release
#include <stdlib.h>
#include "simvec.h"
*/
import "C"

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"runtime"
	"strings"
	"sync"
	"unsafe"
)

// PayloadIndex describes one payload index on a collection.
type PayloadIndex struct {
	Field  string `json:"field"`
	Schema string `json:"schema"`
}

// ScrollPage is one paginated scan result. A nil NextOffset means the scan
// started without a cursor is unaffected; exhaustion is signaled by a short
// page carrying fewer points than requested.
type ScrollPage struct {
	Points     []map[string]any `json:"points"`
	NextOffset *string          `json:"next_offset"`
}

// Engine owns one native engine handle rooted at a directory.
type Engine struct {
	mu     sync.RWMutex
	handle *C.struct_simvec_engine_t
	closed bool
}

// NewEngine opens the engine rooted at dir with the default storage config.
func NewEngine(dir string) (*Engine, error) {
	return openEngine(dir, nil)
}

// NewEngineWithStorage opens the engine rooted at dir with a partial
// StorageConfig. storage may be a JSON string or any JSON-marshalable value;
// nil or an empty string behaves like NewEngine. Unknown fields are rejected
// by the native side.
func NewEngineWithStorage(dir string, storage any) (*Engine, error) {
	if storage == nil {
		return openEngine(dir, nil)
	}
	switch value := storage.(type) {
	case string:
		if strings.TrimSpace(value) == "" {
			return openEngine(dir, nil)
		}
		return openEngine(dir, []byte(value))
	default:
		raw, err := json.Marshal(storage)
		if err != nil {
			return nil, err
		}
		return openEngine(dir, raw)
	}
}

func openEngine(dir string, storage []byte) (*Engine, error) {
	cDir := C.CString(dir)
	defer C.free(unsafe.Pointer(cDir))
	var out *C.struct_simvec_engine_t
	var code C.int
	if storage == nil {
		code = C.simvec_open(cDir, &out)
	} else {
		cStorage := C.CString(string(storage))
		defer C.free(unsafe.Pointer(cStorage))
		code = C.simvec_open_with_storage_json(cDir, cStorage, &out)
	}
	if code != C.int(CodeOK) {
		return nil, openError(int(code))
	}
	engine := &Engine{handle: out}
	runtime.SetFinalizer(engine, func(target *Engine) { _ = target.Close() })
	return engine, nil
}

// Close releases the native handle. Safe to call more than once.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	handle := e.handle
	e.handle = nil
	if handle != nil {
		if code := C.simvec_close(handle); code != C.int(CodeOK) {
			return newError(int(code), "close failed")
		}
	}
	return nil
}

// Closed reports whether the engine has been closed.
func (e *Engine) Closed() bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.closed
}

// LastCode reports the most recent status code on the native handle.
func (e *Engine) LastCode() int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return CodeMisuse
	}
	return int(C.simvec_errcode(e.handle))
}

// LastMessage reports the most recent error text without raising.
func (e *Engine) LastMessage() string {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return "engine is closed"
	}
	var out *C.char
	if C.simvec_last_error(e.handle, &out) != C.int(CodeOK) {
		return ""
	}
	return takeString(out)
}

// Float32s converts a float64 slice into the float32 form vectors use.
func Float32s(vector []float64) []float32 {
	out := make([]float32, len(vector))
	for i, value := range vector {
		out[i] = float32(value)
	}
	return out
}

func openError(code int) error {
	text := C.simvec_last_error_text()
	return newError(code, takeString(text))
}

func (e *Engine) fail(code C.int) error {
	if code == C.int(CodeOK) {
		return nil
	}
	var out *C.char
	if C.simvec_last_error(e.handle, &out) == C.int(CodeOK) {
		return newError(int(code), takeString(out))
	}
	return newError(int(code), "")
}

func takeString(out *C.char) string {
	if out == nil {
		return ""
	}
	text := C.GoString(out)
	C.simvec_free_string(out)
	return text
}

func boolToInt(value bool) C.int {
	if value {
		return 1
	}
	return 0
}

func jsonBytes(value any) ([]byte, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, newError(CodeMisuse, "value is not JSON serializable")
	}
	return raw, nil
}

func cString(text string) *C.char {
	return C.CString(text)
}

func cJSONOrNull(raw []byte, present bool) *C.char {
	if !present {
		return nil
	}
	return C.CString(string(raw))
}

func vectorParts(vector []float32) (*C.float, C.size_t) {
	if len(vector) == 0 {
		return nil, 0
	}
	return (*C.float)(unsafe.Pointer(&vector[0])), C.size_t(len(vector))
}

func decodeText(out *C.char, target any) error {
	text := takeString(out)
	if err := json.Unmarshal([]byte(text), target); err != nil {
		return newError(CodeInternal, "failed to decode engine response")
	}
	return nil
}

// CreateCollection creates a collection. A nil config leaves engine defaults in place.
func (e *Engine) CreateCollection(name string, config any) error {
	var raw []byte
	var present bool
	if config != nil {
		body, err := jsonBytes(config)
		if err != nil {
			return err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cName := cString(name)
	defer C.free(unsafe.Pointer(cName))
	cConfig := cJSONOrNull(raw, present)
	if cConfig != nil {
		defer C.free(unsafe.Pointer(cConfig))
	}
	return e.fail(C.simvec_create_collection(e.handle, cName, cConfig))
}

// DeleteCollection deletes a collection by name.
func (e *Engine) DeleteCollection(name string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cName := cString(name)
	defer C.free(unsafe.Pointer(cName))
	return e.fail(C.simvec_delete_collection(e.handle, cName))
}

// CollectionExists reports whether a collection exists.
func (e *Engine) CollectionExists(name string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cName := cString(name)
	defer C.free(unsafe.Pointer(cName))
	var out C.int
	if err := e.fail(C.simvec_collection_exists(e.handle, cName, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// ListCollections lists collection names.
func (e *Engine) ListCollections() ([]string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_list_collections(e.handle, &out)); err != nil {
		return nil, err
	}
	var names []string
	if err := decodeText(out, &names); err != nil {
		return nil, err
	}
	if names == nil {
		names = []string{}
	}
	return names, nil
}

// CollectionInfo returns the info document of a collection.
func (e *Engine) CollectionInfo(name string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cName := cString(name)
	defer C.free(unsafe.Pointer(cName))
	var out *C.char
	if err := e.fail(C.simvec_collection_info(e.handle, cName, &out)); err != nil {
		return nil, err
	}
	var info map[string]any
	if err := decodeText(out, &info); err != nil {
		return nil, err
	}
	return info, nil
}

// CollectionConfig returns the config document of a collection.
func (e *Engine) CollectionConfig(name string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cName := cString(name)
	defer C.free(unsafe.Pointer(cName))
	var out *C.char
	if err := e.fail(C.simvec_collection_config(e.handle, cName, &out)); err != nil {
		return nil, err
	}
	var config map[string]any
	if err := decodeText(out, &config); err != nil {
		return nil, err
	}
	return config, nil
}

// UpdateIndexAndQuantization replaces index and quantization declarations.
func (e *Engine) UpdateIndexAndQuantization(collection string, config any) error {
	raw, err := jsonBytes(config)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cConfig := C.CString(string(raw))
	defer C.free(unsafe.Pointer(cConfig))
	return e.fail(C.simvec_update_index_and_quantization(e.handle, cCollection, cConfig))
}

// PromoteTempCollection promotes a temp rebuild collection over a live name.
func (e *Engine) PromoteTempCollection(live, temp, backupSuffix string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cLive := cString(live)
	defer C.free(unsafe.Pointer(cLive))
	cTemp := cString(temp)
	defer C.free(unsafe.Pointer(cTemp))
	cSuffix := cString(backupSuffix)
	defer C.free(unsafe.Pointer(cSuffix))
	return e.fail(C.simvec_promote_temp_collection(e.handle, cLive, cTemp, cSuffix))
}

// RestorePromoteBackup restores the newest promote backup, returning its name.
func (e *Engine) RestorePromoteBackup(live string) (string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return "", newError(CodeMisuse, "engine is closed")
	}
	cLive := cString(live)
	defer C.free(unsafe.Pointer(cLive))
	var out *C.char
	if err := e.fail(C.simvec_restore_promote_backup(e.handle, cLive, &out)); err != nil {
		return "", err
	}
	var name string
	if err := decodeText(out, &name); err != nil {
		return "", err
	}
	return name, nil
}

// ListTempCollections lists temp rebuild collections.
func (e *Engine) ListTempCollections() ([]string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_list_temp_collections(e.handle, &out)); err != nil {
		return nil, err
	}
	var names []string
	if err := decodeText(out, &names); err != nil {
		return nil, err
	}
	if names == nil {
		names = []string{}
	}
	return names, nil
}

// ListOldBackups lists promote backups of one live collection.
func (e *Engine) ListOldBackups(live string) ([]string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cLive := cString(live)
	defer C.free(unsafe.Pointer(cLive))
	var out *C.char
	if err := e.fail(C.simvec_list_old_backups(e.handle, cLive, &out)); err != nil {
		return nil, err
	}
	var names []string
	if err := decodeText(out, &names); err != nil {
		return nil, err
	}
	if names == nil {
		names = []string{}
	}
	return names, nil
}

// SnapshotCollection copies the serving generation and WAL into dest.
func (e *Engine) SnapshotCollection(collection, dest string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection, cDest := cString(collection), cString(dest)
	defer C.free(unsafe.Pointer(cCollection))
	defer C.free(unsafe.Pointer(cDest))
	var out *C.char
	if err := e.fail(C.simvec_snapshot_collection(e.handle, cCollection, cDest, &out)); err != nil {
		return nil, err
	}
	var info map[string]any
	if err := decodeText(out, &info); err != nil {
		return nil, err
	}
	return info, nil
}

// SnapshotCollectionIncremental links unchanged files from a verified base.
func (e *Engine) SnapshotCollectionIncremental(collection, base, dest string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection, cBase, cDest := cString(collection), cString(base), cString(dest)
	defer C.free(unsafe.Pointer(cCollection))
	defer C.free(unsafe.Pointer(cBase))
	defer C.free(unsafe.Pointer(cDest))
	var out *C.char
	if err := e.fail(C.simvec_snapshot_collection_incremental(e.handle, cCollection, cBase, cDest, &out)); err != nil {
		return nil, err
	}
	var info map[string]any
	if err := decodeText(out, &info); err != nil {
		return nil, err
	}
	return info, nil
}

// VerifySnapshot validates a snapshot manifest and every file it names.
func (e *Engine) VerifySnapshot(src string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cSrc := cString(src)
	defer C.free(unsafe.Pointer(cSrc))
	var out *C.char
	if err := e.fail(C.simvec_verify_snapshot(e.handle, cSrc, &out)); err != nil {
		return nil, err
	}
	var info map[string]any
	if err := decodeText(out, &info); err != nil {
		return nil, err
	}
	return info, nil
}

// RestoreSnapshot copies a verified snapshot into an independent directory.
func (e *Engine) RestoreSnapshot(src, dest string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cSrc, cDest := cString(src), cString(dest)
	defer C.free(unsafe.Pointer(cSrc))
	defer C.free(unsafe.Pointer(cDest))
	return e.fail(C.simvec_restore_snapshot(e.handle, cSrc, cDest))
}

// Upsert inserts or replaces one point. A nil payload stores no payload.
func (e *Engine) Upsert(collection, id string, vector []float32, payload any) error {
	var raw []byte
	var present bool
	if payload != nil {
		body, err := jsonBytes(payload)
		if err != nil {
			return err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cPayload := cJSONOrNull(raw, present)
	if cPayload != nil {
		defer C.free(unsafe.Pointer(cPayload))
	}
	data, size := vectorParts(vector)
	return e.fail(C.simvec_upsert(e.handle, cCollection, cID, data, size, cPayload))
}

// UpsertBatch inserts or replaces points described as id/vector/payload objects.
func (e *Engine) UpsertBatch(collection string, points any) error {
	raw, err := jsonBytes(points)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cPoints := cString(string(raw))
	defer C.free(unsafe.Pointer(cPoints))
	return e.fail(C.simvec_upsert_batch(e.handle, cCollection, cPoints))
}

// UpsertBatchRaw inserts dense vectors from a contiguous row-major buffer.
// Ids are encoded as a JSON string array; vectors holds n*dim floats.
func (e *Engine) UpsertBatchRaw(collection string, ids []string, vectors []float32, dim uint64) error {
	if uint64(len(ids)) == 0 {
		if len(vectors) != 0 {
			return newError(CodeMisuse, "vectors must be empty for an empty id array")
		}
	} else {
		if dim == 0 {
			return newError(CodeMisuse, "dim must be non-zero")
		}
		if uint64(len(vectors)) != uint64(len(ids))*dim {
			return newError(CodeMisuse, "vectors length does not match ids times dim")
		}
	}
	raw, err := jsonBytes(ids)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cIDs := cString(string(raw))
	defer C.free(unsafe.Pointer(cIDs))
	data, size := vectorParts(vectors)
	return e.fail(C.simvec_upsert_batch_raw(e.handle, cCollection, cIDs, data, size, C.size_t(dim)))
}

// SetBulkLoading opens or closes the bulk-load window for a collection.
func (e *Engine) SetBulkLoading(collection string, enabled bool) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	return e.fail(C.simvec_set_bulk_loading(e.handle, cCollection, boolToInt(enabled)))
}

// UpdateNamedVectors replaces selected named spaces of one point.
func (e *Engine) UpdateNamedVectors(collection, id string, vectors any) error {
	raw, err := jsonBytes(vectors)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cVectors := cString(string(raw))
	defer C.free(unsafe.Pointer(cVectors))
	return e.fail(C.simvec_update_named_vectors(e.handle, cCollection, cID, cVectors))
}

// SearchNamed runs a single-space named query document.
func (e *Engine) SearchNamed(collection, space string, data any, limit uint64, options map[string]any) ([]map[string]any, error) {
	query := map[string]any{"vectors": []any{map[string]any{"space": space, "data": data}}, "limit": limit}
	for k, v := range options {
		query[k] = v
	}
	return e.Search(collection, query)
}

// SearchSparse runs a default-space sparse query document.
func (e *Engine) SearchSparse(collection string, indices []uint32, values []float32, limit uint64, options map[string]any) ([]map[string]any, error) {
	query := map[string]any{"vectors": []any{map[string]any{"space": "", "data": map[string]any{"Sparse": map[string]any{"indices": indices, "values": values}}}}, "limit": limit}
	for k, v := range options {
		query[k] = v
	}
	return e.Search(collection, query)
}

// Delete removes one point by id.
func (e *Engine) Delete(collection, id string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	return e.fail(C.simvec_delete(e.handle, cCollection, cID))
}

// DeleteBatch removes points by id.
func (e *Engine) DeleteBatch(collection string, ids []string) error {
	raw, err := jsonBytes(ids)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cIDs := cString(string(raw))
	defer C.free(unsafe.Pointer(cIDs))
	return e.fail(C.simvec_delete_batch(e.handle, cCollection, cIDs))
}

// DeleteByFilter removes points matching a filter, returning the removed count.
func (e *Engine) DeleteByFilter(collection string, filter any) (uint64, error) {
	raw, err := jsonBytes(filter)
	if err != nil {
		return 0, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return 0, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cString(string(raw))
	defer C.free(unsafe.Pointer(cFilter))
	var out C.uint64_t
	if err := e.fail(C.simvec_delete_by_filter(e.handle, cCollection, cFilter, &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// SetPayload replaces the whole payload of one point.
func (e *Engine) SetPayload(collection, id string, payload any) error {
	raw, err := jsonBytes(payload)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cPayload := cString(string(raw))
	defer C.free(unsafe.Pointer(cPayload))
	return e.fail(C.simvec_set_payload(e.handle, cCollection, cID, cPayload))
}

// MergePayload merges fields into the payload of one point.
func (e *Engine) MergePayload(collection, id string, fields any) error {
	raw, err := jsonBytes(fields)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cFields := cString(string(raw))
	defer C.free(unsafe.Pointer(cFields))
	return e.fail(C.simvec_merge_payload(e.handle, cCollection, cID, cFields))
}

// DeletePayloadKeys removes payload fields from one point.
func (e *Engine) DeletePayloadKeys(collection, id string, keys []string) error {
	raw, err := jsonBytes(keys)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cKeys := cString(string(raw))
	defer C.free(unsafe.Pointer(cKeys))
	return e.fail(C.simvec_delete_payload_keys(e.handle, cCollection, cID, cKeys))
}

// SetPayloadField writes one payload field of one point.
func (e *Engine) SetPayloadField(collection, id, key string, value any) error {
	raw, err := jsonBytes(value)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	cKey := cString(key)
	defer C.free(unsafe.Pointer(cKey))
	cValue := cString(string(raw))
	defer C.free(unsafe.Pointer(cValue))
	return e.fail(C.simvec_set_payload_field(e.handle, cCollection, cID, cKey, cValue))
}

// ApplyTxn applies upsert/delete operations grouped per collection.
func (e *Engine) ApplyTxn(ops any) error {
	raw, err := jsonBytes(ops)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cOps := cString(string(raw))
	defer C.free(unsafe.Pointer(cOps))
	return e.fail(C.simvec_apply_txn(e.handle, cOps))
}

// CreatePayloadIndex creates a payload index with the given schema name.
func (e *Engine) CreatePayloadIndex(collection, field, schema string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cField := cString(field)
	defer C.free(unsafe.Pointer(cField))
	cSchema := cString(schema)
	defer C.free(unsafe.Pointer(cSchema))
	return e.fail(C.simvec_create_payload_index(e.handle, cCollection, cField, cSchema))
}

// DeletePayloadIndex deletes a payload index, reporting whether one existed.
func (e *Engine) DeletePayloadIndex(collection, field string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cField := cString(field)
	defer C.free(unsafe.Pointer(cField))
	var out C.int
	if err := e.fail(C.simvec_delete_payload_index(e.handle, cCollection, cField, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// ListPayloadIndexes lists payload indexes of a collection.
func (e *Engine) ListPayloadIndexes(collection string) ([]PayloadIndex, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out *C.char
	if err := e.fail(C.simvec_list_payload_indexes(e.handle, cCollection, &out)); err != nil {
		return nil, err
	}
	var indexes []PayloadIndex
	if err := decodeText(out, &indexes); err != nil {
		return nil, err
	}
	if indexes == nil {
		indexes = []PayloadIndex{}
	}
	return indexes, nil
}

// Search runs a full query document and returns matching hits.
func (e *Engine) Search(collection string, query any) ([]map[string]any, error) {
	raw, err := jsonBytes(query)
	if err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cQuery := cString(string(raw))
	defer C.free(unsafe.Pointer(cQuery))
	var out *C.char
	if err := e.fail(C.simvec_search(e.handle, cCollection, cQuery, &out)); err != nil {
		return nil, err
	}
	var hits []map[string]any
	if err := decodeText(out, &hits); err != nil {
		return nil, err
	}
	if hits == nil {
		hits = []map[string]any{}
	}
	return hits, nil
}

// SearchVector runs a vector query without building a query document.
// A nil filter disables filtering and a negative scoreThreshold disables
// the similarity cutoff.
func (e *Engine) SearchVector(collection string, vector []float32, limit uint64, filter any, scoreThreshold float32, withPayload, withVector bool) ([]map[string]any, error) {
	var raw []byte
	var present bool
	if filter != nil {
		body, err := jsonBytes(filter)
		if err != nil {
			return nil, err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cJSONOrNull(raw, present)
	if cFilter != nil {
		defer C.free(unsafe.Pointer(cFilter))
	}
	data, size := vectorParts(vector)
	var out *C.char
	code := C.simvec_search_vector(e.handle, cCollection, data, size, C.uint64_t(limit), cFilter, C.float(scoreThreshold), boolToInt(withPayload), boolToInt(withVector), &out)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	var hits []map[string]any
	if err := decodeText(out, &hits); err != nil {
		return nil, err
	}
	if hits == nil {
		hits = []map[string]any{}
	}
	return hits, nil
}

// SearchOptions carries the knobs for SearchVectorEx. HasScoreThreshold is
// authoritative: when false, ScoreThreshold is ignored entirely (so a
// negative bound in a Dot/Manhattan collection is expressible). MaxResults>0
// enables a Range cap.
type SearchOptions struct {
	Limit             uint64
	Offset            uint64
	HasScoreThreshold bool
	ScoreThreshold    float32
	MaxResults        uint64
	WithPayload       bool
	WithVector        bool
}

// SearchVectorEx runs an extended vector query with explicit threshold,
// offset and Range controls. A nil options pointer falls back to defaults.
func (e *Engine) SearchVectorEx(collection string, vector []float32, opts *SearchOptions, filter any) ([]map[string]any, error) {
	var raw []byte
	var present bool
	if filter != nil {
		body, err := jsonBytes(filter)
		if err != nil {
			return nil, err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cJSONOrNull(raw, present)
	if cFilter != nil {
		defer C.free(unsafe.Pointer(cFilter))
	}
	data, size := vectorParts(vector)
	var cOpts *C.simvec_search_options_t
	if opts != nil {
		cOpts = &C.simvec_search_options_t{
			struct_size:         C.uint32_t(unsafe.Sizeof(C.simvec_search_options_t{})),
			abi_version:         C.uint32_t(1),
			limit:               C.uint64_t(opts.Limit),
			offset:              C.uint64_t(opts.Offset),
			has_score_threshold: boolToInt(opts.HasScoreThreshold),
			score_threshold:     C.float(opts.ScoreThreshold),
			max_results:         C.uint64_t(opts.MaxResults),
			with_payload:        boolToInt(opts.WithPayload),
			with_vector:         boolToInt(opts.WithVector),
		}
	}
	var out *C.char
	code := C.simvec_search_vector_ex(e.handle, cCollection, data, size, cOpts, cFilter, &out)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	var hits []map[string]any
	if err := decodeText(out, &hits); err != nil {
		return nil, err
	}
	if hits == nil {
		hits = []map[string]any{}
	}
	return hits, nil
}

// PackedResult is the decoded form of the packed binary search channel.
type PackedResult struct {
	IDs     []string
	Scores  []float32
	Vectors [][]float32
	Dim     uint64
}

var crc32cTable = func() [256]uint32 {
	const poly uint32 = 0x82F63B78
	var table [256]uint32
	for index := range table {
		value := uint32(index)
		for i := 0; i < 8; i++ {
			if value&1 != 0 {
				value = (value >> 1) ^ poly
			} else {
				value >>= 1
			}
		}
		table[index] = value
	}
	return table
}()

func crc32cHash(body []byte) uint32 {
	crc := ^uint32(0)
	for _, b := range body {
		crc = crc32cTable[byte(crc^uint32(b))] ^ (crc >> 8)
	}
	return ^crc
}

func parsePacked(raw []byte) (*PackedResult, error) {
	if len(raw) < 40 {
		return nil, newError(CodeMisuse, "packed buffer shorter than header")
	}
	magic := binary.LittleEndian.Uint32(raw[0:4])
	version := binary.LittleEndian.Uint16(raw[4:6])
	flags := binary.LittleEndian.Uint16(raw[6:8])
	total := binary.LittleEndian.Uint64(raw[8:16])
	count := binary.LittleEndian.Uint64(raw[16:24])
	dim := binary.LittleEndian.Uint64(raw[24:32])
	want := binary.LittleEndian.Uint32(raw[32:36])
	if magic != 0x4B505653 {
		return nil, newError(CodeMisuse, "packed buffer has bad magic")
	}
	if version != 1 {
		return nil, newError(CodeMisuse, "unsupported packed buffer version")
	}
	if total != uint64(len(raw)) {
		return nil, newError(CodeMisuse, "packed buffer length mismatch")
	}
	if crc32cHash(raw[40:]) != want {
		return nil, newError(CodeMisuse, "packed buffer checksum mismatch")
	}
	off := 40
	scores := make([]float32, count)
	for idx := range scores {
		scores[idx] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off : off+4]))
		off += 4
	}
	var vectors [][]float32
	if flags&0x0001 != 0 {
		vectors = make([][]float32, count)
		for row := range vectors {
			one := make([]float32, dim)
			for col := range one {
				one[col] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off : off+4]))
				off += 4
			}
			vectors[row] = one
		}
	}
	ids := make([]string, count)
	for idx := range ids {
		length := binary.LittleEndian.Uint64(raw[off : off+8])
		off += 8
		ids[idx] = string(raw[off : off+int(length)])
		off += int(length)
	}
	if off != len(raw) {
		return nil, newError(CodeMisuse, "packed buffer has trailing bytes")
	}
	return &PackedResult{IDs: ids, Scores: scores, Vectors: vectors, Dim: dim}, nil
}

// SearchVectorPacked runs the packed binary search channel.
func (e *Engine) SearchVectorPacked(collection string, vector []float32, limit uint64, filter any, scoreThreshold float32, withVector bool) (*PackedResult, error) {
	var raw []byte
	var present bool
	if filter != nil {
		body, err := jsonBytes(filter)
		if err != nil {
			return nil, err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cJSONOrNull(raw, present)
	if cFilter != nil {
		defer C.free(unsafe.Pointer(cFilter))
	}
	data, size := vectorParts(vector)
	opts := C.simvec_search_options_t{
		struct_size:         C.uint32_t(unsafe.Sizeof(C.simvec_search_options_t{})),
		abi_version:         1,
		limit:               C.uint64_t(limit),
		has_score_threshold: boolToInt(scoreThreshold >= 0),
		score_threshold:     C.float(scoreThreshold),
		with_vector:         boolToInt(withVector),
	}
	var out *C.uint8_t
	var outLen C.uintptr_t
	code := C.simvec_search_packed(e.handle, cCollection, data, size, &opts, cFilter, &out, &outLen)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	defer C.simvec_free_buffer(out, outLen)
	buf := C.GoBytes(unsafe.Pointer(out), C.int(outLen))
	return parsePacked(buf)
}

// SearchVectorPackedEx runs the packed binary search channel with the full
// SearchOptions controls (offset, explicit threshold and Range cap). A nil
// options pointer falls back to defaults. Payload echo is rejected by the C
// API when WithPayload is set.
func (e *Engine) SearchVectorPackedEx(collection string, vector []float32, opts *SearchOptions, filter any) (*PackedResult, error) {
	var raw []byte
	var present bool
	if filter != nil {
		body, err := jsonBytes(filter)
		if err != nil {
			return nil, err
		}
		raw, present = body, true
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cJSONOrNull(raw, present)
	if cFilter != nil {
		defer C.free(unsafe.Pointer(cFilter))
	}
	data, size := vectorParts(vector)
	var cOpts *C.simvec_search_options_t
	if opts != nil {
		cOpts = &C.simvec_search_options_t{
			struct_size:         C.uint32_t(unsafe.Sizeof(C.simvec_search_options_t{})),
			abi_version:         C.uint32_t(1),
			limit:               C.uint64_t(opts.Limit),
			offset:              C.uint64_t(opts.Offset),
			has_score_threshold: boolToInt(opts.HasScoreThreshold),
			score_threshold:     C.float(opts.ScoreThreshold),
			max_results:         C.uint64_t(opts.MaxResults),
			with_payload:        boolToInt(opts.WithPayload),
			with_vector:         boolToInt(opts.WithVector),
		}
	}
	var out *C.uint8_t
	var outLen C.uintptr_t
	code := C.simvec_search_packed(e.handle, cCollection, data, size, cOpts, cFilter, &out, &outLen)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	defer C.simvec_free_buffer(out, outLen)
	buf := C.GoBytes(unsafe.Pointer(out), C.int(outLen))
	return parsePacked(buf)
}

// Get fetches one point by id.
func (e *Engine) Get(collection, id string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cID := cString(id)
	defer C.free(unsafe.Pointer(cID))
	var out *C.char
	if err := e.fail(C.simvec_get(e.handle, cCollection, cID, &out)); err != nil {
		return nil, err
	}
	var point map[string]any
	if err := decodeText(out, &point); err != nil {
		return nil, err
	}
	return point, nil
}

// CountByFilter returns the number of live points matching a filter. Pure read.
func (e *Engine) CountByFilter(collection string, filter any) (uint64, error) {
	raw, err := jsonBytes(filter)
	if err != nil {
		return 0, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return 0, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cFilter := cString(string(raw))
	defer C.free(unsafe.Pointer(cFilter))
	var out C.uint64_t
	if err := e.fail(C.simvec_count_by_filter(e.handle, cCollection, cFilter, &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Count returns the number of live points in a collection.
func (e *Engine) Count(collection string) (uint64, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return 0, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.uint64_t
	if err := e.fail(C.simvec_count(e.handle, cCollection, &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// Scroll scans one page. A nil offset starts from the beginning.
func (e *Engine) Scroll(collection string, limit uint64, offset *string, withPayload, withVector bool) (*ScrollPage, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var cOffset *C.char
	if offset != nil {
		cOffset = cString(*offset)
		defer C.free(unsafe.Pointer(cOffset))
	}
	var out *C.char
	code := C.simvec_scroll(e.handle, cCollection, C.uint64_t(limit), cOffset, boolToInt(withPayload), boolToInt(withVector), &out)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	var page ScrollPage
	if err := decodeText(out, &page); err != nil {
		return nil, err
	}
	if page.Points == nil {
		page.Points = []map[string]any{}
	}
	return &page, nil
}

// ScrollByFilter scans one filtered page. Limit counts only matching points;
// page until an empty page because a short page does not imply exhaustion.
// A nil offset starts from the beginning.
func (e *Engine) ScrollByFilter(collection string, filter any, limit uint64, offset *string, withPayload, withVector bool) (*ScrollPage, error) {
	raw, err := jsonBytes(filter)
	if err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var cOffset *C.char
	if offset != nil {
		cOffset = cString(*offset)
		defer C.free(unsafe.Pointer(cOffset))
	}
	cFilter := cString(string(raw))
	defer C.free(unsafe.Pointer(cFilter))
	var out *C.char
	code := C.simvec_scroll_by_filter(e.handle, cCollection, C.uint64_t(limit), cOffset, cFilter, boolToInt(withPayload), boolToInt(withVector), &out)
	if err := e.fail(code); err != nil {
		return nil, err
	}
	var page ScrollPage
	if err := decodeText(out, &page); err != nil {
		return nil, err
	}
	if page.Points == nil {
		page.Points = []map[string]any{}
	}
	return &page, nil
}

// BuildIndex builds the vector index, reporting whether work was done.
func (e *Engine) BuildIndex(collection string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.int
	if err := e.fail(C.simvec_build_index(e.handle, cCollection, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// BuildQuantization builds quantization, reporting whether work was done.
func (e *Engine) BuildQuantization(collection string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.int
	if err := e.fail(C.simvec_build_quantization(e.handle, cCollection, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// HasIndex reports whether a vector index exists.
func (e *Engine) HasIndex(collection string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.int
	if err := e.fail(C.simvec_has_index(e.handle, cCollection, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// HasQuantization reports whether quantization exists.
func (e *Engine) HasQuantization(collection string) (bool, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return false, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.int
	if err := e.fail(C.simvec_has_quantization(e.handle, cCollection, &out)); err != nil {
		return false, err
	}
	return out != 0, nil
}

// DropIndex drops the vector index.
func (e *Engine) DropIndex(collection string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	return e.fail(C.simvec_drop_index(e.handle, cCollection))
}

// DropPublishedIndex drops the published index only.
func (e *Engine) DropPublishedIndex(collection string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	return e.fail(C.simvec_drop_published_index(e.handle, cCollection))
}

// Compact reclaims deleted points, returning the live count.
func (e *Engine) Compact(collection string) (uint64, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return 0, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out C.uint64_t
	if err := e.fail(C.simvec_compact(e.handle, cCollection, &out)); err != nil {
		return 0, err
	}
	return uint64(out), nil
}

// DrainPending waits for queued maintenance work on a collection.
func (e *Engine) DrainPending(collection string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	return e.fail(C.simvec_drain_pending(e.handle, cCollection))
}

// CollectionMetrics returns the metrics snapshot of a collection.
func (e *Engine) CollectionMetrics(collection string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out *C.char
	if err := e.fail(C.simvec_collection_metrics(e.handle, cCollection, &out)); err != nil {
		return nil, err
	}
	var metrics map[string]any
	if err := decodeText(out, &metrics); err != nil {
		return nil, err
	}
	return metrics, nil
}

// MaintenanceStatus returns the per-segment durability state of a collection.
func (e *Engine) MaintenanceStatus(collection string) (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out *C.char
	if err := e.fail(C.simvec_maintenance_status(e.handle, cCollection, &out)); err != nil {
		return nil, err
	}
	var status map[string]any
	if err := decodeText(out, &status); err != nil {
		return nil, err
	}
	return status, nil
}

// Health returns the engine health snapshot.
func (e *Engine) Health() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_health(e.handle, &out)); err != nil {
		return nil, err
	}
	var health map[string]any
	if err := decodeText(out, &health); err != nil {
		return nil, err
	}
	return health, nil
}

// EngineInfo returns engine identity and capability information.
func (e *Engine) EngineInfo() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_engine_info(e.handle, &out)); err != nil {
		return nil, err
	}
	var info map[string]any
	if err := decodeText(out, &info); err != nil {
		return nil, err
	}
	return info, nil
}

// ProcessMetrics returns the engine-level process gauges: stats-window
// anchor, maintenance queue depth, page faults and root-filesystem disk
// usage (unix only).
func (e *Engine) ProcessMetrics() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_process_metrics(e.handle, &out)); err != nil {
		return nil, err
	}
	var metrics map[string]any
	if err := decodeText(out, &metrics); err != nil {
		return nil, err
	}
	return metrics, nil
}

// CollectionMetricsOpenMetrics renders one collection's metrics as
// OpenMetrics text.
func (e *Engine) CollectionMetricsOpenMetrics(collection string) (string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return "", newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	var out *C.char
	if err := e.fail(C.simvec_collection_metrics_openmetrics(e.handle, cCollection, &out)); err != nil {
		return "", err
	}
	return takeString(out), nil
}

// ProcessMetricsOpenMetrics renders engine-level process metrics as
// OpenMetrics text.
func (e *Engine) ProcessMetricsOpenMetrics() (string, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return "", newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_process_metrics_openmetrics(e.handle, &out)); err != nil {
		return "", err
	}
	return takeString(out), nil
}

// ResetMetrics zeroes a collection's operational metrics and restarts its
// stats window.
func (e *Engine) ResetMetrics(collection string) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	return e.fail(C.simvec_collection_reset_metrics(e.handle, cCollection))
}

// SearchStats runs one query and returns its execution stats (serving
// path, probe counts, retries) without building result payloads.
func (e *Engine) SearchStats(collection string, query any) (map[string]any, error) {
	raw, err := jsonBytes(query)
	if err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	cCollection := cString(collection)
	defer C.free(unsafe.Pointer(cCollection))
	cQuery := cString(string(raw))
	defer C.free(unsafe.Pointer(cQuery))
	var out *C.char
	if err := e.fail(C.simvec_collection_search_stats(e.handle, cCollection, cQuery, &out)); err != nil {
		return nil, err
	}
	var stats map[string]any
	if err := decodeText(out, &stats); err != nil {
		return nil, err
	}
	return stats, nil
}

// RunMaintenanceSweep runs a global maintenance sweep.
func (e *Engine) RunMaintenanceSweep() error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	return e.fail(C.simvec_run_maintenance_sweep(e.handle))
}

// SetDefaultHnswConfig sets the engine-wide default HNSW config.
func (e *Engine) SetDefaultHnswConfig(config any) error {
	raw, err := jsonBytes(config)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cConfig := cString(string(raw))
	defer C.free(unsafe.Pointer(cConfig))
	return e.fail(C.simvec_set_default_hnsw_config(e.handle, cConfig))
}

// GetDefaultHnswConfig returns the engine-wide default HNSW config, or nil when unset.
func (e *Engine) GetDefaultHnswConfig() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_get_default_hnsw_config(e.handle, &out)); err != nil {
		return nil, err
	}
	var config map[string]any
	if err := decodeText(out, &config); err != nil {
		return nil, err
	}
	return config, nil
}

// SetDefaultIvfConfig sets the engine-wide default IVF config.
func (e *Engine) SetDefaultIvfConfig(config any) error {
	raw, err := jsonBytes(config)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cConfig := cString(string(raw))
	defer C.free(unsafe.Pointer(cConfig))
	return e.fail(C.simvec_set_default_ivf_config(e.handle, cConfig))
}

// GetDefaultIvfConfig returns the engine-wide default IVF config, or nil when unset.
func (e *Engine) GetDefaultIvfConfig() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_get_default_ivf_config(e.handle, &out)); err != nil {
		return nil, err
	}
	var config map[string]any
	if err := decodeText(out, &config); err != nil {
		return nil, err
	}
	return config, nil
}

// SetDefaultQuantizationConfig sets the engine-wide default quantization config.
func (e *Engine) SetDefaultQuantizationConfig(config any) error {
	raw, err := jsonBytes(config)
	if err != nil {
		return err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return newError(CodeMisuse, "engine is closed")
	}
	cConfig := cString(string(raw))
	defer C.free(unsafe.Pointer(cConfig))
	return e.fail(C.simvec_set_default_quantization_config(e.handle, cConfig))
}

// GetDefaultQuantizationConfig returns the engine-wide default quantization config, or nil when unset.
func (e *Engine) GetDefaultQuantizationConfig() (map[string]any, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, newError(CodeMisuse, "engine is closed")
	}
	var out *C.char
	if err := e.fail(C.simvec_get_default_quantization_config(e.handle, &out)); err != nil {
		return nil, err
	}
	var config map[string]any
	if err := decodeText(out, &config); err != nil {
		return nil, err
	}
	return config, nil
}
