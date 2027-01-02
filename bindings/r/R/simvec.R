tostring <- function(x, what) {
  if (is.null(x)) {
    return(NULL)
  }
  if (length(x) != 1L || is.na(x)) {
    stop_simvec(20L, sprintf("%s must be a non-missing single string", what))
  }
  as.character(x)
}

to_json_or_null <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null", digits = NA))
}

from_json <- function(text) {
  jsonlite::fromJSON(text, simplifyVector = FALSE, simplifyDataFrame = FALSE,
    simplifyMatrix = FALSE)
}

check_engine <- function(engine) {
  if (!inherits(engine, "simvec_engine") || is.null(engine$ptr)) {
    stop_simvec(20L, "engine is closed")
  }
  engine
}

#' Open the engine rooted at a directory.
#'
#' `storage` optionally carries engine-level `StorageConfig` overrides as a
#' named list or a JSON string; `NULL` uses the default storage config.
#' The caller keeps the binding and libsimvec from the same checkout.
#' @export
simvec_open <- function(path, storage = NULL) {
  path <- tostring(path, "path")
  if (is.null(storage)) {
    res <- .Call(C_simvec_open, path)
  } else {
    storage_json <- if (is.character(storage) && length(storage) == 1L && !is.na(storage)) {
      as.character(storage)
    } else {
      to_json_or_null(storage)
    }
    res <- .Call(C_simvec_open_with_storage, path, storage_json)
  }
  if (as.integer(res$code) != 0L) {
    stop_simvec(res$code, res$errmsg)
  }
  engine <- new.env(parent = emptyenv())
  engine$ptr <- res$payload
  class(engine) <- "simvec_engine"
  reg.finalizer(engine, function(e) {
    tryCatch(simvec_close(e), error = function(unused) NULL)
  }, onexit = TRUE)
  engine
}

#' Close the engine; safe to call more than once.
#' @export
simvec_close <- function(engine) {
  if (!inherits(engine, "simvec_engine") || is.null(engine$ptr)) {
    return(invisible(FALSE))
  }
  res <- .Call(C_simvec_close, engine$ptr)
  engine$ptr <- NULL
  if (as.integer(res$code) != 0L) {
    stop_simvec(res$code, res$errmsg)
  }
  invisible(TRUE)
}

#' Whether the engine has been closed.
#' @export
simvec_closed <- function(engine) {
  if (!inherits(engine, "simvec_engine") || is.null(engine$ptr)) {
    return(TRUE)
  }
  isTRUE(.Call(C_simvec_closed, engine$ptr)$payload)
}

#' Most recent status code recorded on the native handle.
#' @export
simvec_last_code <- function(engine) {
  if (!inherits(engine, "simvec_engine") || is.null(engine$ptr)) {
    return(20L)
  }
  as.integer(.Call(C_simvec_last_code, engine$ptr)$payload)
}

#' Most recent error text recorded on the native handle.
#' @export
simvec_last_message <- function(engine) {
  if (!inherits(engine, "simvec_engine") || is.null(engine$ptr)) {
    return("engine is closed")
  }
  .Call(C_simvec_last_message, engine$ptr)$payload
}

#' Engine health snapshot.
#' @export
simvec_health <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_health, engine$ptr)
  from_json(payload_or_raise(res))
}

#' Engine identity and capability information.
#' @export
simvec_engine_info <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_engine_info, engine$ptr)
  from_json(payload_or_raise(res))
}

#' @export
simvec_create_collection <- function(engine, name, config = NULL) {
  check_engine(engine)
  res <- .Call(C_simvec_create_collection, engine$ptr,
    tostring(name, "name"), to_json_or_null(config))
  raise_if_failed(res)
}

#' @export
simvec_delete_collection <- function(engine, name) {
  check_engine(engine)
  res <- .Call(C_simvec_delete_collection, engine$ptr, tostring(name, "name"))
  raise_if_failed(res)
}

#' @export
simvec_collection_exists <- function(engine, name) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_exists, engine$ptr, tostring(name, "name"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_list_collections <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_list_collections, engine$ptr)
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(character())
  }
  as.character(out)
}

#' @export
simvec_collection_info <- function(engine, name) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_info, engine$ptr, tostring(name, "name"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_collection_config <- function(engine, name) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_config, engine$ptr, tostring(name, "name"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_update_index_and_quantization <- function(engine, collection, config) {
  check_engine(engine)
  res <- .Call(C_simvec_update_index_and_quantization, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(config))
  raise_if_failed(res)
}

#' @export
simvec_upsert <- function(engine, collection, id, vector, payload = NULL) {
  check_engine(engine)
  res <- .Call(C_simvec_upsert, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    as.numeric(vector), to_json_or_null(payload))
  raise_if_failed(res)
}

#' @export
simvec_upsert_batch <- function(engine, collection, points) {
  check_engine(engine)
  res <- .Call(C_simvec_upsert_batch, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(points))
  raise_if_failed(res)
}

#' @export
simvec_upsert_batch_raw <- function(engine, collection, ids, vectors, dim) {
  check_engine(engine)
  flat <- as.numeric(vectors)
  res <- .Call(C_simvec_upsert_batch_raw, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(as.list(as.character(ids))),
    flat, as.numeric(dim))
  raise_if_failed(res)
}

#' @export
simvec_set_bulk_loading <- function(engine, collection, enabled) {
  check_engine(engine)
  res <- .Call(C_simvec_set_bulk_loading, engine$ptr,
    tostring(collection, "collection"), isTRUE(enabled))
  raise_if_failed(res)
}

#' @export
simvec_delete <- function(engine, collection, id) {
  check_engine(engine)
  res <- .Call(C_simvec_delete, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"))
  raise_if_failed(res)
}

#' @export
simvec_delete_batch <- function(engine, collection, ids) {
  check_engine(engine)
  res <- .Call(C_simvec_delete_batch, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(as.list(as.character(ids))))
  raise_if_failed(res)
}

#' @export
simvec_delete_by_filter <- function(engine, collection, filter) {
  check_engine(engine)
  res <- .Call(C_simvec_delete_by_filter, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(filter))
  as.numeric(payload_or_raise(res))
}

#' @export
simvec_set_payload <- function(engine, collection, id, payload) {
  check_engine(engine)
  res <- .Call(C_simvec_set_payload, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    to_json_or_null(payload))
  raise_if_failed(res)
}

#' @export
simvec_merge_payload <- function(engine, collection, id, fields) {
  check_engine(engine)
  res <- .Call(C_simvec_merge_payload, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    to_json_or_null(fields))
  raise_if_failed(res)
}

#' @export
simvec_delete_payload_keys <- function(engine, collection, id, keys) {
  check_engine(engine)
  res <- .Call(C_simvec_delete_payload_keys, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    to_json_or_null(as.list(as.character(keys))))
  raise_if_failed(res)
}

#' @export
simvec_set_payload_field <- function(engine, collection, id, key, value) {
  check_engine(engine)
  res <- .Call(C_simvec_set_payload_field, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    tostring(key, "key"), to_json_or_null(value))
  raise_if_failed(res)
}

#' @export
simvec_apply_txn <- function(engine, ops) {
  check_engine(engine)
  res <- .Call(C_simvec_apply_txn, engine$ptr, to_json_or_null(ops))
  raise_if_failed(res)
}

#' @export
simvec_update_named_vectors <- function(engine, collection, id, vectors) {
  check_engine(engine)
  res <- .Call(C_simvec_update_named_vectors, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"),
    to_json_or_null(vectors))
  raise_if_failed(res)
}

#' @export
simvec_create_payload_index <- function(engine, collection, field, schema) {
  check_engine(engine)
  res <- .Call(C_simvec_create_payload_index, engine$ptr,
    tostring(collection, "collection"), tostring(field, "field"),
    tostring(schema, "schema"))
  raise_if_failed(res)
}

#' @export
simvec_delete_payload_index <- function(engine, collection, field) {
  check_engine(engine)
  res <- .Call(C_simvec_delete_payload_index, engine$ptr,
    tostring(collection, "collection"), tostring(field, "field"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_list_payload_indexes <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_list_payload_indexes, engine$ptr,
    tostring(collection, "collection"))
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(list())
  }
  out
}

#' @export
simvec_search <- function(engine, collection, query) {
  check_engine(engine)
  res <- .Call(C_simvec_search, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(query))
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(list())
  }
  out
}

#' @export
simvec_search_vector <- function(engine, collection, vector, limit, filter = NULL,
                                 score_threshold = -1, with_payload = TRUE,
                                 with_vector = FALSE) {
  check_engine(engine)
  res <- .Call(C_simvec_search_vector, engine$ptr,
    tostring(collection, "collection"), as.numeric(vector), as.numeric(limit),
    to_json_or_null(filter), as.numeric(score_threshold),
    isTRUE(with_payload), isTRUE(with_vector))
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(list())
  }
  out
}

#' @export
simvec_search_vector_ex <- function(engine, collection, vector, limit = 10, offset = 0,
                                    has_score_threshold = FALSE, score_threshold = 0,
                                    max_results = 0, with_payload = TRUE,
                                    with_vector = FALSE, filter = NULL) {
  check_engine(engine)
  res <- .Call(C_simvec_search_vector_ex, engine$ptr,
    tostring(collection, "collection"), as.numeric(vector),
    as.numeric(limit), as.numeric(offset), isTRUE(has_score_threshold),
    as.numeric(score_threshold), as.numeric(max_results),
    isTRUE(with_payload), isTRUE(with_vector), to_json_or_null(filter))
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(list())
  }
  out
}

#' @export
simvec_search_vector_packed <- function(engine, collection, vector, limit = 10,
                                      filter = NULL, score_threshold = -1,
                                      with_vector = FALSE) {
  simvec_search_vector_packed_ex(engine, collection, vector, limit = limit,
    offset = 0, has_score_threshold = score_threshold >= 0,
    score_threshold = score_threshold, max_results = 0,
    with_vector = with_vector, filter = filter)
}

#' @export
simvec_search_vector_packed_ex <- function(engine, collection, vector, limit = 10,
                                           offset = 0, has_score_threshold = FALSE,
                                           score_threshold = 0, max_results = 0,
                                           with_vector = FALSE, filter = NULL) {
  check_engine(engine)
  res <- .Call(C_simvec_search_packed, engine$ptr,
    tostring(collection, "collection"), as.numeric(vector),
    as.numeric(limit), as.numeric(offset), isTRUE(has_score_threshold),
    as.numeric(score_threshold), as.numeric(max_results),
    to_json_or_null(filter), isTRUE(with_vector))
  raw <- payload_or_raise(res)
  parse_packed_buffer(raw)
}

#' Named-space data search convenience wrapper.
#' @export
simvec_search_named <- function(engine, collection, space, data, limit = 10, ...) {
  query <- list(
    vectors = list(list(space = tostring(space, "space"), data = data)),
    limit = limit
  )
  extra <- list(...)
  if (length(extra) > 0L) {
    query <- c(query, extra)
  }
  simvec_search(engine, collection, query)
}

#' Sparse single-space search convenience wrapper.
#' @export
simvec_search_sparse <- function(engine, collection, indices, values, limit = 10, ...) {
  data <- list(Sparse = list(
    indices = I(as.integer(indices)),
    values = I(as.numeric(values))
  ))
  query <- list(
    vectors = list(list(space = "", data = data)),
    limit = limit
  )
  extra <- list(...)
  if (length(extra) > 0L) {
    query <- c(query, extra)
  }
  simvec_search(engine, collection, query)
}

parse_packed_buffer <- function(raw) {
  if (length(raw) < 40L) {
    stop_simvec(20L, "packed buffer shorter than header")
  }
  magic <- readBin(raw[1:4], "integer", size = 4, endian = "little")
  version <- readBin(raw[5:6], "integer", size = 2, endian = "little")
  flags <- readBin(raw[7:8], "integer", size = 2, endian = "little")
  total <- readBin(raw[9:16], "numeric", size = 8, endian = "little")
  count <- as.integer(readBin(raw[17:24], "numeric", size = 8, endian = "little"))
  dim <- as.integer(readBin(raw[25:32], "numeric", size = 8, endian = "little"))
  if (as.integer(magic) != 0x4B505653) {
    stop_simvec(20L, "packed buffer has bad magic")
  }
  if (as.integer(version) != 1L) {
    stop_simvec(20L, "unsupported packed buffer version")
  }
  if (as.numeric(total) != length(raw)) {
    stop_simvec(20L, "packed buffer length mismatch")
  }
  off <- 41L
  scores <- numeric(0)
  if (count > 0L) {
    scores <- readBin(raw[off:(off + 4 * count - 1)], "numeric", size = 4,
      n = count, endian = "little")
    off <- off + 4 * count
  }
  vectors <- NULL
  if (bitwAnd(as.integer(flags), 1L) != 0L) {
    if (count > 0L) {
      flat <- readBin(raw[off:(off + 4 * count * dim - 1)], "numeric", size = 4,
        n = count * dim, endian = "little")
      off <- off + 4 * count * dim
      vectors <- lapply(seq_len(count), function(row) {
        flat[((row - 1) * dim + 1):(row * dim)]
      })
    } else {
      vectors <- list()
    }
  }
  ids <- character(count)
  for (idx in seq_len(count)) {
    size <- as.integer(readBin(raw[off:(off + 7)], "numeric", size = 8, endian = "little"))
    off <- off + 8
    ids[idx] <- rawToChar(raw[off:(off + size - 1)])
    off <- off + size
  }
  list(ids = ids, scores = scores, vectors = vectors, dim = dim)
}

#' @export
simvec_get <- function(engine, collection, id) {
  check_engine(engine)
  res <- .Call(C_simvec_get, engine$ptr,
    tostring(collection, "collection"), tostring(id, "id"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_count <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_count, engine$ptr, tostring(collection, "collection"))
  as.numeric(payload_or_raise(res))
}

#' @export
simvec_count_by_filter <- function(engine, collection, filter) {
  check_engine(engine)
  res <- .Call(C_simvec_count_by_filter, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(filter))
  as.numeric(payload_or_raise(res))
}

#' @export
simvec_scroll <- function(engine, collection, limit, offset = NULL,
                          with_payload = TRUE, with_vector = FALSE) {
  check_engine(engine)
  res <- .Call(C_simvec_scroll, engine$ptr,
    tostring(collection, "collection"), as.numeric(limit),
    tostring(offset, "offset"), isTRUE(with_payload), isTRUE(with_vector))
  from_json(payload_or_raise(res))
}

#' @export
simvec_scroll_by_filter <- function(engine, collection, filter, limit, offset = NULL,
                                    with_payload = TRUE, with_vector = FALSE) {
  check_engine(engine)
  res <- .Call(C_simvec_scroll_by_filter, engine$ptr,
    tostring(collection, "collection"), as.numeric(limit),
    tostring(offset, "offset"), to_json_or_null(filter),
    isTRUE(with_payload), isTRUE(with_vector))
  from_json(payload_or_raise(res))
}

#' @export
simvec_build_index <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_build_index, engine$ptr,
    tostring(collection, "collection"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_build_quantization <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_build_quantization, engine$ptr,
    tostring(collection, "collection"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_has_index <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_has_index, engine$ptr,
    tostring(collection, "collection"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_has_quantization <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_has_quantization, engine$ptr,
    tostring(collection, "collection"))
  isTRUE(payload_or_raise(res))
}

#' @export
simvec_drop_index <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_drop_index, engine$ptr,
    tostring(collection, "collection"))
  raise_if_failed(res)
}

#' @export
simvec_drop_published_index <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_drop_published_index, engine$ptr,
    tostring(collection, "collection"))
  raise_if_failed(res)
}

#' @export
simvec_compact <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_compact, engine$ptr,
    tostring(collection, "collection"))
  as.numeric(payload_or_raise(res))
}

#' @export
simvec_drain_pending <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_drain_pending, engine$ptr,
    tostring(collection, "collection"))
  raise_if_failed(res)
}

#' @export
simvec_collection_metrics <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_metrics, engine$ptr,
    tostring(collection, "collection"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_maintenance_status <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_maintenance_status, engine$ptr,
    tostring(collection, "collection"))
  from_json(payload_or_raise(res))
}

#' Engine-level process gauges: window anchor, queue depth, page faults
#' and root-filesystem disk usage (unix only).
#' @export
simvec_process_metrics <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_process_metrics, engine$ptr)
  from_json(payload_or_raise(res))
}

#' Render one collection's metrics as OpenMetrics text.
#' @export
simvec_collection_metrics_openmetrics <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_metrics_openmetrics, engine$ptr,
    tostring(collection, "collection"))
  payload_or_raise(res)
}

#' Render engine-level process metrics as OpenMetrics text.
#' @export
simvec_process_metrics_openmetrics <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_process_metrics_openmetrics, engine$ptr)
  payload_or_raise(res)
}

#' Zero a collection's operational metrics and restart its stats window.
#' @export
simvec_reset_metrics <- function(engine, collection) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_reset_metrics, engine$ptr,
    tostring(collection, "collection"))
  raise_if_failed(res)
  invisible(NULL)
}

#' Run one query and return its execution stats (serving path, probe
#' counts, retries) without building result payloads.
#' @export
simvec_search_stats <- function(engine, collection, query) {
  check_engine(engine)
  res <- .Call(C_simvec_collection_search_stats, engine$ptr,
    tostring(collection, "collection"), to_json_or_null(query))
  from_json(payload_or_raise(res))
}

#' @export
simvec_run_maintenance_sweep <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_run_maintenance_sweep, engine$ptr)
  raise_if_failed(res)
}

#' @export
simvec_promote_temp_collection <- function(engine, live, temp, backup_suffix) {
  check_engine(engine)
  res <- .Call(C_simvec_promote_temp_collection, engine$ptr,
    tostring(live, "live"), tostring(temp, "temp"),
    tostring(backup_suffix, "backup_suffix"))
  raise_if_failed(res)
}

#' @export
simvec_restore_promote_backup <- function(engine, live) {
  check_engine(engine)
  res <- .Call(C_simvec_restore_promote_backup, engine$ptr,
    tostring(live, "live"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_list_temp_collections <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_list_temp_collections, engine$ptr)
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(character())
  }
  as.character(out)
}

#' @export
simvec_list_old_backups <- function(engine, live) {
  check_engine(engine)
  res <- .Call(C_simvec_list_old_backups, engine$ptr, tostring(live, "live"))
  out <- from_json(payload_or_raise(res))
  if (is.null(out)) {
    return(character())
  }
  as.character(out)
}

#' @export
#' @export
simvec_snapshot_collection <- function(engine, collection, dest) {
  check_engine(engine)
  res <- .Call(C_simvec_snapshot_collection, engine$ptr,
    tostring(collection, "collection"), tostring(dest, "dest"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_snapshot_collection_incremental <- function(engine, collection, base, dest) {
  check_engine(engine)
  res <- .Call(C_simvec_snapshot_collection_incremental, engine$ptr,
    tostring(collection, "collection"), tostring(base, "base"), tostring(dest, "dest"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_verify_snapshot <- function(engine, src) {
  check_engine(engine)
  res <- .Call(C_simvec_verify_snapshot, engine$ptr, tostring(src, "src"))
  from_json(payload_or_raise(res))
}

#' @export
simvec_restore_snapshot <- function(engine, src, dest) {
  check_engine(engine)
  res <- .Call(C_simvec_restore_snapshot, engine$ptr,
    tostring(src, "src"), tostring(dest, "dest"))
  raise_if_failed(res)
}

simvec_set_default_hnsw_config <- function(engine, config) {
  check_engine(engine)
  res <- .Call(C_simvec_set_default_hnsw_config, engine$ptr,
    to_json_or_null(config))
  raise_if_failed(res)
}

#' @export
simvec_get_default_hnsw_config <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_get_default_hnsw_config, engine$ptr)
  from_json(payload_or_raise(res))
}

#' @export
simvec_set_default_ivf_config <- function(engine, config) {
  check_engine(engine)
  res <- .Call(C_simvec_set_default_ivf_config, engine$ptr,
    to_json_or_null(config))
  raise_if_failed(res)
}

#' @export
simvec_get_default_ivf_config <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_get_default_ivf_config, engine$ptr)
  from_json(payload_or_raise(res))
}

#' @export
simvec_set_default_quantization_config <- function(engine, config) {
  check_engine(engine)
  res <- .Call(C_simvec_set_default_quantization_config, engine$ptr,
    to_json_or_null(config))
  raise_if_failed(res)
}

#' @export
simvec_get_default_quantization_config <- function(engine) {
  check_engine(engine)
  res <- .Call(C_simvec_get_default_quantization_config, engine$ptr)
  from_json(payload_or_raise(res))
}
