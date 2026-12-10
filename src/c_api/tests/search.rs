use super::*;

#[test]
fn missing_objects_report_not_found() {
    unsafe {
        let handle = open_engine();
        let name = cstr("ghost");
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            collections::simvec_collection_info(handle, name.as_ptr(), &mut out),
            NOTFOUND
        );
        assert!(out.is_null());
        let id = cstr("1");
        assert_eq!(
            read::simvec_get(handle, name.as_ptr(), id.as_ptr(), &mut out),
            NOTFOUND
        );
        assert!(out.is_null());
        let mut count: u64 = 0;
        assert_eq!(
            read::simvec_count(handle, name.as_ptr(), &mut count),
            NOTFOUND
        );
        close_engine(handle);
    }
}

#[test]
fn filtered_count_scroll_round_trip() {
    unsafe {
        let handle = open_engine();
        let name = cstr("docs");
        let config = cstr(r#"{"vector_size":4,"distance":"Cosine","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );
        for (id, version) in [("1", "v1"), ("2", "v1"), ("3", "v2")] {
            let id_c = cstr(id);
            let vector = [1.0f32, 0.0, 0.0, 0.0];
            let payload = cstr(&format!(r#"{{"version":"{version}"}}"#));
            assert_eq!(
                write::simvec_upsert(
                    handle,
                    name.as_ptr(),
                    id_c.as_ptr(),
                    vector.as_ptr(),
                    vector.len(),
                    payload.as_ptr()
                ),
                OK
            );
        }

        let filter = cstr(r#"{"must":[{"field":"version","condition":{"Match":{"value":"v1"}}}]}"#);
        let mut count: u64 = 0;
        assert_eq!(
            read::simvec_count_by_filter(handle, name.as_ptr(), filter.as_ptr(), &mut count),
            OK
        );
        assert_eq!(count, 2);

        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_scroll_by_filter(
                handle,
                name.as_ptr(),
                1,
                ptr::null(),
                filter.as_ptr(),
                1,
                0,
                &mut out
            ),
            OK
        );
        let first: serde_json::Value = serde_json::from_str(&take_string(out)).expect("first page");
        assert_eq!(
            first.get("points").map(|p| p.as_array().map(Vec::len)),
            Some(Some(1))
        );
        let cursor = first
            .get("next_offset")
            .and_then(|v| v.as_str())
            .expect("cursor");
        let cursor_c = cstr(cursor);
        let mut tail_out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_scroll_by_filter(
                handle,
                name.as_ptr(),
                10,
                cursor_c.as_ptr(),
                filter.as_ptr(),
                1,
                0,
                &mut tail_out
            ),
            OK
        );
        let tail: serde_json::Value =
            serde_json::from_str(&take_string(tail_out)).expect("tail page");
        assert_eq!(
            tail.get("points").map(|p| p.as_array().map(Vec::len)),
            Some(Some(1))
        );

        // Misuse: null out, null filter, malformed JSON.
        let mut bad_count: u64 = 0;
        assert_eq!(
            read::simvec_count_by_filter(handle, name.as_ptr(), ptr::null(), &mut bad_count),
            MISUSE
        );
        assert_eq!(
            read::simvec_count_by_filter(handle, name.as_ptr(), filter.as_ptr(), ptr::null_mut()),
            MISUSE
        );
        let bad = cstr("{not json");
        assert_eq!(
            read::simvec_count_by_filter(handle, name.as_ptr(), bad.as_ptr(), &mut bad_count),
            MISUSE
        );
        let mut bad_out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_scroll_by_filter(
                handle,
                name.as_ptr(),
                10,
                ptr::null(),
                bad.as_ptr(),
                1,
                0,
                &mut bad_out
            ),
            MISUSE
        );
        assert!(bad_out.is_null());

        // Not-found: unknown collection reports NOTFOUND for both entries.
        let ghost = cstr("ghost");
        assert_eq!(
            read::simvec_count_by_filter(handle, ghost.as_ptr(), filter.as_ptr(), &mut bad_count),
            NOTFOUND
        );
        let mut ghost_out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_scroll_by_filter(
                handle,
                ghost.as_ptr(),
                10,
                ptr::null(),
                filter.as_ptr(),
                1,
                0,
                &mut ghost_out
            ),
            NOTFOUND
        );
        assert!(ghost_out.is_null());

        assert_eq!(
            collections::simvec_delete_collection(handle, name.as_ptr()),
            OK
        );
        close_engine(handle);
    }
}

/// `simvec_search_vector_ex` makes "has a threshold" explicit, so a negative
/// bound in a Dot collection (public scores can be negative) is expressible,
/// `offset`/`max_results` are honored, and a short `struct_size` stays safe.
#[test]
fn c_api_search_options_test() {
    use crate::c_api::types::simvec_search_options_t;

    unsafe {
        let handle = open_engine();
        let name = cstr("opts");
        // Dot with an all-ones query and small positive vectors gives scores
        // that can be negative once a component is negative.
        let config = cstr(r#"{"vector_size":2,"distance":"Dot","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );
        for (id, v) in [("a", [1.0f32, 0.0]), ("b", [-0.25, 0.0]), ("c", [0.5, 0.0])] {
            let id_c = cstr(id);
            assert_eq!(
                write::simvec_upsert(
                    handle,
                    name.as_ptr(),
                    id_c.as_ptr(),
                    v.as_ptr(),
                    v.len(),
                    ptr::null()
                ),
                OK
            );
        }

        let query = [1.0f32, 0.0];
        let run = |opts: &simvec_search_options_t| -> serde_json::Value {
            let mut out: *mut c_char = ptr::null_mut();
            let code = read::simvec_search_vector_ex(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                opts,
                ptr::null(),
                &mut out,
            );
            assert_eq!(code, OK, "search_vector_ex must succeed");
            serde_json::from_str(&take_string(out)).unwrap()
        };

        // No threshold even though score_threshold is negative: nothing is
        // filtered, so all three points come back.
        let no_threshold = simvec_search_options_t {
            has_score_threshold: 0,
            score_threshold: -1.0,
            limit: 10,
            ..Default::default()
        };
        let all = run(&no_threshold);
        assert_eq!(
            all.as_array().map(Vec::len),
            Some(3),
            "has=0 disables the bound"
        );

        // A negative threshold that actually excludes the -0.25 point.
        let with_threshold = simvec_search_options_t {
            has_score_threshold: 1,
            score_threshold: -0.1,
            limit: 10,
            ..Default::default()
        };
        let filtered = run(&with_threshold);
        let filtered: Vec<&serde_json::Value> = filtered
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["score"].as_f64().unwrap() >= -0.1)
            .collect();
        assert_eq!(filtered.len(), 2, "negative bound keeps only a and c");

        // offset skips the top hit.
        let paged = simvec_search_options_t {
            limit: 10,
            offset: 1,
            ..Default::default()
        };
        assert_eq!(run(&paged).as_array().map(Vec::len), Some(2));

        // max_results caps the result set (Range path).
        let capped = simvec_search_options_t {
            limit: 10,
            max_results: 1,
            ..Default::default()
        };
        assert_eq!(run(&capped).as_array().map(Vec::len), Some(1));

        // A short struct_size must not crash and must use defaults for the
        // fields it does not cover (first two fields only).
        let short = simvec_search_options_t {
            struct_size: (std::mem::offset_of!(simvec_search_options_t, limit)) as u32,
            ..Default::default()
        };
        let short_code = {
            let mut out: *mut c_char = ptr::null_mut();
            read::simvec_search_vector_ex(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                &short,
                ptr::null(),
                &mut out,
            )
        };
        assert_eq!(short_code, OK, "short struct_size must stay safe");

        // The legacy symbol keeps its "negative = off" behaviour.
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_search_vector(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                10,
                ptr::null(),
                -1.0,
                0,
                0,
                &mut out,
            ),
            OK
        );
        let legacy: serde_json::Value = serde_json::from_str(&take_string(out)).unwrap();
        assert_eq!(legacy.as_array().map(Vec::len), Some(3));

        close_engine(handle);
    }
}

#[test]
fn packed_search_round_trip() {
    use crate::c_api::types::simvec_search_options_t;

    #[derive(serde::Deserialize)]
    struct PackedJsonHit {
        id: serde_json::Value,
        score: f32,
    }

    unsafe fn take_packed(out: *mut u8, len: usize) -> Vec<u8> {
        assert!(!out.is_null());
        let owned = std::slice::from_raw_parts(out, len).to_vec();
        engine::simvec_free_buffer(out, len);
        owned
    }

    fn le_u32(raw: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
    }
    fn le_u64(raw: &[u8], at: usize) -> u64 {
        u64::from_le_bytes([
            raw[at],
            raw[at + 1],
            raw[at + 2],
            raw[at + 3],
            raw[at + 4],
            raw[at + 5],
            raw[at + 6],
            raw[at + 7],
        ])
    }
    fn le_u16(raw: &[u8], at: usize) -> u16 {
        u16::from_le_bytes([raw[at], raw[at + 1]])
    }

    unsafe {
        let handle = open_engine();
        let name = cstr("docs");
        let config = cstr(r#"{"vector_size":4,"distance":"Cosine","index":"Flat"}"#);
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), config.as_ptr()),
            OK
        );
        for (id, vector) in [
            ("7", [1.0f32, 0.0, 0.0, 0.0]),
            ("8", [0.0f32, 1.0, 0.0, 0.0]),
        ] {
            let id_c = cstr(id);
            assert_eq!(
                write::simvec_upsert(
                    handle,
                    name.as_ptr(),
                    id_c.as_ptr(),
                    vector.as_ptr(),
                    vector.len(),
                    ptr::null(),
                ),
                OK
            );
        }

        let query = [1.0f32, 0.0, 0.0, 0.0];
        let opts = simvec_search_options_t {
            limit: 10,
            with_payload: 0,
            with_vector: 1,
            ..Default::default()
        };
        let mut out: *mut u8 = ptr::null_mut();
        let mut out_len: usize = 0;
        assert_eq!(
            read::simvec_search_packed(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                &opts,
                ptr::null(),
                &mut out,
                &mut out_len,
            ),
            OK
        );
        let raw = take_packed(out, out_len);
        assert_eq!(le_u32(&raw, 0), u32::from_le_bytes(*b"SVPK"));
        assert_eq!(le_u16(&raw, 4), 1);
        assert_eq!(le_u16(&raw, 6) & 0x0001, 0x0001);
        assert_eq!(le_u64(&raw, 8) as usize, raw.len());
        assert_eq!(le_u64(&raw, 16), 2);
        assert_eq!(le_u64(&raw, 24), 4);
        assert_eq!(
            le_u32(&raw, 32),
            crate::checksum::hash(&raw[40..]),
            "crc must cover the body"
        );
        let scores: Vec<f32> = (0..2)
            .map(|i| {
                f32::from_le_bytes([
                    raw[40 + i * 4],
                    raw[41 + i * 4],
                    raw[42 + i * 4],
                    raw[43 + i * 4],
                ])
            })
            .collect();
        let vectors: Vec<f32> = (0..8)
            .map(|i| {
                let at = 48 + i * 4;
                f32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
            })
            .collect();
        assert_eq!(vectors, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut at = 48 + 32;
        let mut ids = Vec::new();
        for _ in 0..2 {
            let len = le_u64(&raw, at) as usize;
            at += 8;
            ids.push(std::str::from_utf8(&raw[at..at + len]).unwrap().to_string());
            at += len;
        }
        assert_eq!(at, raw.len(), "buffer must be exactly consumed");
        assert_eq!(ids, vec!["7".to_string(), "8".to_string()]);

        // The JSON channel must agree bit-for-bit on ids and scores.
        let mut json_out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_search_vector(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                10,
                ptr::null(),
                -1.0,
                0,
                1,
                &mut json_out,
            ),
            OK
        );
        let jhits: Vec<PackedJsonHit> =
            serde_json::from_str(&take_string(json_out)).expect("search results");
        assert_eq!(jhits.len(), 2);
        for (i, jhit) in jhits.iter().enumerate() {
            let json_id = match &jhit.id {
                serde_json::Value::Number(n) => n.to_string(),
                serde_json::Value::String(s) => s.clone(),
                other => panic!("unexpected id shape {other}"),
            };
            assert_eq!(json_id, ids[i]);
            assert_eq!(
                jhit.score.to_bits(),
                scores[i].to_bits(),
                "packed and JSON scores must match bit-for-bit"
            );
        }

        // Payload echo is rejected on the packed entry, with no output.
        let payload_opts = simvec_search_options_t {
            limit: 10,
            with_payload: 1,
            with_vector: 1,
            ..Default::default()
        };
        let mut bad_out: *mut u8 = ptr::null_mut();
        let mut bad_len: usize = 0;
        assert_eq!(
            read::simvec_search_packed(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                &payload_opts,
                ptr::null(),
                &mut bad_out,
                &mut bad_len,
            ),
            INVALID_CONFIG
        );
        assert!(bad_out.is_null());

        // Null out pointers report misuse.
        let mut len_only: usize = 0;
        assert_eq!(
            read::simvec_search_packed(
                handle,
                name.as_ptr(),
                query.as_ptr(),
                query.len(),
                &opts,
                ptr::null(),
                ptr::null_mut(),
                &mut len_only,
            ),
            ERROR
        );

        close_engine(handle);
    }
}
