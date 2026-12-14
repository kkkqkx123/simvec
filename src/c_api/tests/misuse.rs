use super::*;

#[test]
fn null_arguments_report_misuse() {
    unsafe {
        assert_eq!(engine::simvec_open(ptr::null(), ptr::null_mut()), MISUSE);
        assert_eq!(engine::simvec_close(ptr::null_mut()), MISUSE);
        engine::simvec_free_string(ptr::null_mut());
        assert_eq!(engine::simvec_errcode(ptr::null_mut()), MISUSE);
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_search(ptr::null_mut(), ptr::null(), ptr::null(), &mut out),
            MISUSE
        );
        assert!(out.is_null());
        engine::simvec_free_buffer(ptr::null_mut(), 0);
        let mut packed: *mut u8 = ptr::null_mut();
        let mut packed_len: usize = 0;
        assert_eq!(
            read::simvec_search_packed(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                &mut packed,
                &mut packed_len,
            ),
            MISUSE
        );
        assert!(packed.is_null());
        assert_eq!(
            collections::simvec_list_collections(ptr::null_mut(), ptr::null_mut()),
            MISUSE
        );
        assert_eq!(
            write::simvec_upsert(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null()
            ),
            MISUSE
        );
    }
}

#[test]
fn invalid_json_reports_misuse() {
    unsafe {
        let handle = open_engine();
        let name = cstr("docs");
        let bad = cstr("{not json");
        assert_eq!(
            collections::simvec_create_collection(handle, name.as_ptr(), bad.as_ptr()),
            MISUSE
        );
        let bad_query = cstr("[1,2");
        let mut out: *mut c_char = ptr::null_mut();
        assert_eq!(
            read::simvec_search(handle, name.as_ptr(), bad_query.as_ptr(), &mut out),
            MISUSE
        );
        assert!(out.is_null());
        let bad_tier = cstr("{not json");
        assert_eq!(
            collections::simvec_update_index_and_quantization(
                handle,
                name.as_ptr(),
                bad_tier.as_ptr()
            ),
            MISUSE
        );
        close_engine(handle);
    }
}
