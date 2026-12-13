//! C API round-trip coverage: misuse guards and a full lifecycle.

use std::ffi::{c_char, c_int, CStr, CString};
use std::ptr;

use super::error::simvec_error_code_t;
use super::types::simvec_engine_t;
use super::{collections, engine, maintenance, read, write};

const OK: c_int = simvec_error_code_t::SIMVEC_OK as c_int;
const MISUSE: c_int = simvec_error_code_t::SIMVEC_MISUSE as c_int;
const NOTFOUND: c_int = simvec_error_code_t::SIMVEC_NOTFOUND as c_int;
const ERROR: c_int = simvec_error_code_t::SIMVEC_ERROR as c_int;
const INVALID_CONFIG: c_int = simvec_error_code_t::SIMVEC_INVALID_CONFIG as c_int;

mod lifecycle;
mod maintenance_status;
mod misuse;
mod named;
mod observability;
mod search;
mod snapshot;

fn _assert_send_sync() {
    fn bound<T: Send + Sync>() {}
    bound::<crate::LocalVectorEngine>();
}

fn cstr(text: &str) -> CString {
    CString::new(text).expect("test string")
}

unsafe fn take_string(out: *mut c_char) -> String {
    assert!(!out.is_null());
    let owned = CStr::from_ptr(out).to_string_lossy().into_owned();
    engine::simvec_free_string(out);
    owned
}

unsafe fn open_engine() -> *mut simvec_engine_t {
    let dir = tempfile::tempdir().expect("tempdir");
    // The engine takes over the directory contents, so detach the tempdir
    // from cleanup for the life of the test process.
    let root = dir.path().join("engine");
    std::mem::forget(dir);
    let path = cstr(&root.to_string_lossy());
    let mut handle: *mut simvec_engine_t = ptr::null_mut();
    assert_eq!(engine::simvec_open(path.as_ptr(), &mut handle), OK);
    assert!(!handle.is_null());
    handle
}

unsafe fn close_engine(handle: *mut simvec_engine_t) {
    assert_eq!(engine::simvec_close(handle), OK);
}
