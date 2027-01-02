# tools/ci — prebuilt native packaging

This directory contains the scripts that build `libsimvec` once per platform
and embed it into the Python wheel, npm package, Go module bundle, Java jar
and R source package. The design analysis lives in
`docs/plan/prebuilt-native-packaging.md`.

## Scripts

| Script | Purpose |
|---|---|
| `common.sh` | Platform-key, Rust target, library name and wheel-tag helpers shared by all scripts. |
| `build_native.sh [platform]` | `cargo build --features c_api` (release by default) and stage the cdylib + staticlib under `dist/native/<platform>/` with `metadata.env`. |
| `build_jni.sh [platform]` | Build the self-contained JNI bridge (Rust staticlib linked in) into the same artifact directory. Needs a JDK. |
| `verify_headers.sh` | Ensure the headers vendored in `bindings/go/include/` and `bindings/r/src/` match `include/simvec.h`. |
| `package_python.py` | Build one platform-tagged wheel per staged artifact; works with the Python standard library only. |
| `package_js.sh` | Assemble a universal npm tarball with `native/<platform>/` embedded. |
| `package_java.sh` | Assemble a universal jar with JNI bridges under `io/simvec/native/<platform>/`. |
| `package_go.sh` | Assemble a Go module bundle with `native/<platform>/libsimvec.a` embedded and run a cgo test against the host platform. |
| `package_r.sh` | Assemble a universal R source package with `inst/libs/<platform>/libsimvec.a` embedded. |

## Typical local flow (Linux/macOS)

```sh
# release build; use SIMVEC_PROFILE=debug for a faster iteration
tools/ci/build_native.sh
# requires JAVA_HOME or javac on PATH
tools/ci/build_jni.sh

tools/ci/package_python.py
tools/ci/package_js.sh
tools/ci/package_go.sh
# requires Maven / R
tools/ci/package_java.sh
tools/ci/package_r.sh
```

Outputs land under `dist/native/<platform-key>/` and
`dist/packages/{python,js,java,go,r}/`. Both `dist/` and staged native
directories are generated (ignored by git); only the vendored headers are
committed.

## Environment knobs

- `SIMVEC_PROFILE=release|debug` (default `release`)
- `SIMVEC_RUST_TARGET=<triple>` overrides the target mapped from the platform key
- `SIMVEC_JNI_STATIC=0` builds a dynamic JNI bridge instead of the default static one
- `SIMVEC_STRIP=0` disables post-build `strip`
- `SIMVEC_WHEEL_TAG=<tag>` overrides the PEP 600 / wheel platform tag
- `SIMVEC_ARTIFACTS_DIR=<dir>` lets packaging scripts consume a downloaded artifact directory
- `SIMVEC_GO_TEST=0` skips the host-side `go test` during Go packaging

The GitHub Actions workflow `.github/workflows/bindings-release.yml` runs the
same scripts on the five-platform matrix and combines the artifacts in an
`assemble` job.
