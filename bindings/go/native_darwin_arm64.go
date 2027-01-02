//go:build darwin && arm64

package simvec

/*
#cgo LDFLAGS: -L${SRCDIR}/native/macos-arm64 -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -lsimvec -Wl,-rpath,${SRCDIR}/native/macos-arm64 -Wl,-rpath,${SRCDIR}/../../target/debug -Wl,-rpath,${SRCDIR}/../../target/release -liconv -framework Security -framework CoreFoundation
*/
import "C"
