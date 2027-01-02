//go:build darwin && amd64

package simvec

/*
#cgo LDFLAGS: -L${SRCDIR}/native/macos-x86_64 -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -lsimvec -Wl,-rpath,${SRCDIR}/native/macos-x86_64 -Wl,-rpath,${SRCDIR}/../../target/debug -Wl,-rpath,${SRCDIR}/../../target/release -liconv -framework Security -framework CoreFoundation
*/
import "C"
