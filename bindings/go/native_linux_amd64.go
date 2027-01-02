//go:build linux && amd64

package simvec

/*
#cgo LDFLAGS: -L${SRCDIR}/native/linux-x86_64 -L${SRCDIR}/../../target/debug -L${SRCDIR}/../../target/release -lsimvec -Wl,-rpath,${SRCDIR}/native/linux-x86_64 -Wl,-rpath,${SRCDIR}/../../target/debug -Wl,-rpath,${SRCDIR}/../../target/release -lm -ldl -lpthread
*/
import "C"
