package io.simvec;

/** An I/O failure reported by the engine. */
public class IoError extends SimvecError {
    public IoError(int code, String message) {
        super(code, message);
    }
}
