package io.simvec;

/** Memory exhaustion reported by the engine. */
public class NoMemoryError extends SimvecError {
    public NoMemoryError(int code, String message) {
        super(code, message);
    }
}
