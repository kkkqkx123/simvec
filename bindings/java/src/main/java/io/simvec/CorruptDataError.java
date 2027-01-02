package io.simvec;

/** Corrupt persisted data was encountered. */
public class CorruptDataError extends SimvecError {
    public CorruptDataError(int code, String message) {
        super(code, message);
    }
}
