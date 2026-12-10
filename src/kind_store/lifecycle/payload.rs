//! Split out of the kind-store lifecycle.

use super::*;

impl KindStore {
    pub(super) fn load_payload(&self, blob: Option<BlobRef>) -> Result<Option<Payload>> {
        let Some(blob) = blob else {
            return Ok(None);
        };
        let payloads_guard = self.payloads.load();
        let reader = payloads_guard.reader();
        let bytes = reader.bytes(blob).ok_or_else(|| {
            VectorSearchError::CorruptData("snapshot references a missing payload blob".to_string())
        })?;
        Ok(Some(serde_json::from_slice(bytes)?))
    }

    /// Append JSON for every payload changed since the last checkpoint and
    /// publish its handle in the point directory. Unchanged payloads keep
    /// their existing handle, so repeated checkpoints do not grow the file.
    pub(super) fn checkpoint_payloads(&self, inner: &mut Inner) -> Result<()> {
        for point in inner.points.iter_mut().flatten() {
            if let Some(payload) = point.payload.as_ref() {
                if point.payload_blob.is_none() {
                    let bytes = serde_json::to_vec(payload)?;
                    point.payload_blob = Some(self.payloads.load().append(&bytes)?);
                }
            }
        }
        self.payloads.load().sync()?;
        Ok(())
    }
}
