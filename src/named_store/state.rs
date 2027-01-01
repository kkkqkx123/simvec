use crate::error::Result;
use crate::storage::postings::Postings;

use super::Inner;

impl Inner {
    /// Retire a slot. Blob bytes and postings stay where they are: a reader
    /// already skips tombstoned slots, and rewriting a posting record to drop
    /// one entry would cost the whole record. Compaction reclaims both.
    pub(super) fn tombstone_slot(&mut self, slot: u32) {
        let Some(point) = self.points[slot as usize].take() else {
            return;
        };
        self.resident_payload_bytes = self
            .resident_payload_bytes
            .saturating_sub(point.payload_bytes);
        self.reverse.remove(&point.id);
        for norms in self.norms.values_mut() {
            norms.remove(&slot);
        }
        self.live_count -= 1;
    }

    /// Fold a point's payload byte delta into the resident total.
    pub(super) fn apply_payload_delta(&mut self, delta: i64) {
        if delta >= 0 {
            self.resident_payload_bytes = self
                .resident_payload_bytes
                .saturating_add(delta as u64);
        } else {
            self.resident_payload_bytes = self
                .resident_payload_bytes
                .saturating_sub(delta.unsigned_abs());
        }
    }

    /// Register one named sparse vector in the postings index and cache its
    /// norm.
    pub(super) fn index_sparse(
        &mut self,
        postings: &Postings,
        space: &str,
        slot: u32,
        indices: &[u32],
        values: &[f32],
    ) -> Result<()> {
        postings.index(slot, indices, values)?;
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        self.norms
            .entry(space.to_string())
            .or_default()
            .insert(slot, norm);
        Ok(())
    }

    /// Stage the postings of an already-encoded vector; dense and multi
    /// vectors are not inverted.
    pub(super) fn index_view(
        &mut self,
        postings: &Postings,
        space: &str,
        slot: u32,
        data: crate::types::VectorView<'_>,
    ) -> Result<()> {
        match data {
            crate::types::VectorView::Sparse { indices, values } => {
                self.index_sparse(postings, space, slot, indices, values)
            }
            _ => Ok(()),
        }
    }
}
