//! Deterministic synthetic embeddings.
//!
//! SplitMix64 is implemented here rather than taken from `rand`, so a seed reproduces the
//! exact same vectors regardless of dependency upgrades.

/// SplitMix64 PRNG (Steele, Lea & Flood, 2014).
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1, 1)`, using the top 24 bits (an f32 mantissa's worth).
    pub fn next_f32(&mut self) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        unit * 2.0 - 1.0
    }
}

/// `rows` L2-normalised vectors of `dims` f32, row-major.
///
/// Random floats are a realistic worst case: real embeddings don't compress either.
pub fn vectors(seed: u64, rows: usize, dims: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut out = vec![0f32; rows * dims];
    for row in out.chunks_mut(dims) {
        row.iter_mut().for_each(|x| *x = rng.next_f32());
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= norm);
    }
    out
}

/// [`vectors`] as little-endian bytes.
pub fn vectors_le_bytes(seed: u64, rows: usize, dims: usize) -> Vec<u8> {
    vectors(seed, rows, dims)
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_bytes() {
        assert_eq!(vectors_le_bytes(7, 3, 8), vectors_le_bytes(7, 3, 8));
        assert_ne!(vectors_le_bytes(7, 3, 8), vectors_le_bytes(8, 3, 8));
    }

    #[test]
    fn rows_are_unit_norm() {
        let bytes = vectors_le_bytes(42, 4, 1024);
        for row in bytes.as_chunks::<{ 1024 * 4 }>().0 {
            let norm: f32 = row
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b).powi(2))
                .sum::<f32>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "norm = {norm}");
        }
    }

    #[test]
    fn floats_stay_in_range() {
        let mut rng = SplitMix64::new(1);
        assert!(
            (0..10_000)
                .map(|_| rng.next_f32())
                .all(|x| (-1.0..1.0).contains(&x))
        );
    }
}
