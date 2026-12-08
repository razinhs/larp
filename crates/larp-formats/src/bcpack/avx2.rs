//! The lanes stepped 16 at a time with AVX2: one round of the schedule
//! without a branch on the data. The scalar steps ([`Lanes::run_scalar`])
//! branch on every lane whether it reads, decodes, takes a byte or delivers,
//! which the processor cannot foresee; here each of those is a mask, the
//! byte budget of a round a count of mask bits, and the bytes reach their
//! lanes through one shuffle. Fragment headers and ends (a few per thousand
//! rounds) go through the scalar code.

use super::{Error, LOW, Lanes, RECORD_SLACK, ROUND_BYTES, STUCK, Tables};

/// Whether this processor runs [`run`].
pub(super) fn usable() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) unsafe fn run(_: &mut Lanes, _: &Tables, _: &mut [u8], _: usize) -> Result<(), Error> {
    unreachable!("no vector path here")
}

#[cfg(all(test, not(target_arch = "x86_64")))]
pub(super) unsafe fn rans_all(_: &Tables, _: u8, _: &[u32]) -> Vec<(u32, u32)> {
    unreachable!("no vector path here")
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use x86::rans_all;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::run;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// 16 lanes of u32: lanes 0-7, lanes 8-15.
    #[derive(Clone, Copy)]
    struct V(__m256i, __m256i);

    #[target_feature(enable = "avx2")]
    fn load(a: &[u32; 16]) -> V {
        // SAFETY: 16 u32 in bounds; unaligned loads.
        unsafe {
            V(
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(a.as_ptr().add(8).cast()),
            )
        }
    }

    #[target_feature(enable = "avx2")]
    fn store(a: &mut [u32; 16], v: V) {
        // SAFETY: as above.
        unsafe {
            _mm256_storeu_si256(a.as_mut_ptr().cast(), v.0);
            _mm256_storeu_si256(a.as_mut_ptr().add(8).cast(), v.1);
        }
    }

    macro_rules! each {
        ($f:expr, $($a:expr),*) => {
            V($f($($a.0),*), $f($($a.1),*))
        };
    }

    #[target_feature(enable = "avx2")]
    fn splat(v: u32) -> V {
        let v = _mm256_set1_epi32(v as i32);
        V(v, v)
    }

    /// Lane bits to lane masks.
    #[target_feature(enable = "avx2")]
    fn mask(bits: u32) -> V {
        let lo = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let hi = _mm256_setr_epi32(256, 512, 1024, 2048, 4096, 8192, 16384, 32768);
        let b = _mm256_set1_epi32(bits as i32);
        V(
            _mm256_cmpeq_epi32(_mm256_and_si256(b, lo), lo),
            _mm256_cmpeq_epi32(_mm256_and_si256(b, hi), hi),
        )
    }

    /// Lane masks to lane bits.
    #[target_feature(enable = "avx2")]
    fn bits(v: V) -> u32 {
        let lo = _mm256_movemask_ps(_mm256_castsi256_ps(v.0)) as u32;
        let hi = _mm256_movemask_ps(_mm256_castsi256_ps(v.1)) as u32;
        lo | hi << 8
    }

    /// `b` where `m`, else `a`.
    #[target_feature(enable = "avx2")]
    fn select(a: V, b: V, m: V) -> V {
        V(
            _mm256_blendv_epi8(a.0, b.0, m.0),
            _mm256_blendv_epi8(a.1, b.1, m.1),
        )
    }

    /// Per 8 lane bits, each set lane's rank among them, 0x80 for the others
    /// (a shuffle control that sends consecutive bytes to the set lanes).
    static RANKS: [[u8; 8]; 256] = {
        let mut t = [[0x80; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut j, mut rank) = (0, 0);
            while j < 8 {
                if m >> j & 1 != 0 {
                    t[m][j] = rank;
                    rank += 1;
                }
                j += 1;
            }
            m += 1;
        }
        t
    };

    /// Per count k (0-8) and 8 bits, the lowest k of the bits.
    static LOWEST: [[u8; 256]; 9] = {
        let mut t = [[0; 256]; 9];
        let mut k = 0;
        while k <= 8 {
            let mut m = 0;
            while m < 256 {
                let (mut j, mut kept, mut v) = (0, 0, 0);
                while j < 8 {
                    if m >> j & 1 != 0 && kept < k {
                        v |= 1 << j;
                        kept += 1;
                    }
                    j += 1;
                }
                t[k][m] = v as u8;
                m += 1;
            }
            k += 1;
        }
        t
    };

    /// The lowest `k` (at most 8) of 16 lane bits.
    #[inline(always)]
    fn lowest(bits: u32, k: u32) -> u32 {
        let lo = bits & 0xff;
        let c = lo.count_ones();
        let in_lo = u32::from(LOWEST[k as usize][lo as usize]);
        let both =
            lo | u32::from(LOWEST[k.saturating_sub(c) as usize][(bits >> 8 & 0xff) as usize]) << 8;
        if c >= k { in_lo } else { both }
    }

    /// 16 lanes of u16.
    #[target_feature(enable = "avx2")]
    fn load16(a: &[u16; 16]) -> __m256i {
        // SAFETY: 16 u16 in bounds; an unaligned load.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// 16 lanes of u16 to u32.
    #[target_feature(enable = "avx2")]
    fn widen(v: __m256i) -> V {
        V(
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)),
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v)),
        )
    }

    /// One rANS decode per lane at states `x`, each lane with the model whose
    /// bucket bounds (1-8) and decode frequencies (0-8) `bounds` and `freqs`
    /// hold ([`Lanes`]): the symbols and the next states, as
    /// [`super::super::rans`] makes them.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn rans(bounds: &[[u16; 16]; 8], freqs: &[[u16; 16]; 9], x: V) -> (V, V) {
        let (zero, one) = (splat(0), splat(1));
        // The bucket: the last whose start is at or below the slot (starts
        // ascend; unused ones are 65536). The bounds (starts - 1, the top bit
        // flipped for a signed compare) and frequencies fit 16 bits, so all
        // 16 lanes search in one register.
        let slot = each!(_mm256_and_si256, x, splat(0xffff));
        let flip = _mm256_set1_epi16(i16::MIN);
        let slot16 = _mm256_xor_si256(
            _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(slot.0, slot.1)),
            flip,
        );
        let (mut freq, mut bound, mut count) = (load16(&freqs[0]), flip, _mm256_setzero_si256());
        for b in 0..8 {
            let s = load16(&bounds[b]);
            let at_or_above = _mm256_cmpgt_epi16(slot16, s);
            freq = _mm256_blendv_epi8(freq, load16(&freqs[b + 1]), at_or_above);
            bound = _mm256_blendv_epi8(bound, s, at_or_above);
            count = _mm256_sub_epi16(count, at_or_above);
        }
        // Bucket 0 starts (for its offsets) at 1.
        let start = widen(_mm256_add_epi16(
            _mm256_xor_si256(bound, flip),
            _mm256_set1_epi16(1),
        ));
        let (freq, bucket) = (widen(freq), widen(count));
        // Bucket b > 0 holds 2^(b-1) symbols of `freq` slots each from
        // `start` on, so the quotient is below 128, where a float division
        // rounds it right. Bucket 0 holds symbol 0 alone (from slot 1; slot 0
        // is never used).
        let offset = each!(_mm256_sub_epi32, slot, start);
        let quotient = V(
            _mm256_cvttps_epi32(_mm256_div_ps(
                _mm256_cvtepi32_ps(offset.0),
                _mm256_cvtepi32_ps(freq.0),
            )),
            _mm256_cvttps_epi32(_mm256_div_ps(
                _mm256_cvtepi32_ps(offset.1),
                _mm256_cvtepi32_ps(freq.1),
            )),
        );
        let q = each!(
            _mm256_and_si256,
            quotient,
            each!(_mm256_cmpgt_epi32, bucket, zero)
        );
        let sym = each!(
            _mm256_add_epi32,
            each!(
                _mm256_srli_epi32::<1>,
                each!(_mm256_sllv_epi32, one, bucket)
            ),
            q
        );
        let rem = each!(_mm256_sub_epi32, offset, each!(_mm256_mullo_epi32, q, freq));
        let next = each!(
            _mm256_add_epi32,
            each!(_mm256_mullo_epi32, each!(_mm256_srli_epi32::<16>, x), freq),
            rem
        );
        (sym, next)
    }

    /// [`rans`] in every lane with model `model`, at the states `x` (16 at a
    /// time), for the tests: the symbols and next states.
    ///
    /// # Safety
    /// The processor has AVX2.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub(in crate::bcpack) unsafe fn rans_all(t: &Tables, model: u8, x: &[u32]) -> Vec<(u32, u32)> {
        let mut l = Lanes::new(&[3; 16], 1, &[], true);
        for j in 0..16 {
            // A header that keeps the full alphabet, of a lane whose width is the model's group.
            l.width[j] = model / 16;
            l.latch[j] = u32::from(model & 15);
            l.latched |= 1 << j;
            l.header(t, j);
            assert_eq!(l.model[j], model);
        }
        let mut decoded = Vec::with_capacity(x.len());
        for x in x.chunks_exact(16) {
            let (sym, next) = rans(&l.bounds, &l.freqs, load(x.try_into().unwrap()));
            let (mut a, mut b) = ([0; 16], [0; 16]);
            store(&mut a, sym);
            store(&mut b, next);
            decoded.extend(a.into_iter().zip(b));
        }
        decoded
    }

    /// Rounds of the schedule until `count` more records are done (see
    /// [`Lanes::run`]); the lane state is in registers between the rounds.
    ///
    /// # Safety
    /// The processor has AVX2 and POPCNT ([`usable`]).
    #[target_feature(enable = "avx2,popcnt")]
    pub(in crate::bcpack) unsafe fn run(
        l: &mut Lanes,
        t: &Tables,
        records: &mut [u8],
        count: usize,
    ) -> Result<(), Error> {
        let (n, per, live) = (l.n, l.per, l.live);
        let stride = n * per;
        let positions = count * per;
        assert!(records.len() >= count * stride + RECORD_SLACK);
        let src = l.src;
        let zero = splat(0);
        let sign = splat(0x8000_0000);
        let low = splat(LOW ^ 0x8000_0000);
        let (mut x, mut left, mut latch, mut out, mut symbols) = (
            load(&l.x),
            load(&l.left),
            load(&l.latch),
            load(&l.out),
            load(&l.symbols),
        );
        // The lane bits too stay in registers; the scalar code that takes
        // over now and then finds them in `l`.
        let (mut latched, mut holding, mut need, mut stalled, mut payload, mut done) =
            (l.latched, l.holding, l.need, l.stalled, l.payload, l.done);
        let (mut next, mut idle) = (l.next, l.idle);
        macro_rules! scalar {
            ($body:block) => {{
                (l.latched, l.holding, l.need, l.stalled, l.payload, l.done) =
                    (latched, holding, need, stalled, payload, done);
                $body(latched, need, payload) = (l.latched, l.need, l.payload);
            }};
        }
        // An even position's symbols, waiting for the odd one's (`per` 2).
        let mut even = _mm_setzero_si128();
        let mut pos = 0;
        while pos < positions {
            let active = !stalled & live;
            let pl = active & payload;
            // Header steps take their byte in scalar code (the lanes' models
            // change, which the bucket tables follow).
            let headers = active & !payload & latched;
            if headers != 0 {
                store(&mut l.latch, latch);
                store(&mut l.left, left);
                scalar!({
                    let mut h = headers;
                    while h != 0 {
                        l.header(t, h.trailing_zeros() as usize);
                        h &= h - 1;
                    }
                });
                left = load(&l.left);
            }
            // Payload steps: take the latched byte while below 2^24 ...
            let x0 = x;
            let below = each!(_mm256_cmpeq_epi32, each!(_mm256_srli_epi32::<24>, x), zero);
            let read_v = each!(_mm256_and_si256, below, mask(pl & latched));
            let read = bits(read_v);
            let x1 = select(
                x,
                each!(_mm256_or_si256, each!(_mm256_slli_epi32::<8>, x), latch),
                read_v,
            );
            left = each!(_mm256_add_epi32, left, read_v);
            latched &= !read;
            // ... and decode while above.
            let (sym, next_x) = rans(&l.bounds, &l.freqs, x1);
            let decoded_v = each!(
                _mm256_and_si256,
                mask(pl),
                each!(_mm256_cmpgt_epi32, each!(_mm256_xor_si256, x1, sign), low)
            );
            let decoded = bits(decoded_v);
            let drained = bits(each!(_mm256_cmpeq_epi32, left, zero));
            x = select(x1, next_x, decoded_v);
            out = select(out, sym, decoded_v);
            holding |= decoded;
            need = (need & !pl) | (pl & !drained & !latched);
            // At exactly 2^24 the lane neither reads nor decodes again; only a
            // lane that has delivered its symbols may end up there.
            let ends = pl & !decoded & drained;
            if ends != 0 {
                // The fragment ends; a byte read in this step does not reach the carried state.
                store(&mut l.x, x0);
                scalar!({
                    let mut e = ends;
                    while e != 0 {
                        l.end(e.trailing_zeros() as usize);
                        e &= e - 1;
                    }
                });
                x = select(x, load(&l.x), mask(ends));
            }
            // The round's bytes: lanes that ask (and do not hold a symbol of
            // a position they have delivered), in order, 8 at most.
            let waiting = holding & done;
            let asking = need & !waiting & live;
            let fetch = lowest(asking, (src.len() - next).min(ROUND_BYTES) as u32);
            let taken = fetch.count_ones();
            // Lanes past the 8th byte that ask wait for the next round.
            let late = if taken as usize == ROUND_BYTES {
                !((2u32 << (31 - fetch.leading_zeros())) - 1)
            } else {
                0
            };
            stalled = (need & late) | waiting;
            if fetch != 0 {
                let mut bytes = [0u8; 16];
                let ahead = &src[next..];
                let input = if ahead.len() >= 16 {
                    // SAFETY: 16 bytes in bounds.
                    unsafe { _mm_loadu_si128(ahead.as_ptr().cast()) }
                } else {
                    bytes[..ahead.len()].copy_from_slice(ahead);
                    // SAFETY: as above.
                    unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
                };
                let ranks_lo = u64::from_le_bytes(RANKS[(fetch & 0xff) as usize]);
                // The upper lanes' ranks follow the lower lanes' bytes (0x80
                // plus a count keeps its top bit).
                let ranks_hi = u64::from_le_bytes(RANKS[(fetch >> 8) as usize])
                    + 0x0101_0101_0101_0101 * u64::from((fetch & 0xff).count_ones());
                let spread =
                    _mm_shuffle_epi8(input, _mm_set_epi64x(ranks_hi as i64, ranks_lo as i64));
                let fresh = V(
                    _mm256_cvtepu8_epi32(spread),
                    _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(spread)),
                );
                latch = select(latch, fresh, mask(fetch));
                latched |= fetch;
                next += taken as usize;
            }
            // Lanes that may, deliver their symbol of the position.
            let deliver = !stalled & holding & live;
            let mut moved = deliver != 0;
            if moved {
                symbols = select(symbols, out, mask(deliver));
                holding &= !deliver;
                done |= deliver;
            }
            if done == live {
                let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(
                    symbols.0, symbols.1,
                ));
                let row = _mm_packus_epi16(
                    _mm256_castsi256_si128(packed),
                    _mm256_extracti128_si256::<1>(packed),
                );
                let first = pos / per * stride;
                if per == 1 {
                    // SAFETY: 16 bytes from `first`, within the records and their slack.
                    unsafe { _mm_storeu_si128(records.as_mut_ptr().add(first).cast(), row) };
                } else if pos.is_multiple_of(2) {
                    even = row;
                } else {
                    // SAFETY: 32 bytes from `first`, as above.
                    unsafe {
                        _mm_storeu_si128(
                            records.as_mut_ptr().add(first).cast(),
                            _mm_unpacklo_epi8(even, row),
                        );
                        _mm_storeu_si128(
                            records.as_mut_ptr().add(first + 16).cast(),
                            _mm_unpackhi_epi8(even, row),
                        );
                    }
                }
                pos += 1;
                done = 0;
                moved = true;
            }
            idle = if taken > 0 || moved { 0 } else { idle + 1 };
            if idle > 3 {
                return Err(STUCK);
            }
        }
        store(&mut l.x, x);
        store(&mut l.left, left);
        store(&mut l.latch, latch);
        store(&mut l.out, out);
        store(&mut l.symbols, symbols);
        (l.latched, l.holding, l.need, l.stalled, l.payload, l.done) =
            (latched, holding, need, stalled, payload, done);
        (l.next, l.idle) = (next, idle);
        Ok(())
    }
}
