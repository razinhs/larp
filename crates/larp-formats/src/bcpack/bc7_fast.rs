//! Reconstructs BC7 using packed indices and precomputed control-word layouts.

use std::arch::x86_64::*;

use super::{
    ANCHOR2, ANCHOR3A, ANCHOR3B, BC7_INDEX, Bc7Ep, Bc7Ix, Bits, Error, HISTORY, bc7_precision,
    pbits, pick, references,
};

// Indices in the history are left-aligned in 4-bit fields, one per pixel.
const INDEX_HIGH: u64 = 0x8888_8888_8888_8888;

/// Whether this processor runs [`decode_block`].
pub(super) fn usable() -> bool {
    std::arch::is_x86_feature_detected!("bmi2")
}

#[derive(Clone, Copy, Default)]
pub(super) struct History {
    ep: Bc7Ep,
    ix: [u64; 2],
}

impl History {
    pub(super) fn from_dictionary(&(ep, ix): &(Bc7Ep, Bc7Ix)) -> Self {
        let ix = std::array::from_fn(|set| {
            let width = ix.bits[set];
            if !(1..=16).contains(&width) {
                return 0;
            }
            ix.ix[set].iter().enumerate().fold(0, |packed, (p, &v)| {
                let index = (v as u16) << (16 - width) >> 12;
                packed | u64::from(index) << (4 * p)
            })
        });
        Self { ep, ix }
    }
}

pub(super) struct Control {
    ctrl: u16,
    subsets: usize,
    order: [usize; 4],
    scale: [u16; 8],
    mask: [u16; 8],
    fields: [u64; 4],
    field_bits: [u32; 4],
    pbit_mask: u64,
    pbit_count: u32,
    prefix: Bits,
    index_order: [usize; 2],
    index_bits: [u8; 2],
    index_masks: [u64; 2],
    index_live: [u64; 2],
}

impl Control {
    pub(super) fn new(ctrl: u16) -> Self {
        let mode = ctrl & 7;
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let part = usize::from(ctrl >> 8 & 63);
        let rot = usize::from(ctrl >> 3 & 3);
        let prec = bc7_precision(ctrl);
        let scale = std::array::from_fn(|k| {
            let p = prec[k / 2];
            if p == 0 { 0 } else { 1 << (16 - p) }
        });
        let mask = scale.map(|s: u16| s.wrapping_neg());
        let mut order = [0, 1, 2, 3];
        if rot != 0 {
            order.swap(3, rot - 1);
        }
        let fields = std::array::from_fn(|ch| {
            let p = mask[ch * 2];
            let p = p & !if ch == 0 && pbits(mode) { scale[0] } else { 0 };
            let mut value = u64::from(p).wrapping_mul(0x0001_0001_0001_0001);
            if subsets <= 1 {
                value &= if subsets == 1 { 0xffff_ffff } else { 0 };
            }
            value
        });
        let field_bits = fields.map(u64::count_ones);
        let pbit_pattern = match mode {
            1 => 0x0000_0001_0000_0001,
            m if pbits(m) => 0x0001_0001_0001_0001,
            _ => 0,
        };
        let pbit_pattern = pbit_pattern
            & match subsets {
                0 => 0,
                1 => 0xffff_ffff,
                _ => u64::MAX,
            };
        // Even a control word with zero red precision still reserves its p-bits.
        let pbit_mask = pbit_pattern * u64::from(scale[0]);
        let pbit_count = pbit_pattern.count_ones();

        let mut prefix = Bits::default();
        prefix.put(1 << mode, u32::from(mode) + 1);
        match mode {
            0 => prefix.put(part as u64, 4),
            1 | 2 | 3 | 7 => prefix.put(part as u64, 6),
            4 => {
                prefix.put(rot as u64, 2);
                prefix.put(u64::from(ctrl >> 5 & 1), 1);
            }
            5 => prefix.put(rot as u64, 2),
            _ => {}
        }
        let anchors = 8 | match subsets {
            2 => 8u64 << (4 * ANCHOR2[part]),
            3 => (8u64 << (4 * ANCHOR3A[part])) | (8u64 << (4 * ANCHOR3B[part])),
            _ => 0,
        };
        let index_order = if mode == 4 { [1, 0] } else { [0, 1] };
        let index_bits = BC7_INDEX[usize::from(mode)];
        let index_live = index_bits.map(|bits| ((15 << (4 - bits)) & 15) * 0x1111_1111_1111_1111);
        let index_masks = index_live.map(|mask| mask & !anchors);
        Self {
            ctrl,
            subsets,
            order,
            scale,
            mask,
            fields,
            field_bits,
            pbit_mask,
            pbit_count,
            prefix,
            index_order,
            index_bits,
            index_masks,
            index_live,
        }
    }
}

const INDEX_RESIDUAL: [[[u8; 256]; 2]; 3] = {
    let mut table = [[[0; 256]; 2]; 3];
    let mut i = 0;
    while i < 256 {
        let mut even = 0u8;
        let mut odd = 0u8;
        let mut b = 0;
        while b < 4 {
            even |= ((i >> (2 * b) & 1) << b) as u8;
            odd |= ((i >> (2 * b + 1) & 1) << b) as u8;
            b += 1;
        }
        let even = (even >> 1) ^ (even & 1).wrapping_neg();
        let odd = (odd >> 1) ^ (odd & 1).wrapping_neg();
        let mut bits = 0;
        while bits < 3 {
            let a = (even << (2 - bits)) & 15;
            let b = (odd << (2 - bits)) & 15;
            table[bits][0][i] = a | (b << 4);
            table[bits][1][i] = b | (a << 4);
            bits += 1;
        }
        i += 1;
    }
    table
};

fn indices(s: &[u8; 32], set: usize, bits: u8, base: u64, live: u64) -> u64 {
    let order = if set == 0 {
        [22, 23, 24, 25, 26, 27, 28, 29]
    } else {
        [12, 13, 14, 15, 16, 17, 20, 21]
    };
    let t = &INDEX_RESIDUAL[usize::from(bits - 2)];
    let residual = u64::from_le_bytes(std::array::from_fn(|p| {
        t[usize::from(p < 6)][usize::from(s[order[p]])]
    }));
    // Each carry from the low three bits stays within its original field.
    let sum = ((base & !INDEX_HIGH) + (residual & !INDEX_HIGH)) ^ ((base ^ residual) & INDEX_HIGH);
    sum & live
}

#[inline]
fn row_bits(row: [u16; 8]) -> __m128i {
    // SAFETY: both types are 16 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(row) }
}

// The caller checks BMI2 at runtime. SSE2 is baseline for x86_64.
#[target_feature(enable = "bmi2,sse2")]
pub(super) fn decode_block(
    i: usize,
    s: &[u8; 32],
    block: &mut [u8],
    controls: &[Control],
    dictionary: &[History],
    history: &mut [History; HISTORY],
) -> Result<(), Error> {
    let zero = History::default();
    let (ep_ref, ix_ref) = references(s, true);
    let control = &controls[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
    if control.ctrl == 0 {
        return Err(Error("unused BC7 control code"));
    }
    let base = &pick(i, ep_ref, history, dictionary, &zero).ep;
    let common = control.subsets.min(usize::from((base.ctrl & 0xff) >> 6));
    let three = control.subsets == 3;
    let mut ep = Bc7Ep {
        ctrl: control.ctrl,
        ..Default::default()
    };
    let scale = row_bits(control.scale);
    let mask = row_bits(control.mask);
    if control.subsets > 0 {
        let raw = [
            s[4],
            s[5],
            s[6],
            s[7],
            s[8],
            s[9],
            if three { 0 } else { s[10] },
            if three { 0 } else { s[11] },
        ];
        ep.rows[0] = reconstruct_row(raw, base.rows[0], scale, mask);
    }
    if control.subsets > 1 {
        let raw = [
            s[12],
            s[13],
            s[14],
            s[15],
            s[16],
            s[17],
            if three { 0 } else { s[18] },
            if three { 0 } else { s[19] },
        ];
        ep.rows[1] = reconstruct_row(raw, base.rows[usize::from(common > 1)], scale, mask);
    }
    if three {
        // In three-subset modes the first two rows have only RGB.
        let raw = [s[20], s[21], s[10], s[11], s[18], s[19], 0, 0];
        ep.rows[2] =
            reconstruct_row(raw, base.rows[if common == 3 { 2 } else { 0 }], scale, mask);
    }
    let rx = &pick(i, ix_ref, history, dictionary, &zero).ix;
    let ix = std::array::from_fn(|set| {
        let bits = control.index_bits[set];
        if bits != 0 {
            indices(s, set, bits, rx[set], control.index_live[set])
        } else {
            0
        }
    });
    history[i % HISTORY] = History { ep, ix };
    block.copy_from_slice(&pack(control, &ep, ix));
    Ok(())
}

#[inline]
#[target_feature(enable = "sse2")]
fn reconstruct_row(raw: [u8; 8], base: [u16; 8], scale: __m128i, mask: __m128i) -> [u16; 8] {
    let zero = _mm_setzero_si128();
    let bytes = _mm_unpacklo_epi8(_mm_cvtsi64_si128(i64::from_le_bytes(raw)), zero);
    let sign = _mm_sub_epi16(zero, _mm_and_si128(bytes, _mm_set1_epi16(1)));
    let residual = _mm_xor_si128(_mm_srli_epi16::<1>(bytes), sign);
    let sum = _mm_add_epi16(row_bits(base), _mm_mullo_epi16(residual, scale));
    // SAFETY: both types are 16 bytes and all bit patterns are valid.
    unsafe { std::mem::transmute(_mm_and_si128(sum, mask)) }
}

#[inline]
#[target_feature(enable = "bmi2")]
fn pack(control: &Control, ep: &Bc7Ep, ix: [u64; 2]) -> [u8; 16] {
    // PEXT also removes each anchor pixel's omitted index bit.
    let mut w = Bits {
        v: control.prefix.v,
        at: control.prefix.at,
    };
    let pair = |row: usize, ch: usize| {
        u64::from(ep.rows[row][2 * ch]) | u64::from(ep.rows[row][2 * ch + 1]) << 16
    };
    let pair01 = |ch| pair(0, ch) | pair(1, ch) << 32;
    let three = control.subsets == 3;

    for ch in control.order {
        let mask = control.fields[ch];
        let mut code = _pext_u64(pair01(ch), mask);
        let mut n = control.field_bits[ch];
        if three {
            let third = mask & 0xffff_ffff;
            code |= _pext_u64(pair(2, ch), third) << n;
            n += third.count_ones();
        }
        put(&mut w, code, n);
    }
    let mask = control.pbit_mask;
    let mut pbits = _pext_u64(pair01(0), mask);
    let mut count = control.pbit_count;
    if three {
        let third = mask & 0xffff_ffff;
        pbits |= _pext_u64(pair(2, 0), third) << count;
        count += count / 2;
    }
    put(&mut w, pbits, count);
    for set in control.index_order {
        let mask = control.index_masks[set];
        put(&mut w, _pext_u64(ix[set], mask), mask.count_ones());
    }
    w.v.to_le_bytes()
}

#[inline]
fn put(w: &mut Bits, v: u64, n: u32) {
    if w.at < 128 {
        w.v |= u128::from(v) << w.at;
    }
    w.at += n;
}
