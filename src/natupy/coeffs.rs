//! Binary decoder and cache for the 36 embedded NatuPy reduced-order FEM coefficient tables.

use std::sync::{Arc, OnceLock};

use crate::error::OpenOppaiError;

const PACKED_COEFFS: &[u8] = include_bytes!("data/natupy_coeffs.bin");
const MAGIC: &[u8; 4] = b"NP01";
const ENTRY_COUNT: usize = 36;
const DOF: usize = 5;
const STRAP_COUNT: usize = 12;
const POINT_COUNT: usize = 19;
const HISTORY_OUT: usize = 57;
const HISTORY_IN: usize = 196;

#[derive(Clone, Debug)]
pub(crate) struct StrapCoeffs {
    pub direction: [f64; DOF],
    pub slack: f64,
    pub damping: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct DynamicsCoeffs {
    pub center: [f64; 3],
    pub force: [[f64; 3]; DOF],
    pub spin: [[f64; 3]; DOF],
    pub spin_squared: [[f64; 6]; DOF],
    pub arm: [f64; DOF],
    pub stiffness: [[f64; DOF]; DOF],
    pub damping: [[f64; DOF]; DOF],
    pub straps: [StrapCoeffs; STRAP_COUNT],
    pub corner: f64,
    pub stop_radius: f64,
    pub stop_stiffness: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct PointReadoutCoeffs {
    pub rest: [f64; 3],
    pub limit: f64,
    pub weights: [Vec<f64>; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct ReadoutCoeffs {
    pub bend_limit: f64,
    pub points: Vec<PointReadoutCoeffs>,
}

#[derive(Clone, Debug)]
pub(crate) struct HistoryCoeffs {
    pub cap_mm: f64,
    pub weights: Vec<[f64; HISTORY_IN]>,
}

#[derive(Clone, Debug)]
pub(crate) struct Readout400Coeffs {
    pub tau: [f64; 3],
    pub level: f64,
    pub arm_weight: f64,
    pub memory_weights: Vec<[f64; 26]>,
    pub vertical: [f64; POINT_COUNT],
    pub vertical_level: f64,
    pub vertical_soften: f64,
    pub state_weights: Vec<[f64; 28]>,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelCoefficients {
    pub dynamics: DynamicsCoeffs,
    pub readout: ReadoutCoeffs,
    pub history: HistoryCoeffs,
    pub readout400: Option<Readout400Coeffs>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, OpenOppaiError> {
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(OpenOppaiError::CorruptData("unexpected EOF reading NatuPy u8".to_owned()));
        };
        self.pos += 1;
        Ok(b)
    }

    fn read_f64(&mut self) -> Result<f64, OpenOppaiError> {
        let end = self.pos.saturating_add(8);
        let Some(slice) = self.bytes.get(self.pos..end) else {
            return Err(OpenOppaiError::CorruptData("unexpected EOF reading NatuPy f64".to_owned()));
        };
        self.pos = end;
        let arr: [u8; 8] = slice
            .try_into()
            .map_err(|_| OpenOppaiError::CorruptData("invalid f64 slice".to_owned()))?;
        Ok(f64::from_le_bytes(arr))
    }

    fn read_f64_array<const N: usize>(&mut self) -> Result<[f64; N], OpenOppaiError> {
        let mut out = [0.0; N];
        for slot in &mut out {
            *slot = self.read_f64()?;
        }
        Ok(out)
    }

    fn read_f64_vec(&mut self, len: usize) -> Result<Vec<f64>, OpenOppaiError> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f64()?);
        }
        Ok(out)
    }
}

pub(crate) fn load_coefficients(
    volume_idx: usize,
    condition_idx: usize,
) -> Result<Arc<ModelCoefficients>, OpenOppaiError> {
    let slot_idx = volume_idx * 4 + condition_idx;
    if slot_idx >= ENTRY_COUNT {
        return Err(OpenOppaiError::InvalidArgument(format!(
            "invalid NatuPy coefficient slot ({volume_idx}, {condition_idx})"
        )));
    }
    static CACHE: OnceLock<Vec<OnceLock<Arc<ModelCoefficients>>>> = OnceLock::new();
    let table = CACHE.get_or_init(|| (0..ENTRY_COUNT).map(|_| OnceLock::new()).collect());
    if let Some(existing) = table[slot_idx].get() {
        return Ok(Arc::clone(existing));
    }
    let decoded = Arc::new(decode_entry(volume_idx as u8, condition_idx as u8)?);
    let _ = table[slot_idx].set(Arc::clone(&decoded));
    Ok(decoded)
}

fn decode_entry(volume_idx: u8, condition_idx: u8) -> Result<ModelCoefficients, OpenOppaiError> {
    if PACKED_COEFFS.len() < 8 + ENTRY_COUNT * 12 || &PACKED_COEFFS[0..4] != MAGIC {
        return Err(OpenOppaiError::CorruptData("invalid NatuPy binary header".to_owned()));
    }
    let count = u32::from_le_bytes(PACKED_COEFFS[4..8].try_into().unwrap_or([0; 4])) as usize;
    let mut found: Option<(usize, usize)> = None;
    for i in 0..count {
        let base = 8 + i * 12;
        if base + 12 > PACKED_COEFFS.len() {
            return Err(OpenOppaiError::CorruptData("truncated NatuPy index table".to_owned()));
        }
        let v = PACKED_COEFFS[base];
        let c = PACKED_COEFFS[base + 1];
        if v == volume_idx && c == condition_idx {
            let offset =
                u32::from_le_bytes(PACKED_COEFFS[base + 4..base + 8].try_into().unwrap_or([0; 4])) as usize;
            let len =
                u32::from_le_bytes(PACKED_COEFFS[base + 8..base + 12].try_into().unwrap_or([0; 4])) as usize;
            found = Some((offset, len));
            break;
        }
    }
    let Some((offset, len)) = found else {
        return Err(OpenOppaiError::CorruptData(format!(
            "missing NatuPy entry ({volume_idx}, {condition_idx})"
        )));
    };
    let end = offset.saturating_add(len);
    let Some(payload) = PACKED_COEFFS.get(offset..end) else {
        return Err(OpenOppaiError::CorruptData("out-of-bounds NatuPy payload".to_owned()));
    };

    let mut cur = Cursor::new(payload);
    let center = cur.read_f64_array::<3>()?;
    let mut force = [[0.0; 3]; DOF];
    for row in &mut force {
        *row = cur.read_f64_array::<3>()?;
    }
    let mut spin = [[0.0; 3]; DOF];
    for row in &mut spin {
        *row = cur.read_f64_array::<3>()?;
    }
    let mut spin_squared = [[0.0; 6]; DOF];
    for row in &mut spin_squared {
        *row = cur.read_f64_array::<6>()?;
    }
    let arm = cur.read_f64_array::<DOF>()?;
    let mut stiffness = [[0.0; DOF]; DOF];
    for row in &mut stiffness {
        *row = cur.read_f64_array::<DOF>()?;
    }
    let mut damping = [[0.0; DOF]; DOF];
    for row in &mut damping {
        *row = cur.read_f64_array::<DOF>()?;
    }
    let mut straps_vec = Vec::with_capacity(STRAP_COUNT);
    for _ in 0..STRAP_COUNT {
        let direction = cur.read_f64_array::<DOF>()?;
        let slack = cur.read_f64()?;
        let strap_damping = cur.read_f64()?;
        straps_vec.push(StrapCoeffs {
            direction,
            slack,
            damping: strap_damping,
        });
    }
    let straps: [StrapCoeffs; STRAP_COUNT] = straps_vec
        .try_into()
        .map_err(|_| OpenOppaiError::CorruptData("expected 12 straps".to_owned()))?;
    let corner = cur.read_f64()?;
    let stop_radius = cur.read_f64()?;
    let stop_stiffness = cur.read_f64()?;

    let dynamics = DynamicsCoeffs {
        center,
        force,
        spin,
        spin_squared,
        arm,
        stiffness,
        damping,
        straps,
        corner,
        stop_radius,
        stop_stiffness,
    };

    let bend_limit = cur.read_f64()?;
    let feature_len = usize::from(cur.read_u8()?);
    if feature_len != 21 && feature_len != 31 {
        return Err(OpenOppaiError::CorruptData(format!(
            "unexpected NatuPy feature_len: {feature_len}"
        )));
    }
    let mut points = Vec::with_capacity(POINT_COUNT);
    for _ in 0..POINT_COUNT {
        let rest = cur.read_f64_array::<3>()?;
        let limit = cur.read_f64()?;
        let w0 = cur.read_f64_vec(feature_len)?;
        let w1 = cur.read_f64_vec(feature_len)?;
        let w2 = cur.read_f64_vec(feature_len)?;
        points.push(PointReadoutCoeffs {
            rest,
            limit,
            weights: [w0, w1, w2],
        });
    }
    let readout = ReadoutCoeffs { bend_limit, points };

    let cap_mm = cur.read_f64()?;
    let mut hist_weights = Vec::with_capacity(HISTORY_OUT);
    for _ in 0..HISTORY_OUT {
        hist_weights.push(cur.read_f64_array::<HISTORY_IN>()?);
    }
    let history = HistoryCoeffs {
        cap_mm,
        weights: hist_weights,
    };

    let has_readout400 = cur.read_u8()? != 0;
    let readout400 = if has_readout400 {
        let tau = cur.read_f64_array::<3>()?;
        let level = cur.read_f64()?;
        let arm_weight = cur.read_f64()?;
        let mut memory_weights = Vec::with_capacity(HISTORY_OUT);
        for _ in 0..HISTORY_OUT {
            memory_weights.push(cur.read_f64_array::<26>()?);
        }
        let vertical = cur.read_f64_array::<POINT_COUNT>()?;
        let vertical_level = cur.read_f64()?;
        let vertical_soften = cur.read_f64()?;
        let mut state_weights = Vec::with_capacity(HISTORY_OUT);
        for _ in 0..HISTORY_OUT {
            state_weights.push(cur.read_f64_array::<28>()?);
        }
        Some(Readout400Coeffs {
            tau,
            level,
            arm_weight,
            memory_weights,
            vertical,
            vertical_level,
            vertical_soften,
            state_weights,
        })
    } else {
        None
    };

    if cur.pos != payload.len() {
        return Err(OpenOppaiError::CorruptData(format!(
            "trailing bytes in NatuPy entry: read {} of {}",
            cur.pos,
            payload.len()
        )));
    }

    Ok(ModelCoefficients {
        dynamics,
        readout,
        history,
        readout400,
    })
}
