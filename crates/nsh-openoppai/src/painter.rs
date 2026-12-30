//! Native hardware-accelerated vector [`Painter`] renderer for `<OpenOppai />`.
//!
//! Emits native Canvas 2D operations replayed directly by the host platform
//! (HTML5 `<canvas>` on Web, CoreGraphics on macOS/iOS, Cairo on Linux, Direct2D on Windows,
//! and Android Canvas), eliminating per-frame bitmap encoding and image flicker.

use std::f32::consts::PI;
use std::sync::OnceLock;

use nsh_core::canvas::{CanvasGradient, LineCap, LineJoin};
use nsh_core::color::{Hsla, Rgba};
use nsh_core::element::Painter;
use nsh_core::geometry::{Bounds, Percentage, Point, Points, Radians, Size};
use openoppai::{
    DOME_OFFSET_X, DomeBody, FLOOR_Y, HemisphereMesh, OpenOppaiPhysics, STAGE_HEIGHT, STAGE_WIDTH,
    TrackedHand,
};

const CAUSTIC_W: u32 = 160;
const CAUSTIC_H: u32 = 80;

struct SharedCanvasAssets {
    caustic_uri: String,
    mesh: HemisphereMesh,
}

fn shared_canvas_assets() -> &'static SharedCanvasAssets {
    static ASSETS: OnceLock<SharedCanvasAssets> = OnceLock::new();
    ASSETS.get_or_init(|| SharedCanvasAssets {
        caustic_uri: bake_caustic_data_uri(),
        mesh: HemisphereMesh::generate(),
    })
}

/// Pre-bakes the refracted caustic highlight texture as a compact 160x80 8-bit indexed PNG
/// (`PLTE` + `tRNS`) so per-frame `Painter::draw_image` payload is ~15x smaller than 320x160 RGBA.
fn bake_caustic_data_uri() -> String {
    // 16 blue-tint levels (from `shine`) x 16 alpha levels (from `shine * fade`) = 256 palette entries.
    let mut plte = [0u8; 256 * 3];
    let mut trns = [0u8; 256];
    for b_idx in 0..16usize {
        let bl = (185.0 + 60.0 * (b_idx as f64) / 15.0).round() as u8;
        for a_idx in 0..16usize {
            let entry = b_idx * 16 + a_idx;
            plte[entry * 3] = 255;
            plte[entry * 3 + 1] = 255;
            plte[entry * 3 + 2] = bl;
            trns[entry] = (170.0 * (a_idx as f64) / 15.0).round() as u8;
        }
    }

    let mut indices = vec![0u8; (CAUSTIC_W * CAUSTIC_H) as usize];
    for y in 0..CAUSTIC_H {
        let v = (y as f64) / (CAUSTIC_H as f64);
        for x in 0..CAUSTIC_W {
            let u = (x as f64) / (CAUSTIC_W as f64);
            let a = u * 36.0 + (v * 12.0 + u * 5.0).sin() + 0.5 * (v * 22.0 - u * 6.0).cos();
            let b = v * 21.0 + (u * 10.0 - v * 5.0).cos() + 0.5 * (u * 24.0 + v * 7.0).sin();
            let wave = (a + b).sin() + (b - a * 0.6).cos() + 0.55 * (a * 1.5 - b * 0.4).sin();
            let shine = (-18.0 * wave * wave).exp() + 0.48 * (-2.0 * wave * wave).exp();
            let fade = (1.0 - (2.0 * u - 1.0).powi(2) - (2.0 * v - 1.0).powi(2)).max(0.0);

            let b_q = (shine.clamp(0.0, 1.0) * 15.0).round() as u8;
            let a_q = ((shine * fade).clamp(0.0, 1.0) * 15.0).round() as u8;
            indices[(y * CAUSTIC_W + x) as usize] = b_q * 16 + a_q;
        }
    }
    let png = encode_indexed_png(CAUSTIC_W, CAUSTIC_H, &plte, &trns, &indices);
    format!("data:image/png;base64,{}", encode_base64(&png))
}

fn encode_indexed_png(width: u32, height: u32, plte: &[u8], trns: &[u8], indices: &[u8]) -> Vec<u8> {
    fn crc32(parts: &[&[u8]]) -> u32 {
        static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
        let table = TABLE.get_or_init(|| {
            std::array::from_fn(|n| {
                let mut c = n as u32;
                for _ in 0..8 {
                    c = if c & 1 == 1 {
                        0xEDB8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
                c
            })
        });
        let mut crc = !0u32;
        for part in parts {
            for &b in *part {
                crc = table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
            }
        }
        !crc
    }

    fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
    }

    let row_len = width as usize;
    let raw_len = (row_len + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for row in indices.chunks_exact(row_len) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    // Stored zlib stream (RFC 1950 + uncompressed deflate blocks) with valid Adler-32.
    let mut zlib = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut adler_a: u32 = 1;
    let mut adler_b: u32 = 0;
    for &byte in &raw {
        adler_a = (adler_a + u32::from(byte)) % 65521;
        adler_b = (adler_b + adler_a) % 65521;
    }
    let mut offset = 0usize;
    while offset < raw.len() {
        let len = (raw.len() - offset).min(65535);
        let is_final = u8::from(offset + len == raw.len());
        let l16 = len as u16;
        zlib.push(is_final);
        zlib.extend_from_slice(&l16.to_le_bytes());
        zlib.extend_from_slice(&(!l16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + len]);
        offset += len;
    }
    zlib.extend_from_slice(&((adler_b << 16) | adler_a).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + plte.len() + trns.len() + 96);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 3; // indexed-color (PLTE)
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"PLTE", plte);
    write_chunk(&mut out, b"tRNS", trns);
    write_chunk(&mut out, b"IDAT", &zlib);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[inline]
fn rgba(r: u8, g: u8, b: u8, a: u8) -> Hsla {
    Hsla::from(Rgba {
        r: f32::from(r) / 255.0,
        g: f32::from(g) / 255.0,
        b: f32::from(b) / 255.0,
        a: f32::from(a) / 255.0,
    })
}

#[inline]
fn pt(x: f32, y: f32) -> Point<Points> {
    Point::new(Points(x), Points(y))
}

#[inline]
fn bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<Points> {
    Bounds::new(pt(x, y), Size::new(Points(w), Points(h)))
}

fn radial_grad(cx: f32, cy: f32, r: f32, stops: &[(f32, Hsla)]) -> CanvasGradient {
    let mut g = CanvasGradient::radial(pt(cx, cy), Points(0.0), pt(cx, cy), Points(r));
    for &(off, color) in stops {
        g = g.add_color_stop(Percentage(off), color);
    }
    g
}

fn linear_grad(x0: f32, y0: f32, x1: f32, y1: f32, stops: &[(f32, Hsla)]) -> CanvasGradient {
    let mut g = CanvasGradient::linear(pt(x0, y0), pt(x1, y1));
    for &(off, color) in stops {
        g = g.add_color_stop(Percentage(off), color);
    }
    g
}

/// Builds a native [`Painter`] drawing of the current OpenOPPAI physics lab fitted into `width x height`.
pub fn paint_lab_canvas(
    physics: &OpenOppaiPhysics,
    width: f32,
    height: f32,
    hands: &[TrackedHand],
) -> Painter {
    let assets = shared_canvas_assets();
    let wf = width.max(1.0);
    let hf = height.max(1.0);
    let scale = (wf / (STAGE_WIDTH as f32)).min(hf / (STAGE_HEIGHT as f32));
    let ox = (wf - (STAGE_WIDTH as f32) * scale) * 0.5;
    let oy = (hf - (STAGE_HEIGHT as f32) * scale) * 0.5;

    let mut p = Painter::new().save().translate(ox, oy).scale(scale, scale);
    p = draw_grid(p);
    let thin = wf < 500.0;
    for body in physics.bodies() {
        p = draw_body(p, physics, body, assets, thin);
    }
    for hand in hands {
        p = draw_hand_overlay(p, hand);
    }
    p.restore()
}

fn draw_grid(p: Painter) -> Painter {
    let grad = linear_grad(
        0.0,
        485.0,
        0.0,
        755.0,
        &[
            (0.0, rgba(0x00, 0x69, 0x4E, 0x14)),
            (0.6, rgba(0x00, 0x69, 0x4E, 0x75)),
            (1.0, rgba(0x00, 0x69, 0x4E, 0x00)),
        ],
    );
    let mut p = p.save().stroke_style(grad).line_width(1.25).begin_path();
    for i in -24..=24 {
        let fi = i as f32;
        p = p
            .move_to(600.0 + 35.0 * fi, 485.0)
            .line_to(600.0 + 118.0 * fi, 755.0);
    }
    let mut y = 485.0f32;
    while y < 755.0 {
        p = p.move_to(0.0, y).line_to(1200.0, y);
        y += 8.0 + (y - 485.0) * 0.155;
    }
    p.stroke().restore()
}

fn draw_shadow(p: Painter, cx: f32, r: f32, lift: f32, caustic_uri: &str) -> Painter {
    let w = (r * 1.16).min(264.0);
    let grad = radial_grad(
        0.0,
        0.0,
        w,
        &[
            (0.0, rgba(0x68, 0xD9, 0x90, 0x88)),
            (0.56, rgba(0x11, 0x89, 0x66, 0x88)),
            (0.78, rgba(0x00, 0x56, 0x41, 0x55)),
            (1.0, rgba(0x00, 0x56, 0x41, 0x00)),
        ],
    );
    let alpha = (0.95 - lift * 0.22).clamp(0.0, 1.0);
    p.save()
        .translate(cx, (FLOOR_Y as f32) + 30.0)
        .scale(1.0, 0.235)
        .fill_style(grad)
        .begin_path()
        .ellipse(
            pt(0.0, 0.0),
            Size::new(Points(w), Points(w)),
            Radians(0.0),
            Radians(0.0),
            Radians(2.0 * PI),
            false,
        )
        .fill()
        .global_alpha(alpha)
        .draw_image(caustic_uri, bounds(-w, -w * 0.74, w * 2.0, w * 1.7))
        .restore()
}

struct ProfileGeom {
    w: f64,
    h: f64,
    depth: f64,
    r: f64,
    dent: f64,
    softness: f64,
}

fn trace_profile(mut p: Painter, body: &DomeBody, geom: ProfileGeom) -> Painter {
    p = p.begin_path();
    for i in 0..=80 {
        let t = std::f64::consts::PI * (i as f64) / 80.0;
        let u = -t.cos();
        let px = (geom.w * u) as f32;
        let py = (-geom.h * t.sin() + body.bulge(u, geom.r, geom.dent, geom.softness)) as f32;
        if i == 0 {
            p = p.move_to(px, py);
        } else {
            p = p.line_to(px, py);
        }
    }
    let wf = geom.w as f32;
    let df = geom.depth as f32;
    p.bezier_curve_to(pt(wf, df * 0.78), pt(wf * 0.76, df), pt(0.0, df))
        .bezier_curve_to(pt(-wf * 0.76, df), pt(-wf, df * 0.78), pt(-wf, 0.0))
        .close_path()
}

fn draw_arrow(p: Painter, x: f32, y: f32, dx: f32, dy: f32) -> Painter {
    let length = dx.hypot(dy);
    if length < 24.0 {
        return p;
    }
    let grad = linear_grad(
        0.0,
        0.0,
        length,
        0.0,
        &[
            (0.0, rgba(0x00, 0x6D, 0x52, 0x88)),
            (1.0, rgba(0x00, 0x58, 0x42, 0xFF)),
        ],
    );
    p.save()
        .translate(x, y)
        .rotate(dy.atan2(dx))
        .fill_style(grad)
        .begin_path()
        .move_to(0.0, -2.0)
        .line_to(length - 17.0, -5.0)
        .line_to(length - 23.0, -13.0)
        .line_to(length, 0.0)
        .line_to(length - 23.0, 13.0)
        .line_to(length - 17.0, 5.0)
        .line_to(0.0, 2.0)
        .close_path()
        .fill()
        .restore()
}

fn draw_body(
    mut p: Painter,
    physics: &OpenOppaiPhysics,
    body: &DomeBody,
    assets: &SharedCanvasAssets,
    thin: bool,
) -> Painter {
    let cfg = physics.config();
    let preview = physics.is_preview();
    let preview_weight = physics.preview_weight();
    let softness = cfg.softness();

    let raw_y = body.y + body.side * 0.49 * preview_weight;
    let y = 0.395 * (raw_y / 0.395).tanh();
    let x = 0.034 * (body.x / 0.034).tanh();
    let r = cfg.radius();
    let lift = y.max(0.0) * 1.92;
    let stretch = 1.0 + y * if y < 0.0 { 0.76 } else { 0.27 };
    let w = r / stretch.sqrt();
    let h = r * (1.04 + cfg.stiffness * 0.001) * stretch;
    let depth = w * 0.162;
    let cx = 600.0 + body.side * DOME_OFFSET_X + x * r;
    let base = FLOOR_Y - lift * r;
    let dent = (-y).max(0.0) * r * (0.39 + 0.2 * softness);
    let top = base - h + body.bulge(0.0, r, dent, softness);

    let wf = w as f32;
    let hf = h as f32;
    let df = depth as f32;
    let xf = x as f32;
    let yf = y as f32;

    p = draw_shadow(p, cx as f32, wf, lift as f32, &assets.caustic_uri);
    p = p.save().translate(cx as f32, base as f32);

    if preview {
        p = p.line_width(1.6);
        for n in 1..=4 {
            let f = (n as f32) / 4.0;
            let alpha = ((0.33 - 0.18 * f) * 255.0).round() as u8;
            p = p.stroke_color(rgba(31, 163, 119, alpha)).begin_path();
            p = if y > 0.0 {
                p.ellipse(
                    pt(0.0, ((FLOOR_Y - base) as f32) * f),
                    Size::new(Points(wf * (1.0 - 0.09 * f)), Points(df)),
                    Radians(0.0),
                    Radians(0.0),
                    Radians(PI),
                    false,
                )
            } else {
                p.ellipse(
                    pt(0.0, 0.0),
                    Size::new(Points(wf * (1.0 - 0.1 * f)), Points(hf + ((r as f32) * 1.48 - hf) * f)),
                    Radians(0.0),
                    Radians(PI),
                    Radians(2.0 * PI),
                    false,
                )
            };
            p = p.stroke();
        }
    }

    // Dome profile outline + clip region.
    p = trace_profile(
        p,
        body,
        ProfileGeom {
            w,
            h,
            depth,
            r,
            dent,
            softness,
        },
    )
    .stroke_color(rgba(0x00, 0x62, 0x44, 0x99))
    .line_width(2.0)
    .stroke()
    .save()
    .clip();

    // Base radial translucent gel shading.
    let gel_base = radial_grad(
        -0.15,
        -0.48,
        1.23,
        &[
            (0.0, rgba(0x74, 0xD8, 0xA7, 0xFF)),
            (0.48, rgba(0x49, 0xC4, 0x93, 0xFF)),
            (0.68, rgba(0x1E, 0xAA, 0x80, 0xFF)),
            (0.83, rgba(0x8C, 0xE5, 0xAE, 0xFF)),
            (1.0, rgba(0xE9, 0xFF, 0xDF, 0xFF)),
        ],
    );
    let gel_sheen = radial_grad(
        -0.55,
        -0.78,
        0.89,
        &[
            (0.0, rgba(0xEF, 0xFF, 0xFF, 0xE3)),
            (0.48, rgba(0xBD, 0xFF, 0xDA, 0x66)),
            (1.0, rgba(0xFF, 0xFF, 0xFF, 0x00)),
        ],
    );
    let rim_grad = linear_grad(
        0.0,
        -hf * 0.55,
        0.0,
        df,
        &[
            (0.0, rgba(0xDC, 0xFF, 0xAE, 0x00)),
            (0.57, rgba(0x7F, 0xFF, 0x9A, 0x44)),
            (0.87, rgba(0xBA, 0xFF, 0xAC, 0xCC)),
            (0.96, rgba(0x2D, 0xA4, 0x79, 0xBB)),
            (1.0, rgba(0xEB, 0xFF, 0xE1, 0xFF)),
        ],
    );

    p = p
        .save()
        .scale(wf, hf)
        .fill_style(gel_base)
        .fill_rect(-1.0, -1.0, 2.0, 2.0)
        .fill_style(gel_sheen)
        .fill_rect(-1.0, -1.0, 2.0, 2.0)
        .restore()
        .fill_style(rim_grad)
        .fill_rect(-wf, -hf, 2.0 * wf, hf + df)
        .draw_image(
            &assets.caustic_uri,
            bounds((-1.27 + xf) * wf, (-0.61 + yf * 0.12) * hf, 2.6 * wf, hf * 0.88 + df * 1.6),
        )
        .global_alpha(0.35)
        .draw_image(
            &assets.caustic_uri,
            bounds((-1.08 - xf) * wf, -hf * 0.42, 2.1 * wf, hf * 0.6 + df),
        )
        .global_alpha(1.0);

    // Optional geodesic hemisphere mesh overlay.
    if cfg.show_mesh {
        let angle = body.side * 0.19 + x * 1.8;
        let ca = angle.cos();
        let sa = angle.sin();
        let projected: Vec<[f32; 3]> = assets
            .mesh
            .points
            .iter()
            .map(|&[a, b, c]| {
                let u = a * ca - c * sa;
                let z = a * sa + c * ca;
                let span = (1.0 - u * u).max(0.0).sqrt();
                let height = if span > 1e-5 {
                    (h - body.bulge(u, r, dent, softness) / span).max(depth + 1.0)
                } else {
                    h
                };
                let vertical = (height * height - depth * depth).max(1.0).sqrt();
                [
                    (w * u) as f32,
                    (-vertical * b + depth * z) as f32,
                    (z + depth / vertical * b) as f32,
                ]
            })
            .collect();

        p = p.line_width(if thin { 2.1 } else { 1.4 });
        // Back edges
        p = p.stroke_color(rgba(0xE6, 0xFF, 0xF7, 0x55)).begin_path();
        for &(i, j) in &assets.mesh.edges {
            let pa = projected[i];
            let pb = projected[j];
            if pa[2] + pb[2] < 0.0 {
                p = p.move_to(pa[0], pa[1]).line_to(pb[0], pb[1]);
            }
        }
        p = p.stroke();

        // Front edges
        p = p
            .stroke_color(rgba(0x00, 0x58, 0x49, if thin { 0xC4 } else { 0xAB }))
            .begin_path();
        for &(i, j) in &assets.mesh.edges {
            let pa = projected[i];
            let pb = projected[j];
            if pa[2] + pb[2] >= 0.0 {
                p = p.move_to(pa[0], pa[1]).line_to(pb[0], pb[1]);
            }
        }
        p = p.stroke();

        // Front vertices
        let dot = if thin { 3.6 } else { 2.8 };
        p = p.fill_color(rgba(0x00, 0x4F, 0x40, 0xFF)).begin_path();
        for &[u, v, z] in &projected {
            if z < 0.0 {
                continue;
            }
            p = p.move_to(u + dot, v).arc(u, v, dot, 0.0, 2.0 * PI);
        }
        p = p.fill();
    }

    // Specular highlight cluster.
    let spec_glow = radial_grad(
        0.0,
        0.0,
        0.34,
        &[
            (0.0, rgba(0xFF, 0xFF, 0xFF, 0xA6)),
            (1.0, rgba(0xFF, 0xFF, 0xFF, 0x00)),
        ],
    );
    p = p
        .translate(-wf * 0.5, -hf * 0.69 + (dent as f32) * 0.22)
        .scale(wf, hf)
        .rotate(-0.59)
        .transform([1.0, 0.0, -0.38, 1.0, 0.0, 0.0])
        .scale(1.0, 0.55)
        .fill_style(spec_glow)
        .begin_path()
        .ellipse(
            pt(0.0, 0.0),
            Size::new(Points(0.34), Points(0.34)),
            Radians(0.0),
            Radians(0.0),
            Radians(2.0 * PI),
            false,
        )
        .fill()
        .fill_color(rgba(0xFF, 0xFF, 0xFF, 0xCE))
        .begin_path()
        .ellipse(
            pt(0.0, 0.0),
            Size::new(Points(0.18), Points(0.12)),
            Radians(0.0),
            Radians(0.0),
            Radians(2.0 * PI),
            false,
        )
        .fill()
        .fill_color(rgba(0xFF, 0xFF, 0xFF, 0xFF))
        .begin_path()
        .ellipse(
            pt(0.23, 0.0),
            Size::new(Points(0.034), Points(0.038)),
            Radians(0.0),
            Radians(0.0),
            Radians(2.0 * PI),
            false,
        )
        .fill()
        .restore()
        .restore();

    let strength = if preview {
        1.0
    } else {
        (body.vy.abs() * 0.24).min(1.0)
    } as f32;
    if strength < 0.08 || (!preview && cfg.gentle()) {
        return p;
    }

    let cxf = cx as f32;
    let topf = top as f32;
    let basef = base as f32;
    p = p.save().global_alpha(strength);
    if if preview { y < 0.0 } else { body.vy < 0.0 } {
        p = draw_arrow(p, cxf, (topf - 159.0).max(16.0), 0.0, (topf - 38.0).min(132.0));
        for sign in [-1.0f32, 1.0] {
            p = draw_arrow(p, cxf + sign * wf * 0.46, topf - 92.0, -sign * 16.0, 74.0);
            if y < 0.0 {
                p = draw_arrow(
                    p,
                    cxf + sign * wf * 0.86,
                    basef - 18.0,
                    sign * (263.0 - wf * 0.86).min(70.0),
                    -9.0,
                );
            }
        }
    } else {
        p = draw_arrow(p, cxf, topf - 10.0, 0.0, -(topf - 48.0).min(94.0));
    }

    for sign in [-1.0f32, 1.0] {
        p = p
            .save()
            .translate(cxf + sign * wf * 0.8, basef - hf * 0.71)
            .scale(sign, 1.0)
            .fill_color(rgba(0x00, 0x58, 0x42, 0xFF));
        for _ in 0..2 {
            p = p
                .begin_path()
                .move_to(0.0, -25.0)
                .quadratic_curve_to(pt(34.0, -19.0), pt(42.0, 27.0))
                .quadratic_curve_to(pt(30.0, -11.0), pt(0.0, -25.0))
                .fill()
                .translate(17.0, -15.0);
        }
        p = p.restore();
    }
    p.restore()
}

fn draw_hand_overlay(mut p: Painter, hand: &TrackedHand) -> Painter {
    if hand.landmarks.len() < 21 {
        return p;
    }
    const CHAINS: [&[usize]; 6] = [
        &[0, 1, 2, 3, 4],
        &[0, 5, 6, 7, 8],
        &[5, 9, 10, 11, 12],
        &[9, 13, 14, 15, 16],
        &[13, 17, 18, 19, 20],
        &[17, 0],
    ];
    p = p
        .save()
        .line_cap(LineCap::Round)
        .line_join(LineJoin::Round)
        .begin_path();
    for chain in CHAINS {
        for (j, &idx) in chain.iter().enumerate() {
            let pt = hand.landmarks[idx];
            if j == 0 {
                p = p.move_to(pt.x as f32, pt.y as f32);
            } else {
                p = p.line_to(pt.x as f32, pt.y as f32);
            }
        }
    }
    p = p
        .line_width(13.0)
        .stroke_color(rgba(0xFF, 0xFF, 0xFF, 0x99))
        .stroke()
        .line_width(7.0)
        .stroke_color(rgba(0x06, 0x4C, 0x50, 0xAA))
        .stroke()
        .line_width(3.0)
        .stroke_color(rgba(0xFF, 0xFF, 0xFF, 0xFF));

    for (i, pt) in hand.landmarks.iter().enumerate() {
        let tip = i > 0 && i % 4 == 0;
        let force = hand.pressures.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let radius = if tip { 14.0 } else { 6.0 };
        let fill = if tip {
            if force > 0.0 {
                Hsla {
                    h: ((163.0 - 131.0 * force) / 360.0) as f32,
                    s: 0.93,
                    l: 0.48,
                    a: 1.0,
                }
            } else {
                rgba(0x00, 0xBF, 0xA3, 0xFF)
            }
        } else {
            rgba(0x13, 0x53, 0x5B, 0xFF)
        };
        p = p
            .fill_color(fill)
            .begin_path()
            .arc(pt.x as f32, pt.y as f32, radius, 0.0, 2.0 * PI)
            .fill()
            .stroke();
    }
    p.restore()
}
