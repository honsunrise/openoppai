//! Integration and numerical parity tests for `openoppai`.

#[cfg(feature = "natupy")]
use std::f64::consts::PI;

#[cfg(feature = "render")]
use openoppai::render_lab_rgba;
#[cfg(feature = "natupy")]
use openoppai::{
    AT_REST, BreastSide, CONDITIONS, Condition, POINTS, SwayModel, VOLUMES_ML, arm_swing, drive_from_poses,
    mesh_for_level,
};
use openoppai::{
    ContactPoint, FreehandRecognizer, LabConfig, OpenOppaiError, OpenOppaiPhysics, PinchRecognizer, Point2,
    Side, viewport_x_to_stage_offset,
};

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.15}, expected={expected:.15}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

#[test]
fn physics_bounce_hold_freehand_and_settle() {
    let mut sim = OpenOppaiPhysics::new(LabConfig::default()).expect("valid default config");
    assert!(sim.is_preview());
    assert_eq!(sim.trials(), 0);
    assert!(!sim.is_active());

    sim.bounce(Side::Left);
    assert!(!sim.is_preview());
    assert_eq!(sim.trials(), 1);
    assert!(sim.is_active());
    let snap = sim.snapshot();
    assert!(snap.left.vy < 0.0, "left vy should be negative after bounce");
    assert!(snap.right.vy < 0.0, "right dome receives 0.13 coupling");
    assert!(snap.left.vy.abs() > snap.right.vy.abs() * 5.0);

    sim.begin_hold(260.0);
    assert_eq!(sim.trials(), 2);
    for _ in 0..30 {
        assert!(sim.step(1.0 / 60.0).expect("step"));
    }
    sim.move_hold(340.0);
    for _ in 0..20 {
        assert!(sim.step(1.0 / 60.0).expect("step"));
    }
    let held = sim.snapshot();
    assert!(held.right.pressure > 0.05, "hold should build pressure");
    assert!(held.right.y < 0.0, "hold should depress right dome");

    sim.release_hold();
    let mut settled = false;
    for _ in 0..600 {
        if !sim.step(1.0 / 60.0).expect("step") {
            settled = true;
            break;
        }
    }
    assert!(settled, "simulation must settle to rest after release");
    assert!(!sim.is_active());

    let contacts = vec![
        ContactPoint {
            side: "left".to_owned(),
            u: -0.1,
            force: 0.7,
            speed: 0.4,
        },
        ContactPoint {
            side: "left".to_owned(),
            u: 0.25,
            force: 0.5,
            speed: 0.2,
        },
    ];
    sim.press_contacts(&contacts, true).expect("press contacts");
    assert_eq!(sim.trials(), 3);
    for _ in 0..15 {
        sim.step(1.0 / 60.0).expect("step");
    }
    assert!(sim.snapshot().left.blend > 0.5);
    sim.press_contacts(&[], true).expect("release freehand");
    for _ in 0..300 {
        sim.step(1.0 / 60.0).expect("step");
    }

    sim.reset();
    assert!(sim.is_preview());
    assert_eq!(sim.trials(), 0);
    assert_eq!(sim.preview_weight(), 1.0);
    assert_near(viewport_x_to_stage_offset(320.0, 640.0, 400.0), 0.0, 1e-9, "center x");
}

#[test]
fn physics_rejects_invalid_config_and_inputs() {
    let bad = LabConfig {
        size: 50.0,
        ..LabConfig::default()
    };
    assert!(matches!(OpenOppaiPhysics::new(bad), Err(OpenOppaiError::InvalidArgument(_))));

    let bad_stiff = LabConfig {
        stiffness: 0.0,
        ..LabConfig::default()
    };
    assert!(matches!(
        OpenOppaiPhysics::new(bad_stiff),
        Err(OpenOppaiError::InvalidArgument(_))
    ));

    let mut sim = OpenOppaiPhysics::new(LabConfig::default()).expect("default");
    assert!(matches!(sim.step(-0.01), Err(OpenOppaiError::InvalidArgument(_))));
    assert!(matches!(sim.step(f64::NAN), Err(OpenOppaiError::InvalidArgument(_))));
    assert!(matches!(
        sim.press_contacts(
            &[ContactPoint {
                side: "both".to_owned(),
                u: 0.0,
                force: 0.5,
                speed: 0.0,
            }],
            true
        ),
        Err(OpenOppaiError::InvalidArgument(_))
    ));
}

#[cfg(feature = "render")]
#[test]
fn renderer_produces_non_empty_straight_rgba_and_tracks_state_changes() {
    let mut sim = OpenOppaiPhysics::new(LabConfig::default()).expect("default");
    let frame_preview = render_lab_rgba(&sim, 640, 400, &[]).expect("render preview");
    assert_eq!(frame_preview.len(), 640 * 400 * 4);
    let non_transparent = frame_preview
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 0)
        .count();
    assert!(
        non_transparent > 40_000,
        "expected substantial rendered dome and grid pixels, got {non_transparent}"
    );

    sim.bounce(Side::Right);
    for _ in 0..8 {
        sim.step(1.0 / 60.0).expect("step");
    }
    let frame_moved = render_lab_rgba(&sim, 640, 400, &[]).expect("render moved");
    assert_ne!(frame_preview, frame_moved, "motion must visibly change rendered frame");

    assert!(matches!(
        render_lab_rgba(&sim, 0, 400, &[]),
        Err(OpenOppaiError::RenderFailed(_))
    ));
}

fn synthetic_hand(wrist_x: f64, wrist_y: f64, thumb_index_gap: f64, tip_y_offset: f64) -> Vec<Point2> {
    let mut pts = vec![
        Point2 {
            x: wrist_x,
            y: wrist_y
        };
        21
    ];
    pts[5] = Point2 {
        x: wrist_x - 0.06,
        y: wrist_y - 0.08,
    };
    pts[9] = Point2 {
        x: wrist_x,
        y: wrist_y - 0.10,
    };
    pts[17] = Point2 {
        x: wrist_x + 0.06,
        y: wrist_y - 0.08,
    };
    pts[4] = Point2 {
        x: wrist_x - thumb_index_gap * 0.5,
        y: wrist_y + tip_y_offset,
    };
    pts[8] = Point2 {
        x: wrist_x + thumb_index_gap * 0.5,
        y: wrist_y + tip_y_offset,
    };
    pts[12] = Point2 {
        x: wrist_x,
        y: wrist_y + tip_y_offset,
    };
    pts[16] = Point2 {
        x: wrist_x + 0.02,
        y: wrist_y + tip_y_offset,
    };
    pts[20] = Point2 {
        x: wrist_x + 0.04,
        y: wrist_y + tip_y_offset,
    };
    pts
}

#[test]
fn pinch_and_freehand_gesture_recognizers_drive_physics() {
    let mut pinch = PinchRecognizer::new();
    let open_hand = synthetic_hand(0.75, 0.55, 0.09, -0.04);
    let closed_hand = synthetic_hand(0.75, 0.55, 0.02, -0.04);

    let s1 = pinch.sample(Some(&open_hand), 100.0, 4.0 / 3.0).expect("open");
    assert!(s1.tracked && !s1.pinched && s1.action == "none");

    let s2 = pinch.sample(Some(&closed_hand), 140.0, 4.0 / 3.0).expect("begin");
    assert!(s2.pinched && !s2.holding && s2.action == "begin");

    let s3 = pinch.sample(Some(&closed_hand), 320.0, 4.0 / 3.0).expect("hold");
    assert!(s3.pinched && s3.holding && s3.action == "move");

    let s4 = pinch.sample(Some(&open_hand), 360.0, 4.0 / 3.0).expect("end");
    assert!(!s4.pinched && s4.action == "end");

    let mut sim = OpenOppaiPhysics::new(LabConfig::default()).expect("default");
    let mut freehand = FreehandRecognizer::new();
    let pressing_hand = synthetic_hand(0.73, 0.65, 0.03, 0.02);
    let out = freehand
        .sample(std::slice::from_ref(&pressing_hand), 1000.0, sim.geometry())
        .expect("freehand sample");
    assert!(out.visible);
    assert!(!out.contacts.is_empty());
    sim.press_contacts(&out.contacts, out.visible)
        .expect("apply contacts");
    sim.step(1.0 / 60.0).expect("step");

    #[cfg(feature = "render")]
    {
        let rgba = render_lab_rgba(&sim, 480, 300, &out.hands).expect("render with hand overlay");
        assert_eq!(rgba.len(), 480 * 300 * 4);
    }
}

#[cfg(feature = "natupy")]
#[test]
fn natupy_all_36_models_load_and_enforce_adult_guard() {
    assert!(matches!(
        SwayModel::new(400.0, Condition::Bra, false, BreastSide::L, 1.0, 1.0),
        Err(OpenOppaiError::NotAdult(_))
    ));
    assert!(matches!(
        SwayModel::new(450.0, Condition::Bra, true, BreastSide::L, 1.0, 1.0),
        Err(OpenOppaiError::InvalidArgument(_))
    ));

    for &vol in &VOLUMES_ML {
        for &cond_str in &CONDITIONS {
            let cond = Condition::parse(cond_str).expect("valid condition");
            let mut model = SwayModel::new(vol, cond, true, BreastSide::L, 1.0, 1.0)
                .unwrap_or_else(|e| panic!("failed loading {vol}_{cond_str}: {e}"));
            let rest = model.rest();
            assert_eq!(rest.len(), POINTS.len());
            let disp = model.step(1.0 / 60.0, AT_REST, 0.0).expect("step at rest");
            for pt in disp {
                assert!(pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite());
            }
        }
    }
}

#[cfg(feature = "natupy")]
#[test]
fn natupy_matches_upstream_python_reference_within_1e12() {
    let n = 30usize;
    let fps = 60.0;
    let mut positions = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    for i in 0..n {
        let phase = 2.0 * PI * (i as f64) / (n as f64);
        positions.push([
            0.01 * phase.sin(),
            0.04 * (2.0 * phase).sin(),
            0.015 * phase.cos(),
        ]);
        let yaw = 0.08 * phase.sin();
        let pitch = 0.04 * (2.0 * phase).cos();
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let (cp, sp) = (pitch.cos(), pitch.sin());
        rotations.push([[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]]);
    }

    let drives_open = drive_from_poses(&positions, &rotations, fps, false).expect("open drives");
    let drives_loop = drive_from_poses(&positions, &rotations, fps, true).expect("loop drives");

    let expected_open_0 = [
        0.3295228766390899,
        0.7391279957628829,
        2.935231551681643,
        -0.207486118025542,
        0.9972458529455912,
        -0.03818414955886185,
        -22.745829452249136,
        -2.601621091952828,
        0.47881357839278105,
    ];
    for i in 0..9 {
        assert_near(drives_open[0][i], expected_open_0[i], 1e-11, &format!("drive_open[0][{i}]"));
    }

    let expected_loop_0 = [
        1.2760117198973298e-7,
        -9.703739359365112,
        2.7676363991889987,
        -4.163336342344337e-16,
        0.9972458529455903,
        -0.03818414955886183,
        -24.89833416306499,
        9.992007221626409e-14,
        -2.914335439641036e-15,
    ];
    for i in 0..9 {
        assert_near(drives_loop[0][i], expected_loop_0[i], 1e-11, &format!("drive_loop[0][{i}]"));
    }

    type ParityCase = (f64, Condition, BreastSide, f64, f64, [f64; 3], [f64; 3], [f64; 3]);
    let cases: &[ParityCase] = &[
        (
            400.0,
            Condition::Bra,
            BreastSide::L,
            1.0,
            1.0,
            [
                0.005564305859027101,
                -0.014469703300828897,
                -0.00036638578548635337,
            ],
            [0.0010722988838451257, -0.004212912308198723, 0.001276911861746438],
            [0.00151784495861858, -0.008263502827951597, -0.0004136377323913996],
        ),
        (
            400.0,
            Condition::Bra,
            BreastSide::R,
            1.35,
            0.6,
            [
                -0.006612989148241318,
                -0.015479343784322813,
                -0.002596799773210879,
            ],
            [
                -0.00034001376682162704,
                -0.004620300216769437,
                0.0016537052437984162,
            ],
            [
                -0.0008241482020683538,
                -0.009093994362286093,
                -2.275200186466512e-5,
            ],
        ),
        (
            743.54,
            Condition::None,
            BreastSide::L,
            1.0,
            1.0,
            [0.02949655259378057, -0.005742400226951956, -0.022370787023570933],
            [0.005614839379369458, -0.004880648647421037, 0.0015604945011438729],
            [0.02250471924422007, -0.009147848284786929, -0.01615649835673453],
        ),
        (
            100.0,
            Condition::Sports,
            BreastSide::L,
            1.5,
            0.5,
            [
                -0.00010627288294307475,
                -0.005650232009556785,
                0.000743556921967534,
            ],
            [
                -7.971934283548322e-5,
                -0.004504510150501371,
                0.0011961565441178871,
            ],
            [
                0.0003450108169257264,
                -0.004561929320199045,
                0.0005299852188048647,
            ],
        ),
        (
            984.55,
            Condition::Bikini,
            BreastSide::R,
            1.0,
            1.0,
            [
                -0.00982613449749603,
                -0.0037174617244568084,
                -0.007312104821902876,
            ],
            [
                -0.002653749241691588,
                -0.002023215289334035,
                0.0005417421868716325,
            ],
            [
                -0.005439728190991006,
                -0.010527938355205952,
                -0.0071133662505515685,
            ],
        ),
    ];

    let idx_t1 = POINTS.iter().position(|&p| p == "T1").unwrap();
    let idx_n3 = POINTS.iter().position(|&p| p == "N3").unwrap();
    let idx_b3 = POINTS.iter().position(|&p| p == "B3").unwrap();

    for &(vol, cond, side, soft, damp, exp_n3, exp_t1, exp_b3) in cases {
        let mut model = SwayModel::new(vol, cond, true, side, soft, damp).expect("model");
        let mut last = model.rest();
        for (i, &d) in drives_loop.iter().enumerate() {
            let phase = 2.0 * PI * (i as f64) / (n as f64);
            let arm = arm_swing(25.0 * phase.sin(), -25.0 * phase.sin());
            last = model.step(1.0 / fps, d, arm).expect("step");
        }
        let tag = format!("{vol}_{}_{}", cond.as_str(), side.as_str());
        assert_near(last[idx_n3].x, exp_n3[0], 1e-12, &format!("{tag} N3.x"));
        assert_near(last[idx_n3].y, exp_n3[1], 1e-12, &format!("{tag} N3.y"));
        assert_near(last[idx_n3].z, exp_n3[2], 1e-12, &format!("{tag} N3.z"));
        assert_near(last[idx_t1].x, exp_t1[0], 1e-12, &format!("{tag} T1.x"));
        assert_near(last[idx_t1].y, exp_t1[1], 1e-12, &format!("{tag} T1.y"));
        assert_near(last[idx_t1].z, exp_t1[2], 1e-12, &format!("{tag} T1.z"));
        assert_near(last[idx_b3].x, exp_b3[0], 1e-12, &format!("{tag} B3.x"));
        assert_near(last[idx_b3].y, exp_b3[1], 1e-12, &format!("{tag} B3.y"));
        assert_near(last[idx_b3].z, exp_b3[2], 1e-12, &format!("{tag} B3.z"));

        let pos = model.positions(&last);
        let rest = model.rest();
        assert_near(pos[idx_n3].y, rest[idx_n3].y + last[idx_n3].y, 1e-15, "positions N3.y");
    }
}

#[cfg(feature = "natupy")]
#[test]
fn natupy_subdivision_interpolates_all_19_keypoints_and_deduplicates_edges() {
    let model = SwayModel::new(400.0, Condition::Bra, true, BreastSide::L, 1.0, 1.0).expect("model");
    let rest = model.rest_coords();
    let disp = [5.0; 19];
    let mut sub_pos = Vec::new();
    let mut sub_disp = Vec::new();

    for (level, expected_tris) in [(0, 26), (1, 104), (2, 416), (3, 1664)] {
        let mesh = mesh_for_level(level);
        assert_eq!(mesh.triangles.len(), expected_tris);
        assert!(mesh.unique_edges.len() < mesh.triangles.len() * 3);
        mesh.evaluate_into(&rest, &disp, &mut sub_pos, &mut sub_disp);
        for i in 0..19 {
            for axis in 0..3 {
                assert_near(sub_pos[i][axis], rest[i][axis], 1e-12, &format!("lvl{level} pt{i}[{axis}]"));
            }
        }
    }
}

#[test]
fn invalid_inputs_do_not_mutate_physics_or_gesture_state() {
    let mut sim = OpenOppaiPhysics::new(LabConfig::default()).expect("default");
    assert!(sim.is_preview() && !sim.is_active());
    let bad_contact = ContactPoint {
        side: "both".to_owned(),
        u: 0.0,
        force: 0.5,
        speed: 0.2,
    };
    assert!(sim.press_contacts(&[bad_contact], true).is_err());
    assert!(sim.is_preview() && !sim.is_active());

    let mut pinch = PinchRecognizer::new();
    let open = synthetic_hand(0.75, 0.55, 0.09, -0.04);
    let closed = synthetic_hand(0.75, 0.55, 0.02, -0.04);
    assert!(pinch.sample(Some(&open), 100.0, 4.0 / 3.0).expect("open").tracked);
    assert_eq!(
        pinch
            .sample(Some(&closed), 140.0, 4.0 / 3.0)
            .expect("begin")
            .action,
        "begin"
    );

    assert!(pinch.sample(Some(&closed[..5]), 500.0, 4.0 / 3.0).is_err());
    let mut nan_hand = closed.clone();
    nan_hand[4].x = f64::NAN;
    assert!(pinch.sample(Some(&nan_hand), 500.0, 4.0 / 3.0).is_err());

    let moved = pinch.sample(Some(&closed), 180.0, 4.0 / 3.0).expect("move");
    assert!(moved.pinched && moved.action == "move");

    let mut freehand = FreehandRecognizer::new();
    let geom = sim.geometry();
    let pressing = synthetic_hand(0.73, 0.65, 0.03, 0.02);
    assert!(
        freehand
            .sample(std::slice::from_ref(&pressing), 1000.0, geom)
            .expect("first")
            .visible
    );
    assert!(freehand.sample(&[pressing[..3].to_vec()], 2000.0, geom).is_err());
    assert!(freehand.sample(&[nan_hand], 2000.0, geom).is_err());
    assert!(freehand.sample(&[pressing], 1030.0, geom).expect("next").visible);

    let mut pinch_gap = PinchRecognizer::new();
    assert!(
        pinch_gap
            .sample(Some(&open), 100.0, 4.0 / 3.0)
            .expect("open")
            .tracked
    );
    assert_eq!(
        pinch_gap
            .sample(Some(&closed), 140.0, 4.0 / 3.0)
            .expect("begin")
            .action,
        "begin"
    );
    let recovered = pinch_gap.sample(Some(&open), 500.0, 4.0 / 3.0).expect("recover");
    assert!(recovered.tracked && !recovered.pinched && recovered.action == "cancel");

    let mut held_sim = OpenOppaiPhysics::new(LabConfig::default()).expect("default");
    held_sim.begin_hold(-280.0);
    let trials_before = held_sim.trials();
    held_sim.rest();
    assert_eq!(held_sim.trials(), trials_before);
    assert!(!held_sim.step(1.0 / 60.0).expect("step after rest"));
    assert_eq!(held_sim.snapshot().left.pressure, 0.0);

    #[cfg(feature = "natupy")]
    {
        let mut m = SwayModel::new(400.0, Condition::Bra, true, BreastSide::L, 1.2, 0.8).expect("model");
        let drive = [0.2, -9.80665 - 4.0, 0.1, 0.0, 0.3, 0.0, 0.0, 1.2, 0.0];
        let first_run = m.step(1.0 / 60.0, drive, 0.2).expect("step 1");
        let second_step = m.step(1.0 / 60.0, drive, 0.4).expect("step 2");
        m.reset();
        assert_eq!(first_run, m.step(1.0 / 60.0, drive, 0.2).expect("reset step 1"));
        assert_eq!(second_step, m.step(1.0 / 60.0, drive, 0.4).expect("reset step 2"));
        assert!(m.step(1000.0, drive, 0.0).is_err());

        let pos = [[0.0, 0.0, 0.0]; 3];
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let flip_x = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let drives_180 = drive_from_poses(&pos, &[eye, flip_x, eye], 60.0, false).expect("180 deg");
        assert!(drives_180.iter().flatten().all(|v| v.is_finite()));
        let mut m180 = SwayModel::new(400.0, Condition::Bra, true, BreastSide::L, 1.0, 1.0).expect("m180");
        for d in drives_180 {
            m180.step(1.0 / 60.0, d, 0.0).expect("180 deg drive");
        }

        let theta = -PI + 8e-8;
        let (ct, st) = (theta.cos(), theta.sin());
        let rot_neg = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
        let drives_neg = drive_from_poses(&pos, &[eye, rot_neg, rot_neg], 60.0, false).expect("near -pi");
        assert!(drives_neg[0][3] < -180.0);
        assert!(drives_neg[0][4].abs() < 1e-12 && drives_neg[0][5].abs() < 1e-12);
    }
}
