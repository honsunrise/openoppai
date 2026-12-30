//! Integration tests for `nsh-openoppai` Native Shell bindings, `Painter` canvas, and declarations.

use nsh_openoppai::{
    ContactPoint, FreehandGesture, LabConfig, OpenOppaiLab, PinchGesture, Point2, paint_lab_canvas,
};

fn synthetic_hand(wrist_x: f64, wrist_y: f64, thumb_index_gap: f64, tip_y_offset: f64) -> Vec<Point2> {
    let mut pts = vec![
        Point2 {
            x: wrist_x,
            y: wrist_y,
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
fn lab_bindings_and_painter_work_end_to_end() {
    let lab = OpenOppaiLab::new(None, None, None, None, None).expect("default lab");
    assert!(lab.snapshot().preview);
    assert_eq!(lab.bounce(Some("left".to_owned())).expect("bounce"), 1);
    assert!(lab.step(1.0 / 60.0).expect("step"));
    assert!(!lab.snapshot().preview);

    let cfg = LabConfig {
        size: 110.0,
        stiffness: 30.0,
        reduced_motion: false,
        full_motion: true,
        show_mesh: true,
    };
    lab.configure(cfg).expect("configure");
    assert_eq!(lab.config(), cfg);

    assert!(
        lab.configure(LabConfig {
            size: 10.0,
            ..LabConfig::default()
        })
        .is_err()
    );

    lab.press_contacts(
        vec![ContactPoint {
            side: "right".to_owned(),
            u: 0.1,
            force: 0.6,
            speed: 0.3,
        }],
        Some(true),
    )
    .expect("press contacts");
    assert!(lab.step(1.0 / 60.0).expect("step after contacts"));

    let rgba = lab.render_rgba(320, 200, None).expect("render rgba");
    assert_eq!(rgba.len(), 320 * 200 * 4);
    assert!(rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 0));

    let sim = openoppai::OpenOppaiPhysics::new(openoppai::LabConfig::default()).expect("core physics");
    let _painter = paint_lab_canvas(&sim, 640.0, 400.0, &[]);
}

#[test]
fn gesture_bindings_bridge_landmarks_and_geometry() {
    let lab = OpenOppaiLab::new(None, None, None, None, None).expect("default lab");
    let pinch = PinchGesture::new();
    let open = synthetic_hand(0.75, 0.55, 0.09, -0.04);
    let closed = synthetic_hand(0.75, 0.55, 0.02, -0.04);

    let s1 = pinch.sample(Some(open), 100.0, 4.0 / 3.0).expect("open");
    assert!(s1.tracked);
    assert_eq!(s1.action, "none");

    let s2 = pinch.sample(Some(closed), 140.0, 4.0 / 3.0).expect("begin");
    assert!(s2.pinched);
    assert_eq!(s2.action, "begin");

    let freehand = FreehandGesture::new();
    let pressing = synthetic_hand(0.73, 0.65, 0.03, 0.02);
    let out = freehand
        .sample(vec![pressing], 1000.0, lab.geometry())
        .expect("freehand");
    assert!(out.visible);
    assert!(!out.contacts.is_empty());
    lab.press_contacts(out.contacts, Some(out.visible))
        .expect("apply contacts");
}

#[cfg(feature = "natupy")]
#[test]
fn natupy_model_bindings_enforce_adult_guard_and_step() {
    use nsh_openoppai::NatuPyModel;

    assert!(NatuPyModel::new(400.0, "bra".to_owned(), false, None, None, None).is_err());
    let model = NatuPyModel::new(400.0, "bra".to_owned(), true, Some("L".to_owned()), Some(1.0), Some(1.0))
        .expect("valid model");
    assert_eq!(NatuPyModel::volumes().len(), 9);
    assert_eq!(NatuPyModel::conditions().len(), 4);
    assert_eq!(NatuPyModel::point_names().len(), 19);

    let rest = model.rest();
    assert_eq!(rest.len(), 19);
    let disp = model
        .step(1.0 / 60.0, NatuPyModel::at_rest_drive(), Some(0.0))
        .expect("step");
    let pos = model.positions(disp).expect("positions");
    assert_eq!(pos.len(), 19);
    assert!(model.step(1.0 / 60.0, vec![0.0; 3], None).is_err());
}

#[test]
fn typescript_declarations_include_all_exports() {
    let ts = nsh_core::element::declarations(&nsh_openoppai::registry(), &[]);
    for symbol in [
        "OpenOppaiProps",
        "OpenOppaiRef",
        "OpenOppaiLab",
        "PinchGesture",
        "FreehandGesture",
        "LabGeometry",
        "LabSnapshot",
    ] {
        assert!(ts.contains(symbol), "missing `{symbol}` in declarations:\n{ts}");
    }
    #[cfg(feature = "natupy")]
    for symbol in [
        "NatuPyModel",
        "NatuPyViewProps",
        "NatuPyViewRef",
        "AnimeViewProps",
        "AnimeViewRef",
        "subdivision",
        "wireframe",
    ] {
        assert!(ts.contains(symbol), "missing `{symbol}` in declarations:\n{ts}");
    }
}
