//! Declarative Native Shell `<OpenOppai />` component and imperative [`OpenOppaiApi`] handle.

use std::cell::RefCell;
use std::rc::Rc;

use nsh_core::TouchPhase;
use nsh_core::element::{
    Accessible, Bounds, Event, Interactive, IntoElement, JsError, MouseEvent, ParentElement, Points,
    PressEvent, Prop, Props, Scope, Signal, Styled, TouchEvent, canvas, component, effect, methods,
    next_frame, signal, spawn, view,
};
use openoppai::{
    DEFAULT_SIZE, DEFAULT_STIFFNESS, LabConfig, OpenOppaiError, OpenOppaiPhysics, Side,
    viewport_x_to_stage_offset,
};

use crate::bridge::{ContactPoint, LabGeometry, LabSnapshot, TrackedHand, to_js_error};
use crate::painter::paint_lab_canvas;

const DEFAULT_RENDER_WIDTH: u32 = 800;
const DEFAULT_RENDER_HEIGHT: u32 = 500;
const HOLD_DELAY_MS: f64 = 160.0;
const DRAG_HOLD_THRESHOLD_PX: f64 = 8.0;

/// Props for the [`OpenOppai`] interactive 2D soft-body physics component.
#[derive(Clone, Debug, PartialEq, Props)]
pub struct OpenOppaiProps {
    /// Size percentage (`60..=140`, default `100`).
    #[prop(default = DEFAULT_SIZE)]
    pub size: Prop<f64>,
    /// Stiffness value (`1..=100`, default `20`).
    #[prop(default = DEFAULT_STIFFNESS)]
    pub stiffness: Prop<f64>,
    /// Show the geodesic wireframe mesh overlay (default `true`).
    #[prop(default = true)]
    pub show_mesh: Prop<bool>,
    /// Use critically damped motion instead of repeated oscillations (default `false`).
    #[prop(default = false)]
    pub reduced_motion: Prop<bool>,
    /// Override reduced motion and play full oscillations (default `false`).
    #[prop(default = false)]
    pub full_motion: Prop<bool>,
    /// Enable direct pointer tap-to-bounce and hold-to-press interactions (default `true`).
    #[prop(default = true)]
    pub interactive: Prop<bool>,
    /// Fallback raster width in pixels before layout bounds arrive.
    pub render_width: Prop<Option<u32>>,
    /// Fallback raster height in pixels before layout bounds arrive.
    pub render_height: Prop<Option<u32>>,
}

/// Events emitted by the [`OpenOppai`] component.
#[derive(Clone, Debug, PartialEq, Event)]
pub enum OpenOppaiEvent {
    /// Emitted whenever a new trial begins (tap, hold, freehand press, or imperative bounce).
    Trial {
        /// Cumulative trial counter.
        trials: u64,
        /// Target side (`"left"`, `"right"`, or `"both"`).
        side: String,
    },
    /// Emitted when simulation configuration or runtime errors occur.
    Error {
        /// Human-readable error message.
        message: String,
    },
}

struct PointerHoldState {
    down: bool,
    holding: bool,
    dragged: bool,
    hold_consumed: bool,
    active_id: Option<u32>,
    rejected_ids: Vec<u32>,
    suppressed_presses: usize,
    down_x_px: f64,
    stage_x: f64,
    down_at: nsh_core::time::Instant,
}

impl PointerHoldState {
    fn idle() -> Self {
        Self {
            down: false,
            holding: false,
            dragged: false,
            hold_consumed: false,
            active_id: None,
            rejected_ids: Vec::new(),
            suppressed_presses: 0,
            down_x_px: 0.0,
            stage_x: 0.0,
            down_at: nsh_core::time::now(),
        }
    }
}

fn advance_pointer_drag(rt: &mut ComponentRuntime, px: f64, stage_x: f64) -> (bool, Option<(u64, Side)>) {
    rt.pointer.stage_x = stage_x;
    if !rt.pointer.holding && (px - rt.pointer.down_x_px).abs() >= DRAG_HOLD_THRESHOLD_PX {
        rt.pointer.holding = true;
        rt.pointer.dragged = true;
        rt.pointer.hold_consumed = true;
        rt.physics.begin_hold(stage_x);
        let side = if stage_x < 0.0 { Side::Left } else { Side::Right };
        (true, Some((rt.physics.trials(), side)))
    } else if rt.pointer.holding {
        rt.pointer.dragged = true;
        rt.physics.move_hold(stage_x);
        (true, None)
    } else {
        (false, None)
    }
}

struct ComponentRuntime {
    physics: OpenOppaiPhysics,
    hands: Vec<openoppai::TrackedHand>,
    pointer: PointerHoldState,
}

/// Imperative ref API for [`OpenOppai`].
#[derive(Clone)]
pub struct OpenOppaiApi {
    runtime: Rc<RefCell<ComponentRuntime>>,
    revision: Signal<u64>,
    scope: Scope<OpenOppaiEvent>,
}

#[methods]
impl OpenOppaiApi {
    /// Increments the trial counter and applies a bounce impulse (`"left"`, `"right"`, or `"both"`).
    pub fn bounce(&self, side: Option<String>) -> Result<u64, JsError> {
        let parsed = match side.as_deref() {
            Some(s) => Side::parse(s).map_err(to_js_error)?,
            None => Side::Both,
        };
        let trials = {
            let mut rt = self.runtime.borrow_mut();
            rt.physics.bounce(parsed);
            rt.physics.trials()
        };
        self.revision.update(|r| *r = r.wrapping_add(1));
        self.scope.emit(OpenOppaiEvent::Trial {
            trials,
            side: parsed.as_str().to_owned(),
        });
        Ok(trials)
    }

    /// Applies an impulse without incrementing the trial counter.
    pub fn impulse(&self, side: Option<String>, amount: Option<f64>) -> Result<(), JsError> {
        let parsed = match side.as_deref() {
            Some(s) => Side::parse(s).map_err(to_js_error)?,
            None => Side::Both,
        };
        let amt = amount.unwrap_or(1.0);
        if !amt.is_finite() {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(
                "impulse amount must be finite".to_owned(),
            )));
        }
        self.runtime.borrow_mut().physics.impulse(parsed, amt);
        self.revision.update(|r| *r = r.wrapping_add(1));
        Ok(())
    }

    /// Begins a single-point press at stage X offset `[-600, 600]`.
    pub fn begin_hold(&self, stage_x: f64) -> Result<u64, JsError> {
        if !stage_x.is_finite() {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(
                "stage_x must be finite".to_owned(),
            )));
        }
        let side = if stage_x < 0.0 { Side::Left } else { Side::Right };
        let (started, trials) = {
            let mut rt = self.runtime.borrow_mut();
            if rt.pointer.holding {
                (false, rt.physics.trials())
            } else {
                rt.physics.begin_hold(stage_x);
                (true, rt.physics.trials())
            }
        };
        if started {
            self.revision.update(|r| *r = r.wrapping_add(1));
            self.scope.emit(OpenOppaiEvent::Trial {
                trials,
                side: side.as_str().to_owned(),
            });
        }
        Ok(trials)
    }

    /// Moves the active single-point press to a new stage X offset `[-600, 600]`.
    pub fn move_hold(&self, stage_x: f64) -> Result<(), JsError> {
        if !stage_x.is_finite() {
            return Err(to_js_error(OpenOppaiError::InvalidArgument(
                "stage_x must be finite".to_owned(),
            )));
        }
        let moved = {
            let mut rt = self.runtime.borrow_mut();
            if rt.pointer.holding {
                false
            } else {
                rt.physics.move_hold(stage_x);
                true
            }
        };
        if moved {
            self.revision.update(|r| *r = r.wrapping_add(1));
        }
        Ok(())
    }

    /// Releases any active single-point or freehand press not currently held by direct pointer input.
    pub fn release_hold(&self) {
        let released = {
            let mut rt = self.runtime.borrow_mut();
            if rt.pointer.holding {
                false
            } else {
                rt.physics.release_hold();
                true
            }
        };
        if released {
            self.revision.update(|r| *r = r.wrapping_add(1));
        }
    }

    /// Feeds multi-finger freehand contacts into the simulation.
    pub fn press_contacts(&self, contacts: Vec<ContactPoint>, visible: Option<bool>) -> Result<(), JsError> {
        let core_contacts: Vec<openoppai::ContactPoint> = contacts.into_iter().map(Into::into).collect();
        let prev_trials;
        let next_trials;
        let changed;
        {
            let mut rt = self.runtime.borrow_mut();
            prev_trials = rt.physics.trials();
            let was_active = rt.physics.is_active();
            let was_preview = rt.physics.is_preview();
            rt.physics
                .press_contacts(&core_contacts, visible.unwrap_or(!core_contacts.is_empty()))
                .map_err(to_js_error)?;
            next_trials = rt.physics.trials();
            changed = !core_contacts.is_empty()
                || was_active != rt.physics.is_active()
                || was_preview != rt.physics.is_preview()
                || next_trials != prev_trials;
        }
        if changed {
            self.revision.update(|r| *r = r.wrapping_add(1));
        }
        if next_trials != prev_trials {
            self.scope.emit(OpenOppaiEvent::Trial {
                trials: next_trials,
                side: "both".to_owned(),
            });
        }
        Ok(())
    }

    /// Updates optional hand skeleton overlay tracks rendered above the domes.
    pub fn set_tracked_hands(&self, hands: Vec<TrackedHand>) {
        let core_hands: Vec<openoppai::TrackedHand> = hands.into_iter().map(Into::into).collect();
        let changed = {
            let mut rt = self.runtime.borrow_mut();
            if rt.hands == core_hands {
                false
            } else {
                rt.hands = core_hands;
                true
            }
        };
        if changed {
            self.revision.update(|r| *r = r.wrapping_add(1));
        }
    }

    /// Resets the lab to its initial preview pose and clears the trial counter.
    pub fn reset(&self) {
        {
            let mut rt = self.runtime.borrow_mut();
            rt.pointer = PointerHoldState::idle();
            rt.hands.clear();
            rt.physics.reset();
        }
        self.revision.update(|r| *r = r.wrapping_add(1));
    }

    /// Returns the current stage geometry for gesture recognizers.
    pub fn geometry(&self) -> LabGeometry {
        self.runtime.borrow().physics.geometry().into()
    }

    /// Returns a snapshot of the current simulation state.
    pub fn snapshot(&self) -> LabSnapshot {
        self.runtime.borrow().physics.snapshot().into()
    }
}

/// Interactive Native Shell component rendering the OpenOPPAI 2D physics lab.
#[component(methods = OpenOppaiApi)]
pub fn OpenOppai(props: OpenOppaiProps, cx: Scope<OpenOppaiEvent>) -> impl IntoElement {
    let initial_cfg = LabConfig {
        size: props.size.get_untracked(),
        stiffness: props.stiffness.get_untracked(),
        reduced_motion: props.reduced_motion.get_untracked(),
        full_motion: props.full_motion.get_untracked(),
        show_mesh: props.show_mesh.get_untracked(),
    };
    let physics = match OpenOppaiPhysics::new(initial_cfg) {
        Ok(sim) => sim,
        Err(err) => {
            cx.emit(OpenOppaiEvent::Error {
                message: err.to_string(),
            });
            OpenOppaiPhysics::new(LabConfig::default()).expect("default LabConfig is valid")
        },
    };

    let runtime = Rc::new(RefCell::new(ComponentRuntime {
        physics,
        hands: Vec::new(),
        pointer: PointerHoldState::idle(),
    }));
    let revision = signal(0u64);
    let layout_size: Signal<Option<(u32, u32)>> = signal(None);

    cx.methods(OpenOppaiApi {
        runtime: Rc::clone(&runtime),
        revision,
        scope: cx,
    });

    // Synchronize reactive props into the physics configuration and pointer gate.
    {
        let runtime = Rc::clone(&runtime);
        let size_prop = props.size;
        let stiffness_prop = props.stiffness;
        let show_mesh_prop = props.show_mesh;
        let reduced_prop = props.reduced_motion;
        let full_prop = props.full_motion;
        let interactive_eff = props.interactive;
        let cx_cfg = cx;
        effect(move || {
            let next_cfg = LabConfig {
                size: size_prop.get(),
                stiffness: stiffness_prop.get(),
                reduced_motion: reduced_prop.get(),
                full_motion: full_prop.get(),
                show_mesh: show_mesh_prop.get(),
            };
            let interactive = interactive_eff.get();
            let res = {
                let mut rt = runtime.borrow_mut();
                if !interactive && rt.pointer.down {
                    if rt.pointer.holding {
                        rt.physics.release_hold();
                    }
                    rt.pointer.down = false;
                    rt.pointer.holding = false;
                    rt.pointer.dragged = false;
                    if let Some(id) = rt.pointer.active_id.take()
                        && !rt.pointer.rejected_ids.contains(&id)
                    {
                        rt.pointer.rejected_ids.push(id);
                    }
                    rt.pointer.hold_consumed = true;
                }
                rt.physics.set_config(next_cfg)
            };
            match res {
                Ok(()) => revision.update(|r| *r = r.wrapping_add(1)),
                Err(err) => cx_cfg.emit(OpenOppaiEvent::Error {
                    message: err.to_string(),
                }),
            }
        });
    }

    // Animation loop owned by the component scope.
    {
        let runtime = Rc::clone(&runtime);
        let interactive_loop = props.interactive;
        let cx_loop = cx;
        spawn(async move {
            let mut last_tick = nsh_core::time::now();
            loop {
                let now = next_frame().await;
                let dt_secs = now.saturating_duration_since(last_tick).as_secs_f64();
                last_tick = now;

                let mut started_hold: Option<(u64, Side)> = None;
                let mut stepped = false;
                {
                    let mut rt = runtime.borrow_mut();
                    if interactive_loop.get_untracked() && rt.pointer.down && !rt.pointer.holding {
                        let held_ms =
                            now.saturating_duration_since(rt.pointer.down_at).as_secs_f64() * 1000.0;
                        if held_ms >= HOLD_DELAY_MS {
                            rt.pointer.holding = true;
                            rt.pointer.hold_consumed = true;
                            let sx = rt.pointer.stage_x;
                            rt.physics.begin_hold(sx);
                            let side = if sx < 0.0 { Side::Left } else { Side::Right };
                            started_hold = Some((rt.physics.trials(), side));
                        }
                    }

                    if rt.physics.is_active() && dt_secs > 0.0 {
                        let _ = rt.physics.step(dt_secs);
                        stepped = true;
                    }
                }
                if let Some((trials, side)) = started_hold {
                    cx_loop.emit(OpenOppaiEvent::Trial {
                        trials,
                        side: side.as_str().to_owned(),
                    });
                }
                if stepped || started_hold.is_some() {
                    revision.update(|r| *r = r.wrapping_add(1));
                }
            }
        });
    }

    let rw_prop = props.render_width;
    let rh_prop = props.render_height;
    let render_rt = Rc::clone(&runtime);
    let stage_canvas = canvas(move || {
        let _rev = revision.get();
        let (w, h) = resolve_dims(layout_size.get(), rw_prop.get(), rh_prop.get());
        let rt = render_rt.borrow();
        paint_lab_canvas(&rt.physics, w as f32, h as f32, &rt.hands)
    })
    .size_full();

    let interactive_prop = props.interactive;

    let rt_down = Rc::clone(&runtime);
    let rw_down = props.render_width;
    let rh_down = props.render_height;

    let rt_move = Rc::clone(&runtime);
    let cx_move = cx;
    let rw_move = props.render_width;
    let rh_move = props.render_height;

    let rt_press_up = Rc::clone(&runtime);
    let rt_mouse_up = Rc::clone(&runtime);
    let rt_touch = Rc::clone(&runtime);
    let cx_touch = cx;
    let rw_touch = props.render_width;
    let rh_touch = props.render_height;
    let rt_leave = Rc::clone(&runtime);

    let rt_press = Rc::clone(&runtime);
    let cx_press = cx;
    let rw_press = props.render_width;
    let rh_press = props.render_height;

    view()
        .size_full()
        .relative()
        .overflow_hidden()
        .label("OpenOPPAI Physics Lab")
        .on_layout(move |bounds: &Bounds<Points>| {
            let w = bounds.size.width.0.round() as u32;
            let h = bounds.size.height.0.round() as u32;
            if w > 0 && h > 0 && layout_size.get_untracked() != Some((w, h)) {
                layout_size.set(Some((w, h)));
            }
        })
        .on_press_down(move |ev: &PressEvent| {
            // Keyboard activation (clicks == 0) is handled solely by on_press and must not touch pointer state.
            if ev.clicks == 0 {
                return;
            }
            let mut rt = rt_down.borrow_mut();
            if !interactive_prop.get_untracked() {
                if !rt.pointer.down {
                    rt.pointer.hold_consumed = true;
                }
                return;
            }
            if rt.pointer.down || !rt.pointer.rejected_ids.is_empty() || rt.pointer.suppressed_presses > 0 {
                return;
            }
            let (w, h) =
                resolve_dims(layout_size.get_untracked(), rw_down.get_untracked(), rh_down.get_untracked());
            let px = f64::from(ev.position.x.0);
            let stage_x = viewport_x_to_stage_offset(px, f64::from(w), f64::from(h));
            rt.pointer.down = true;
            rt.pointer.holding = false;
            rt.pointer.dragged = false;
            rt.pointer.hold_consumed = false;
            rt.pointer.down_x_px = px;
            rt.pointer.stage_x = stage_x;
            rt.pointer.down_at = nsh_core::time::now();
        })
        .on_mouse_move(move |ev: &MouseEvent| {
            if !interactive_prop.get_untracked() {
                return;
            }
            {
                let mut rt = rt_move.borrow_mut();
                if !rt.pointer.down {
                    if rt.pointer.rejected_ids.is_empty() {
                        rt.pointer.suppressed_presses = 0;
                    }
                    return;
                }
            }
            let (w, h) =
                resolve_dims(layout_size.get_untracked(), rw_move.get_untracked(), rh_move.get_untracked());
            let px = f64::from(ev.position.x.0);
            let stage_x = viewport_x_to_stage_offset(px, f64::from(w), f64::from(h));
            let mut started_hold: Option<(u64, Side)> = None;
            let mut updated = false;
            {
                let mut rt = rt_move.borrow_mut();
                if !rt.pointer.down {
                    return;
                }
                if ev.pressed_button.is_none() {
                    if rt.pointer.holding {
                        rt.physics.release_hold();
                        updated = true;
                    }
                    rt.pointer.down = false;
                    rt.pointer.holding = false;
                    rt.pointer.dragged = false;
                    rt.pointer.active_id = None;
                } else {
                    let (did_update, started) = advance_pointer_drag(&mut rt, px, stage_x);
                    updated = did_update;
                    started_hold = started;
                }
            }
            if let Some((trials, side)) = started_hold {
                cx_move.emit(OpenOppaiEvent::Trial {
                    trials,
                    side: side.as_str().to_owned(),
                });
            }
            if updated {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_mouse_up(move |_ev: &MouseEvent| {
            let mut released = false;
            {
                let mut rt = rt_mouse_up.borrow_mut();
                if rt.pointer.down {
                    if rt.pointer.holding {
                        rt.physics.release_hold();
                        released = true;
                    }
                    rt.pointer.down = false;
                    rt.pointer.holding = false;
                    rt.pointer.dragged = false;
                    rt.pointer.active_id = None;
                }
            }
            if released {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_press_up(move |_ev: &PressEvent| {
            let mut released = false;
            {
                let mut rt = rt_press_up.borrow_mut();
                // Keep active mouse drag alive when NSH fires onPressOut past press slop (~10px).
                // When a tracked touch pointer ID owns the gesture, on_touch(End|Cancel) owns release.
                if rt.pointer.down && !rt.pointer.dragged && rt.pointer.active_id.is_none() {
                    if rt.pointer.holding {
                        rt.physics.release_hold();
                        released = true;
                    }
                    rt.pointer.down = false;
                    rt.pointer.holding = false;
                }
            }
            if released {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_mouse_leave(move |_ev: &MouseEvent| {
            let mut changed = false;
            {
                let mut rt = rt_leave.borrow_mut();
                if rt.pointer.down {
                    if rt.pointer.holding {
                        rt.physics.release_hold();
                    }
                    rt.pointer.down = false;
                    rt.pointer.holding = false;
                    rt.pointer.dragged = false;
                    rt.pointer.active_id = None;
                    changed = true;
                }
            }
            if changed {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_touch(move |ev: &TouchEvent| {
            let mut started_hold: Option<(u64, Side)> = None;
            let mut updated = false;
            {
                let mut rt = rt_touch.borrow_mut();
                match ev.phase {
                    TouchPhase::Start => {
                        if !interactive_prop.get_untracked() {
                            if !rt.pointer.down {
                                for pt in ev.points.iter().filter(|p| p.changed) {
                                    if !rt.pointer.rejected_ids.contains(&pt.id) {
                                        rt.pointer.rejected_ids.push(pt.id);
                                    }
                                }
                                rt.pointer.hold_consumed = true;
                            }
                        } else if !rt.pointer.down
                            && rt.pointer.active_id.is_none()
                            && rt.pointer.rejected_ids.is_empty()
                        {
                            rt.pointer.suppressed_presses = 0;
                            rt.pointer.active_id = ev.points.iter().find(|p| p.changed).map(|p| p.id);
                        }
                    },
                    TouchPhase::Move => {
                        if interactive_prop.get_untracked()
                            && rt.pointer.down
                            && let Some(owner_id) = rt.pointer.active_id
                            && let Some(pt) = ev.points.iter().find(|p| p.id == owner_id)
                        {
                            let (w, h) = resolve_dims(
                                layout_size.get_untracked(),
                                rw_touch.get_untracked(),
                                rh_touch.get_untracked(),
                            );
                            let px = f64::from(pt.location.x.0);
                            let stage_x = viewport_x_to_stage_offset(px, f64::from(w), f64::from(h));
                            let (did_update, started) = advance_pointer_drag(&mut rt, px, stage_x);
                            updated = did_update;
                            started_hold = started;
                        }
                    },
                    TouchPhase::End | TouchPhase::Cancel => {
                        let mut ended_rejected = 0usize;
                        for pt in ev.points.iter().filter(|p| p.changed) {
                            if let Some(pos) = rt.pointer.rejected_ids.iter().position(|&id| id == pt.id) {
                                rt.pointer.rejected_ids.swap_remove(pos);
                                ended_rejected += 1;
                            }
                        }
                        if ev.phase == TouchPhase::End && ended_rejected > 0 {
                            rt.pointer.suppressed_presses =
                                rt.pointer.suppressed_presses.saturating_add(ended_rejected);
                        }
                        let owner_ended = match rt.pointer.active_id {
                            Some(id) => ev.points.iter().any(|p| p.changed && p.id == id),
                            None => true,
                        };
                        if owner_ended {
                            rt.pointer.active_id = None;
                            if rt.pointer.down {
                                if rt.pointer.holding {
                                    rt.physics.release_hold();
                                    updated = true;
                                }
                                rt.pointer.down = false;
                                rt.pointer.holding = false;
                                rt.pointer.dragged = false;
                            }
                        }
                    },
                }
            }
            if let Some((trials, side)) = started_hold {
                cx_touch.emit(OpenOppaiEvent::Trial {
                    trials,
                    side: side.as_str().to_owned(),
                });
            }
            if updated {
                revision.update(|r| *r = r.wrapping_add(1));
            }
        })
        .on_press(move |ev: &PressEvent| {
            if !interactive_prop.get_untracked() {
                return;
            }
            let (w, h) =
                resolve_dims(layout_size.get_untracked(), rw_press.get_untracked(), rh_press.get_untracked());
            let px = f64::from(ev.position.x.0);
            let side = if ev.clicks == 0 {
                Side::Both
            } else if viewport_x_to_stage_offset(px, f64::from(w), f64::from(h)) < 0.0 {
                Side::Left
            } else {
                Side::Right
            };
            let trials = {
                let mut rt = rt_press.borrow_mut();
                if ev.clicks > 0 {
                    // Ignore secondary-finger taps while primary pointer is down or disabled touches remain active.
                    if rt.pointer.down || !rt.pointer.rejected_ids.is_empty() {
                        return;
                    }
                    if rt.pointer.suppressed_presses > 0 {
                        rt.pointer.suppressed_presses -= 1;
                        return;
                    }
                    if rt.pointer.hold_consumed {
                        rt.pointer.hold_consumed = false;
                        return;
                    }
                }
                rt.physics.bounce(side);
                rt.physics.trials()
            };
            revision.update(|r| *r = r.wrapping_add(1));
            cx_press.emit(OpenOppaiEvent::Trial {
                trials,
                side: side.as_str().to_owned(),
            });
        })
        .child(stage_canvas)
}

fn resolve_dims(layout: Option<(u32, u32)>, rw: Option<u32>, rh: Option<u32>) -> (u32, u32) {
    match layout {
        Some((w, h)) if w > 0 && h > 0 => (w, h),
        _ => (
            rw.filter(|&w| w > 0).unwrap_or(DEFAULT_RENDER_WIDTH),
            rh.filter(|&h| h > 0).unwrap_or(DEFAULT_RENDER_HEIGHT),
        ),
    }
}
