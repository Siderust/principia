// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Constant spin and derivative consistency.
use affn::{frames::ReferenceFrame, transform::BasisChange, Rotation3};
use principia::frames::InertialFrame;
use qtty::Second;
use tempoch::{Time, TT};
#[derive(Clone, Copy, Debug)]
struct Space;
impl ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}
impl InertialFrame for Space {}
#[derive(Clone, Copy, Debug)]
struct Body;
impl ReferenceFrame for Body {
    fn frame_name() -> &'static str {
        "Body"
    }
}
fn epoch(t: f64) -> Time<TT> {
    Time::from_raw_j2000_seconds(Second::new(t)).unwrap()
}
use affn::cartesian::Direction;
use principia::{attitude::*, frames::AttitudeProvider};
struct Spin;
impl Provider<Body, Space, TT> for Spin {
    fn sample(&self, t: Time<TT>) -> Result<State<Body, Space, TT>, principia::PrincipiaError> {
        let angle = (t - epoch(0.)).value();
        let r =
            Rotation3::from_axis_angle([0., 0., 1.], qtty::angular::Radians::new(angle)).unwrap();
        State::new(t, BasisChange::new(r), Some(Rate::new(0., 0., 1.)), None)
    }
}
fn main() {
    let s = evaluate(&Spin, epoch(0.)).unwrap();
    let h = 1e-5;
    let y = |t| {
        Orientation(&Spin)
            .orientation(epoch(t))
            .unwrap()
            .body_to_inertial
            .apply_direction(Direction::new(1., 0., 0.).unwrap())
            .y()
    };
    assert!(((y(h) - y(-h)) / (2. * h) - s.rate().unwrap().z().value()).abs() < 1e-9);
    assert!(s.acceleration().is_none());
    assert!(evaluate(&s, epoch(0.)).is_ok());
    assert!(evaluate(&s, epoch(1.)).is_err());
    assert!(State::new(
        epoch(0.),
        s.basis(),
        None,
        Some(AngularAcceleration::new(0., 0., 0.))
    )
    .is_err());
    assert!(State::new(
        epoch(0.),
        s.basis(),
        Some(Rate::new(0., f64::NAN, 0.)),
        None
    )
    .is_err());
}
#[test]
fn derivative() {
    main()
}

#[test]
fn stale_provider() {
    struct Stale;
    impl Provider<Body, Space, TT> for Stale {
        fn sample(&self, _: Time<TT>) -> Result<State<Body, Space, TT>, principia::PrincipiaError> {
            Spin.sample(epoch(0.))
        }
    }
    assert!(Orientation(&Stale).orientation(epoch(1e-9)).is_err());
}
