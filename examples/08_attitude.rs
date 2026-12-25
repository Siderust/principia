// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Constant spin and derivative consistency.

mod common;
use affn::cartesian::Direction;
use affn::{transform::BasisChange, Rotation3};
use common::{epoch, Body, Space};
use principia::Epoch as Time;
use principia::{attitude::*, frames::AttitudeProvider};
use tempoch::TT;
struct Spin;
impl Provider<Body, Space, TT> for Spin {
    fn sample(&self, t: Time<TT>) -> Result<State<Body, Space, TT>, principia::PrincipiaError> {
        let rate = Rate::<Body>::new(0., 0., 1.);
        let angle = rate.z() * (t - epoch(0.));
        let r = Rotation3::from_axis_angle([0., 0., 1.], angle).unwrap();
        State::new(t, BasisChange::new(r), Some(rate), None)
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
    assert!(
        (principia::slew::Speed::new((y(h) - y(-h)) / (2. * h)) - s.rate().unwrap().z()).abs()
            < principia::slew::Speed::new(1e-9)
    );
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

    println!("Body Z spin rate = {}", s.rate().unwrap().z());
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
