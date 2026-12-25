// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! A burn with exhaust speed 1 km/s.

use principia::Epoch as Time;
use principia::{
    impulse::apply,
    mass::*,
    state::{Position, Velocity},
    DynamicsState, RTN,
};
use qtty::{acceleration::MetersPerSecondSquared, Second};
use tempoch::TT;

fn main() {
    let epoch = Time::<TT>::from_raw_j2000_seconds(Second::new(0.)).unwrap();
    let s = MassiveState {
        motion: DynamicsState::new(
            epoch,
            Position::<(), RTN>::new(2., 0., 0.),
            Velocity::new(0., 2., 0.),
        ),
        mass: Mass::new(Kg::new(100.), Some(Kg::new(30.))).unwrap(),
    };
    let engine = Some(Exhaust::new(Second::new(100.), MetersPerSecondSquared::new(10.)).unwrap());
    let post = apply(&s, Velocity::new(0.6, 0.8, 0.), engine).unwrap();
    assert!((post.mass.total() - s.mass.total() / core::f64::consts::E).abs() < Kg::new(1e-12));
    assert_eq!(post.motion.position.x(), s.motion.position.x());
    assert_eq!(post.motion.epoch, epoch);
    assert_eq!(post.motion.velocity.y(), qtty::KmPerSeconds::new(2.8));
    assert_eq!(
        apply(&s, Velocity::new(0., 0., 0.), engine)
            .unwrap()
            .mass
            .total(),
        s.mass.total()
    );
    assert_eq!(
        apply(&s, Velocity::new(5., 0., 0.), None)
            .unwrap()
            .mass
            .total(),
        s.mass.total()
    );
    for bad in [2., f64::NAN] {
        assert!(apply(&s, Velocity::new(bad, 0., 0.), engine).is_err());
    }
    assert_eq!(s.motion.velocity.x(), qtty::KmPerSeconds::zero());
    let dry = MassiveState {
        motion: s.motion,
        mass: Mass::new(Kg::new(30.), Some(Kg::new(30.))).unwrap(),
    };
    assert!(apply(&dry, Velocity::new(1e-18, 0., 0.), engine).is_err());
    assert!(apply(&dry, Velocity::new(0., 0., 0.), engine).is_ok());

    println!("Mass after the 1 km/s impulse = {:.6}", post.mass.total());
}

#[test]
fn reset() {
    main()
}
