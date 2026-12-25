// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! A constant-flow segment and the zero-force fixed-mass limit.

use principia::Epoch as Time;
use principia::{
    mass::*,
    state::{Acceleration, Position, Velocity},
    DynamicsState, RTN,
};
use qtty::{length::Kilometers, KmPerSeconds, Second};
use tempoch::TT;

fn main() {
    let g = qtty::acceleration::MetersPerSecondSquared::new(10.);
    assert!(Exhaust::new(Second::new(0.), g).is_err());
    assert_eq!(
        Exhaust::new(Second::new(100.), g)
            .unwrap()
            .speed()
            .to::<qtty::KmPerSecond>(),
        qtty::KmPerSeconds::one()
    );
    let m = Mass::new(Kg::new(10.), Some(Kg::new(5.))).unwrap();
    let rate = MassRate::new(-1.);
    let dry = m.advance(rate, Second::new(5.)).unwrap();
    assert_eq!(dry.total(), Kg::new(5.));
    assert!(m.advance(rate, Second::new(6.)).is_err());
    assert!(Mass::new(Kg::new(f64::NAN), None).is_err());
    let motion = DynamicsState::new(
        Time::<TT>::from_raw_j2000_seconds(Second::new(0.)).unwrap(),
        Position::<(), RTN>::new(1., 0., 0.),
        Velocity::new(0., 1., 0.),
    );
    let mut state = MassiveState { motion, mass: m };
    let base = Acceleration::new(1., 0., 0.);
    let d = state
        .derivative(base, Force::new(0., 0., 0.), MassRate::new(0.))
        .unwrap();
    assert_eq!(d.motion.acc.x(), base.x());
    assert_eq!(d.motion.vel.y(), motion.velocity.y());
    assert_eq!(
        m.acceleration(Force::<RTN>::new(10., 0., 0.), base)
            .unwrap()
            .x(),
        qtty::KmPerSecondsSquared::new(1.001)
    );
    state.mass = dry;
    assert!(state
        .derivative(base, Force::new(0., 0., 0.), rate)
        .is_err());
    let scale = (Kilometers::new(1.), KmPerSeconds::new(1.), Kg::new(0.5));
    assert_eq!(error_norm(scale, scale).unwrap(), 1.);

    println!("Dry mass reached after 5 s: {}", dry.total());
}

#[test]
fn constant_flow() {
    main()
}

#[test]
fn signed_force_and_error_scales() {
    use affn::cartesian::Direction;
    use principia::force::along;
    use qtty::force::Newtons;
    let axis = Direction::<RTN>::new(0., 1., 0.).unwrap();
    assert_eq!(
        along(axis, Newtons::new(-2.)).unwrap().y(),
        Newtons::new(-2.)
    );
    assert!(along(axis, Newtons::new(f64::INFINITY)).is_err());
    let scale = (Kilometers::one(), KmPerSeconds::one(), Kg::new(0.5));
    assert_eq!(
        error_norm((scale.0, scale.1, Kg::new(-1.)), scale).unwrap(),
        2.
    );
    assert!(error_norm(scale, (scale.0, scale.1, Kg::zero())).is_err());
    assert!(error_norm((Kilometers::new(f64::NAN), scale.1, scale.2), scale).is_err());
}
