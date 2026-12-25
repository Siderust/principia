// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Constant pulse, opposing engines and a linear ramp.

use affn::cartesian::Direction;
use principia::Epoch as Time;
use principia::{finite_thrust::*, mass::*, RTN};
use qtty::{acceleration::MetersPerSecondSquared, Second};
use tempoch::TT;

fn main() {
    let t = Time::<TT>::from_raw_j2000_seconds(Second::new(0.)).unwrap();
    let end = principia::epoch::shift(t, Second::new(10.)).unwrap();
    let full = Thrust::new(100.);
    let arc = Segment::new(t, end, full, full).unwrap();
    let engine = Exhaust::new(Second::new(100.), MetersPerSecondSquared::new(10.)).unwrap();
    let axis = Direction::<RTN>::new(1., 0., 0.).unwrap();
    let cmd = |_| Ok((axis, engine));
    let out = arc.evaluate(t, cmd).unwrap();
    assert_eq!(out.rate, MassRate::new(-0.1));
    let m = Mass::new(Kg::new(10.), None).unwrap();
    let a = m
        .acceleration(out.force, principia::state::Acceleration::new(0., 0., 0.))
        .unwrap();
    assert_eq!(a.x(), qtty::KmPerSecondsSquared::new(0.01));
    let balanced = out
        .combine(Output::engine(full, -axis, engine).unwrap())
        .unwrap();
    assert_eq!(balanced.rate, MassRate::new(-0.2));
    assert_eq!(balanced.force.x(), qtty::force::Newtons::zero());
    assert_eq!(arc.evaluate(end, cmd).unwrap().rate, MassRate::zero());
    let ramp = Segment::new(t, end, Thrust::new(0.), full).unwrap();
    assert_eq!(ramp.evaluate(t, cmd).unwrap().rate, MassRate::zero());
    assert_eq!(
        ramp.evaluate(principia::epoch::shift(t, Second::new(5.)).unwrap(), cmd)
            .unwrap()
            .force
            .x(),
        qtty::force::Newtons::new(50.)
    );
    assert!(Segment::new(end, t, full, full).is_err());
    assert!(Output::engine(Thrust::new(-1.), axis, engine).is_err());
    // Independent midpoint quadrature of T/m against the rocket equation.
    let mut dv = qtty::KmPerSeconds::zero();
    for k in 0..1000 {
        let dt = Second::new((k as f64 + 0.5) * 0.01);
        let stage = arc
            .evaluate(principia::epoch::shift(t, dt).unwrap(), cmd)
            .unwrap();
        let mass = m.advance(stage.rate, dt).unwrap();
        let acceleration = mass
            .acceleration(stage.force, principia::state::Acceleration::new(0., 0., 0.))
            .unwrap();
        dv += (acceleration.x() * Second::new(0.01)).to();
    }
    // Midpoint bound for 100/(10 - 0.1t) on [0,10] is below 1.2e-7 m/s.
    assert!(
        (dv - qtty::KmPerSeconds::new((10_f64 / 9.).ln())).abs() < qtty::KmPerSeconds::new(2e-10)
    );

    println!("Delta-v from the 10 s pulse = {:.9}", dv);
}

#[test]
fn pulse() {
    main()
}
