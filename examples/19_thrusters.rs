// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Equal and opposite engines generate a pure couple and consume fuel.

mod common;
#[path = "common/quarter_turn.rs"]
mod quarter_turn;
use affn::cartesian::{Direction, Vector};
use common::{epoch, Body};
use principia::{
    finite_thrust::{Segment, Thrust},
    mass::{Exhaust, MassRate},
    surface::Arm,
    thrusters::*,
};
use qtty::acceleration::MetersPerSecondSquared;
use qtty::Second;
use quarter_turn::QuarterTurn;
use tempoch::TT;

type NewtonMeters = qtty::Quantity<qtty::Prod<qtty::unit::Newton, qtty::unit::Meter>>;

fn main() {
    let t = epoch(0.);
    let a = QuarterTurn(t);
    let mount = |x, y| Mount::<Body, TT> {
        axis: Direction::new(x, 0., 0.).unwrap(),
        point: Arm::new(Vector::new(0., y, 0.)).unwrap(),
        exhaust: Exhaust::new(Second::new(100.), MetersPerSecondSquared::new(10.)).unwrap(),
        segment: Segment::new(t, epoch(1.), Thrust::new(10.), Thrust::new(10.)).unwrap(),
    };
    let centered = evaluate(t, &a, &[mount(1., 0.)]).unwrap();
    assert_eq!(
        centered.translation.force.y(),
        qtty::force::Newtons::new(10.)
    );
    assert_eq!(centered.torque.z(), NewtonMeters::zero());
    let offset = evaluate(t, &a, &[mount(1., 1.)]).unwrap();
    assert_eq!(offset.torque.z(), NewtonMeters::new(-10.));
    assert_eq!(offset.translation.force.y(), qtty::force::Newtons::new(10.));
    let pair = [mount(1., 1.), mount(-1., -1.)];
    let couple = evaluate(t, &a, &pair).unwrap();
    assert_eq!(couple.translation.force.y(), qtty::force::Newtons::zero());
    assert_eq!(couple.torque.z(), NewtonMeters::new(-20.));
    assert_eq!(couple.translation.rate, MassRate::new(-0.02));
    let mut mixed = pair;
    mixed[1].exhaust = Exhaust::new(Second::new(200.), MetersPerSecondSquared::new(10.)).unwrap();
    let mixed_result = evaluate(t, &a, &mixed).unwrap();
    assert_eq!(
        mixed_result.translation.force.magnitude(),
        qtty::force::Newtons::zero()
    );
    assert!((mixed_result.translation.rate + MassRate::new(0.015)).abs() < MassRate::new(1e-16));

    assert!(evaluate(epoch(1.), &a, &mixed).is_err());
    assert_eq!(
        evaluate(epoch(1.), &QuarterTurn(epoch(1.)), &mixed)
            .unwrap()
            .translation
            .rate,
        MassRate::zero()
    );
    assert!(Arm::<Body>::new(Vector::new(0., f64::INFINITY, 0.)).is_err());

    println!(
        "Opposing thrusters: torque about Z = {}, mass rate = {}",
        couple.torque.z(),
        couple.translation.rate
    );
}

#[test]
fn couple() {
    main()
}
