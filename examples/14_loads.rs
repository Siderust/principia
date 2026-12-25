// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Two square meters on a one-meter arm, with a quarter-turn attitude.

mod common;
#[path = "common/quarter_turn.rs"]
mod quarter_turn;
use affn::cartesian::{Direction, Vector};
use common::{epoch, Body};
use principia::{environment::Incident, loads::evaluate, state::Velocity, surface::*};
use qtty::{
    area::SquareMeters, density::KilogramsPerCubicMeter, pressure::Pascals, DragCoefficient,
    SrpCoefficient,
};
use quarter_turn::QuarterTurn;

type NewtonMeters = qtty::Quantity<qtty::Prod<qtty::unit::Newton, qtty::unit::Meter>>;

fn main() {
    let t = epoch(0.);
    let panel = |y| {
        (
            Surface::<Body>::new(
                SquareMeters::new(2.),
                Some(Direction::new(1., 0., 0.).unwrap()),
                Arm::new(Vector::new(0., y, 0.)).unwrap(),
            )
            .unwrap(),
            Visibility::Visible,
        )
    };
    let a = QuarterTurn(t);
    let radiation = |x, y, f| {
        move |_| {
            Ok(Some(Incident::radiation(
                Direction::new(x, y, 0.).unwrap(),
                Pascals::new(3.),
                SrpCoefficient::new(1.),
                f,
            )?))
        }
    };
    let sun = radiation(0., 1., 1.);
    let result = evaluate(t, &a, sun, &[panel(1.)]).unwrap();
    assert_eq!(result.force.x(), qtty::force::Newtons::new(-6.));
    assert_eq!(result.torque.z(), NewtonMeters::new(6.));
    assert_eq!(
        evaluate(t, &a, sun, &[panel(1.), panel(-1.)])
            .unwrap()
            .torque
            .z(),
        NewtonMeters::zero()
    );
    for dark in [radiation(0., 1., 0.), radiation(1., 0., 1.)] {
        let unloaded = evaluate(t, &a, dark, &[panel(1.)]).unwrap();
        assert_eq!(unloaded.force.magnitude(), qtty::force::Newtons::zero());
        assert_eq!(unloaded.torque.magnitude(), NewtonMeters::zero());
    }
    let wind = |rho| {
        move |_| {
            Incident::drag(
                Velocity::new(0., 0.01, 0.),
                KilogramsPerCubicMeter::new(rho),
                DragCoefficient::new(2.),
            )
        }
    };
    assert_eq!(
        evaluate(t, &a, wind(1.), &[panel(1.)]).unwrap().torque.z(),
        NewtonMeters::new(200.)
    );
    assert_eq!(
        evaluate(t, &a, wind(0.), &[panel(1.)]).unwrap().force.x(),
        qtty::force::Newtons::zero()
    );
    assert!(evaluate(epoch(1.), &a, sun, &[panel(1.)]).is_err());

    println!(
        "Illuminated panel: force along X = {}, torque about Z = {}",
        result.force.x(),
        result.torque.z()
    );
}

#[test]
fn pressure() {
    main()
}
