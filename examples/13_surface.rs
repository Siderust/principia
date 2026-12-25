// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Two equal forces on opposite arms.

mod common;
#[path = "common/quarter_turn.rs"]
mod quarter_turn;
use affn::cartesian::{Direction, Vector};
use common::{epoch, Body};
use principia::{mass::Force, surface::*};
use qtty::area::SquareMeters;
use quarter_turn::QuarterTurn;

type NewtonMeters = qtty::Quantity<qtty::Prod<qtty::unit::Newton, qtty::unit::Meter>>;

fn main() {
    let arm = |x| Arm::<Body>::new(Vector::new(x, 0., 0.));
    let force = Force::new(0., 3., 0.);
    let a = arm(2.).unwrap().apply(force).unwrap();
    let b = arm(-2.).unwrap().apply(force).unwrap();
    assert_eq!(a.torque.z(), NewtonMeters::new(6.));
    let sum = a.combine(b).unwrap();
    assert_eq!(sum.force.y(), qtty::force::Newtons::new(6.));
    assert_eq!(sum.torque.z(), NewtonMeters::zero());
    assert!(arm(f64::NAN).is_err());
    let x = Direction::new(1., 0., 0.).unwrap();
    let panel = Surface::new(SquareMeters::new(2.), Some(x), arm(1.).unwrap()).unwrap();
    let t = epoch(0.);
    let map = orientation(t, &QuarterTurn(t)).unwrap().inverse();
    assert!(orientation(epoch(1.), &QuarterTurn(t)).is_err());
    let toward = map.apply_direction(Direction::new(0., 1., 0.).unwrap());
    assert_eq!(
        panel.projected(toward, Visibility::Visible),
        SquareMeters::new(2.)
    );
    assert_eq!(
        panel.projected(-x, Visibility::Visible),
        SquareMeters::zero()
    );
    assert_eq!(
        panel.projected(x, Visibility::Blocked),
        SquareMeters::zero()
    );
    assert_eq!(
        panel.apply(Wrench::zero().force).unwrap().torque.z(),
        NewtonMeters::zero()
    );
    assert!(Surface::new(SquareMeters::new(0.), None, arm(0.).unwrap()).is_err());

    println!(
        "Combined force along Y = {}, torque about Z = {}",
        sum.force.y(),
        sum.torque.z()
    );
}

#[test]
fn moments() {
    main()
}
