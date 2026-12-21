// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Two equal forces on opposite arms.
use affn::{
    cartesian::{Direction, Vector},
    transform::BasisChange,
    Rotation3,
};
use principia::{mass::Force, surface::*};
use qtty::area::SquareMeters;
fn main() {
    let arm = |x| Arm::<Body>::new(Vector::new(x, 0., 0.));
    let force = Force::new(0., 3., 0.);
    let a = arm(2.).unwrap().apply(force).unwrap();
    let b = arm(-2.).unwrap().apply(force).unwrap();
    assert_eq!(a.torque.z().value(), 6.);
    let sum = a.combine(b).unwrap();
    assert_eq!(sum.force.y().value(), 6.);
    assert_eq!(sum.torque.z().value(), 0.);
    assert!(arm(f64::NAN).is_err());
    let x = Direction::new(1., 0., 0.).unwrap();
    let panel = Surface::new(SquareMeters::new(2.), Some(x), arm(1.).unwrap()).unwrap();
    let map = BasisChange::<Space, Body>::new(
        Rotation3::try_from_matrix([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]).unwrap(),
    );
    let toward = map.apply_direction(Direction::new(0., 1., 0.).unwrap());
    assert_eq!(panel.projected(toward, Visibility::Visible).value(), 2.);
    assert_eq!(panel.projected(-x, Visibility::Visible).value(), 0.);
    assert_eq!(panel.projected(x, Visibility::Blocked).value(), 0.);
    assert_eq!(
        panel
            .apply(Wrench::zero().force)
            .unwrap()
            .torque
            .z()
            .value(),
        0.
    );
    assert!(Surface::new(SquareMeters::new(0.), None, arm(0.).unwrap()).is_err());
}
#[test]
fn moments() {
    main()
}

#[derive(Debug, Clone, Copy)]
struct Body;
impl affn::frames::ReferenceFrame for Body {
    fn frame_name() -> &'static str {
        "Body"
    }
}
#[derive(Debug, Clone, Copy)]
struct Space;
impl affn::frames::ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}
