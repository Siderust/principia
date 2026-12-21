// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Rotate body X onto inertial Y while preserving Z.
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
use principia::{attitude::evaluate, pointing::*};
fn main() {
    let t = epoch(0.);
    let fixed = Fixed::<Body, Space>(BasisChange::new(Rotation3::IDENTITY));
    assert_eq!(evaluate(&fixed, t).unwrap().rate().unwrap().x().value(), 0.);
    let x = Direction::<Body>::new(1., 0., 0.).unwrap();
    let z = Direction::<Body>::new(0., 0., 1.).unwrap();
    let y = Direction::<Space>::new(0., 1., 0.).unwrap();
    let up = Direction::<Space>::new(0., 0., 1.).unwrap();
    let solve = |v, p| align(t, Pair(x, z), Pair(y, v), p);
    let s = solve(up, Alignment::Exact).unwrap();
    assert!(s.rate().is_none());
    assert!((s.basis().apply_direction(x).dot(&y) - 1.).abs() < 1e-14);
    assert!((s.basis().apply_direction(z).dot(&up) - 1.).abs() < 1e-14);
    let skew = Direction::new(0., 1., 1.).unwrap();
    assert!(solve(skew, Alignment::Exact).is_err());
    assert!(solve(skew, Alignment::Projected).is_ok());
    for bad in [y, -y, Direction::new(1e-9, 1., 0.).unwrap()] {
        assert!(solve(bad, Alignment::Projected).is_err())
    }
}
#[test]
fn constraints() {
    main()
}
