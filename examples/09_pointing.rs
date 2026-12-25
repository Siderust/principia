// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Rotate body X onto inertial Y while preserving Z.

mod common;
use affn::cartesian::Direction;
use affn::{transform::BasisChange, Rotation3};
use common::{epoch, Body, Space};
use principia::{attitude::evaluate, pointing::*};

fn main() {
    let t = epoch(0.);
    let fixed = Fixed::<Body, Space>(BasisChange::new(Rotation3::IDENTITY));
    assert_eq!(
        evaluate(&fixed, t).unwrap().rate().unwrap().x(),
        principia::slew::Speed::zero()
    );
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

    println!("Exact alignment maps body X to inertial Y and preserves Z. The skew target requires projection.");
}

#[test]
fn constraints() {
    main()
}
