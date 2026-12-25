// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! One radian in two seconds, with analytic interior extrema.

mod common;
use affn::{transform::BasisChange, Rotation3};
use common::{epoch, Body, Space};
use principia::{
    attitude::{evaluate, Rate, State},
    slew::*,
};
use tempoch::TT;

fn main() {
    let point = |t, theta, w| {
        State::<Body, Space, TT>::new(
            epoch(t),
            BasisChange::new(
                Rotation3::from_axis_angle([0., 0., 1.], qtty::angular::Radians::new(theta))
                    .unwrap(),
            ),
            Some(Rate::new(0., 0., w)),
            None,
        )
        .unwrap()
    };
    let plan = |angle, w, v, a| {
        Slew::new(
            point(0., 0., 0.),
            point(2., angle, w),
            Speed::new(v),
            Limit::new(a),
        )
    };
    assert!(plan(1., 0., -1., 1.).is_err());
    let turn = plan(1., 0., 1., 1.5).unwrap();
    let at = |t| evaluate(&turn, epoch(t)).unwrap();
    assert!((at(1.).rate().unwrap().z() - Speed::new(0.9375)).abs() < Speed::new(1e-13));
    let peak = 1. - 1. / 3_f64.sqrt();
    assert!(
        (at(peak).acceleration().unwrap().z() - Limit::new(2.5 / 3_f64.sqrt())).abs()
            < Limit::new(1e-13)
    );
    for t in [0., 2.] {
        let s = at(t);
        assert_eq!(s.rate().unwrap().z(), Speed::zero());
        assert!((s.basis().rotation().as_matrix()[0][0] - (t / 2.).cos()).abs() < 1e-13);
    }
    assert!(evaluate(&turn, epoch(3.)).is_err());
    assert!(plan(1., 0., 0.9, 2.).is_err());
    assert!(plan(1., 0., 1., 1.4).is_err());
    assert!(plan(1., 0.1, 1., 2.).is_err());
    assert!(plan(core::f64::consts::PI, 0., 10., 10.).is_err());
    assert_eq!(
        evaluate(&plan(0., 0., 1., 1.).unwrap(), epoch(1.))
            .unwrap()
            .rate()
            .unwrap()
            .z(),
        Speed::zero()
    );

    println!(
        "Midpoint angular rate about Z = {}",
        at(1.).rate().unwrap().z()
    );
}

#[test]
fn extrema() {
    main()
}
