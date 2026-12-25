// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! SI reference bodies. Verify free asymmetric rotation and forced spin.

mod common;
use affn::{transform::BasisChange, Rotation3};
use common::{epoch, Body, Space};
use principia::slew::{Limit, Speed};
use principia::{
    attitude::{Rate, State},
    rigid::*,
    surface::Torque,
};
use qtty::{angular::Radians, Quantity, Second};
type Sample = State<Body, Space, tempoch::TT>;

fn main() {
    let principal = |p: [f64; 3]| Inertia::<Body>::principal(p.map(Moment::new));
    for p in [[0., 1., 1.], [1., 1., 3.], [1., f64::NAN, 1.]] {
        assert!(principal(p).is_err())
    }
    let body = principal([2., 3., 4.]).unwrap();
    let initial = |rate| {
        Sample::new(
            epoch(0.),
            BasisChange::new(Rotation3::IDENTITY),
            Some(rate),
            None,
        )
        .unwrap()
    };
    let free = |_: &Sample| Ok(Torque::new(0., 0., 0.));
    let mut s = initial(Rate::new(0.2, 0.3, 0.4));
    let invariants = |s: &Sample| {
        // Express angular velocity in inverse seconds for Iω and ½ω·Iω.
        let [x, y, z] = s.rate().unwrap().as_array().map(|w| w / Radians::one());
        let inertia = body.entries();
        let momentum = affn::cartesian::Vector::<Body, _>::from_array([
            inertia[0][0] * x,
            inertia[1][1] * y,
            inertia[2][2] * z,
        ]);
        let energy = (momentum.x() * x + momentum.y() * y + momentum.z() * z) / 2.;
        (energy, s.basis().apply_vector(momentum).unwrap())
    };
    let reference = invariants(&s);
    for _ in 0..2000 {
        s = step(&s, &body, Second::new(0.01), free).unwrap();
        let r = s.basis().rotation();
        let axis = r.as_matrix()[0];
        assert!((axis.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 3e-14);
    }
    // Absolute errors in J and kg m²/s for this step and 20 s duration.
    let (energy, momentum) = invariants(&s);
    assert!((energy - reference.0).abs() < Quantity::new(2e-10));
    for (a, b) in reference.1.as_array().iter().zip(momentum.as_array()) {
        assert!((*a - *b).abs() < Quantity::new(2e-10))
    }
    let mut spin = initial(Rate::new(0., 0., 1.));
    assert!(step(&spin, &body, Second::new(3.), free).is_err());
    for _ in 0..100 {
        spin = step(&spin, &body, Second::new(0.01), free).unwrap();
    }
    assert!((spin.basis().rotation().as_matrix()[0][0] - 1f64.cos()).abs() < 1e-10);
    let mut forced = initial(Rate::new(0., 0., 0.));
    for _ in 0..100 {
        forced = step(&forced, &body, Second::new(0.01), |_| {
            Ok(Torque::new(0., 0., 4.))
        })
        .unwrap();
    }
    assert!((forced.rate().unwrap().z() - Speed::one()).abs() < Speed::new(1e-12));
    assert!((forced.basis().rotation().as_matrix()[1][0] - 0.5f64.sin()).abs() < 1e-10);
    let mut full = body.entries();
    full[0][1] = Moment::new(0.5);
    assert!(Inertia::<Body>::new(full).is_err());
    full[1][0] = full[0][1];
    let rotated = Inertia::<Body>::new(full).unwrap();
    let a = rotated
        .acceleration(Rate::new(0., 0., 0.), Torque::new(2., 0.5, 0.))
        .unwrap();
    assert!((a.x() - Limit::one()).abs() < Limit::new(1e-14));

    println!(
        "Forced rotation ends at {:.6} about Z",
        forced.rate().unwrap().z()
    );
}

#[test]
fn euler() {
    main()
}
