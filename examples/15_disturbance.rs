// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! Basilisk c6470606 reference routines truthGravityGradient and
//! truthMagneticTorque in the GravityGradientEffector and MtbEffector unit
//! tests. Absolute tolerance 1e-17 N m for rounded inputs. Inertial inputs
//! are the body-axes reference vectors mapped through a quarter turn about
//! z, which is exact in binary floating point.

mod common;
#[path = "common/quarter_turn.rs"]
mod quarter_turn;
use common::{epoch, Body, Space};
use principia::{
    disturbance::*,
    rigid::{Inertia, Moment},
    state::{Position, Velocity},
    surface::Torque,
    DynamicsState,
};
use qtty::GravitationalParameter;
use quarter_turn::QuarterTurn;
use tempoch::TT;
fn check(t: Torque<Body>, reference: [f64; 3]) {
    for (x, y) in t.as_array().iter().zip(reference) {
        assert!((*x - NewtonMeters::new(y)).abs() < NewtonMeters::new(1e-17))
    }
}
/// Inertial components of a body-axes vector under [QuarterTurn].
fn inertial([x, y, z]: [f64; 3]) -> [f64; 3] {
    [-y, x, z]
}

type NewtonMeters = qtty::Quantity<qtty::Prod<qtty::unit::Newton, qtty::unit::Meter>>;

fn main() {
    let t = epoch(0.);
    let attitude = QuarterTurn(t);
    let at = |body: [f64; 3]| {
        let [x, y, z] = inertial(body);
        DynamicsState::<TT, (), Space>::new(t, Position::new(x, y, z), Velocity::new(0., 0., 0.))
    };
    let inertia = |p: [f64; 3]| Inertia::<Body>::principal(p.map(Moment::new)).unwrap();
    let i = inertia([2., 3., 4.]);
    let mu = GravitationalParameter::new(1.);
    let gg = |i: &Inertia<Body>, r, mu| gravity_gradient(i, &at(r), &attitude, mu);
    let result = gg(&i, [1., 1., 0.], mu).unwrap();
    assert!(
        (result.z() - NewtonMeters::new(3. / (4. * 2f64.sqrt()))).abs() < NewtonMeters::new(1e-14)
    );
    check(gg(&i, [1., 0., 0.], mu).unwrap(), [0.; 3]);
    check(gg(&inertia([2.; 3]), [1., 1., 0.], mu).unwrap(), [0.; 3]);
    assert!(gg(&i, [0., 0., 0.], mu).is_err());
    assert!(gg(&i, [1., 1., 0.], GravitationalParameter::new(-1.)).is_err());
    // Attitude sampled at another epoch is stale and rejected.
    let late = DynamicsState::<TT, (), Space>::new(
        epoch(1.),
        Position::new(1., 0., 0.),
        Velocity::new(0., 0., 0.),
    );
    assert!(gravity_gradient(&i, &late, &attitude, mu).is_err());
    let m = Dipole::new(0.2, 0.2, 0.2);
    let mag = |b: [f64; 3]| {
        let [x, y, z] = inertial(b);
        magnetic(t, &attitude, |_| Ok(Field::<Space>::new(x, y, z)), m)
    };
    check(mag([0.; 3]).unwrap(), [0.; 3]);
    check(mag([2e-5, -3e-5, 4e-5]).unwrap(), [1.4e-5, -4e-6, -1e-5]);
    assert!(magnetic(
        epoch(1.),
        &attitude,
        |_| Ok(Field::<Space>::new(0., 0., 0.)),
        m
    )
    .is_err());
    // elem2rv(a=7000 km, e=.0001, i=33.3°, Ω=48.2°, ω=347.8°, f=85.3°)
    // rotated with MRP2C([.1,.2,-.3]). No named-body data in the model.
    let body_r = [-6709.79694041021, -950.8562195266306, -1753.1952260801263];
    check(
        gg(
            &inertia([500., 800., 350.]),
            body_r,
            GravitationalParameter::new(398600.436),
        )
        .unwrap(),
        [
            -5.3375785968473495e-5,
            1.2555024199191358e-4,
            1.3618589268920184e-4,
        ],
    );

    println!(
        "Gravity-gradient torque about body Z for r = [1, 1, 0] km: {:.6}",
        result.z()
    );
}

#[test]
fn references() {
    main()
}
