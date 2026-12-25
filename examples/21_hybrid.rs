// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! A constant burn followed by separate scheduled and moving-plane examples.

use affn::cartesian::{Direction, Displacement};
use principia::Epoch as Time;
use principia::{
    finite_thrust::{Output, Thrust},
    hybrid::*,
    impulse,
    mass::*,
    state::{Acceleration, Position, Velocity},
    DynamicsState,
};
use qtty::{acceleration::MetersPerSecondSquared, KmPerSeconds, Second};
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
struct Space;
impl affn::frames::ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}

fn main() {
    let t = Time::<TT>::from_raw_j2000_seconds(Second::zero()).unwrap();
    let s = MassiveState {
        motion: DynamicsState::new(
            t,
            Position::<(), Space>::new(0., 0., 0.),
            Velocity::new(1., 0., 0.),
        ),
        mass: Mass::new(Kg::new(10.), Some(Kg::one())).unwrap(),
    };
    let engine = Exhaust::new(Second::new(100.), MetersPerSecondSquared::new(10.)).unwrap();
    let axis = Direction::new(1., 0., 0.).unwrap();
    let thrust = Output::engine(Thrust::new(100.), axis, engine).unwrap();
    let arc = Transition::burn(&s, thrust, Second::new(10.)).unwrap();
    let mass_column = Column {
        position: Displacement::new(0., 0., 0.),
        velocity: Velocity::new(0., 0., 0.),
        mass: Kg::one(),
    };
    let error = arc.apply(&mass_column).unwrap();
    // Independent rocket equation: c=1 km/s, consumed mass=1 kg.
    let dv = |m: f64| (m / (m - 1.)).ln();
    let dx = |m: f64| 10. * (1. - (m - 1.) * dv(m));
    let diff = |f: fn(f64) -> f64| (f(10.0001) - f(9.9999)) / 0.0002;
    assert!((diff(dv) - error.velocity.x().value()).abs() < 1e-10);
    assert!(((dx(10.0001) - dx(9.9999)) / 0.0002 - error.position.x().value()).abs() < 1e-9);
    assert_eq!(
        arc.end(),
        principia::epoch::shift(t, Second::new(10.)).unwrap()
    );
    assert_eq!(arc.orbital().as_array()[0][3], 10.);
    let partials = arc.mass_partials();
    assert_eq!(partials.position.x(), error.position.x() / Kg::one());
    assert_eq!(partials.mass.value(), 1.);
    assert_eq!(arc.mass_gradient().velocity.x().value(), 0.);
    assert!(arc.inject(mass_column.velocity).is_err());
    assert!(Transition::burn(&s, thrust, Second::new(90.)).is_err());
    let zero = Transition::burn(&s, Output::off(), Second::one()).unwrap();
    assert_eq!(zero.mass_partials().velocity.x().value(), 0.);
    let command = Velocity::new(0.5, 0., 0.);
    let scheduled = Transition::reset(&s, command, Some(engine), None).unwrap();
    let propellant = |x| {
        impulse::apply(&s, Velocity::new(x, 0., 0.), Some(engine))
            .unwrap()
            .mass
            .total()
            .value()
    };
    let injected = scheduled.inject(Velocity::new(1., 0., 0.)).unwrap();
    assert!(
        (injected.mass.value() - (propellant(0.50001) - propellant(0.49999)) / 0.00002).abs()
            < 2e-9
    );
    assert!(Transition::reset(&s, mass_column.velocity, Some(engine), None).is_err());
    let p = scheduled
        .covariance(&[mass_column], &[Velocity::new(0.1, -0.2, 0.)])
        .unwrap();
    assert_eq!(p.epoch(), t);
    assert_eq!(p.source().mass.total(), s.mass.total());
    let mass = p.mass();
    let p = p.orbital();
    assert!(p.is_positive_semidefinite(qtty::RelativeTolerance::new(1e-12)));
    let p = p.to_row_major();
    assert!((p[3][4] + 0.02).abs() < 1e-15);
    assert_eq!(p[4][3], p[3][4]);
    assert!(mass.variance.value() > 0. && mass.velocity.x().value() < 0.);
    let coast = |state: &MassiveState<TT, (), Space>| {
        state
            .derivative(
                Acceleration::new(0., 0., 0.),
                Force::new(0., 0., 0.),
                MassRate::zero(),
            )
            .unwrap()
    };
    let before = coast(&s);
    let after = coast(&impulse::apply(&s, command, None).unwrap());
    let event = |speed| {
        Transition::reset(
            &s,
            command,
            None,
            Some(Crossing {
                normal: axis,
                plane_speed: KmPerSeconds::new(speed),
                grazing_limit: KmPerSeconds::new(1e-9),
                before: &before,
                after: &after,
            }),
        )
    };
    // An initial displacement shifts the crossing by -dx/(1-0.5) s.
    let x = |dx: f64| dx + 1. + 0.5 * (1. + dx / 0.5);
    let fd = (x(1e-5) - x(-1e-5)) / 2e-5;
    let crossing = event(0.5).unwrap().orbital().as_array()[0][0];
    assert!((crossing - fd).abs() < 1e-10);
    assert_eq!(scheduled.orbital().as_array()[0][0], 1.);
    assert!(event(1.).is_err());

    println!(
        "Position sensitivity dx/dx₀: scheduled reset = {}, moving plane = {}",
        scheduled.orbital().as_array()[0][0],
        crossing
    );
}

#[test]
fn transport() {
    main()
}
