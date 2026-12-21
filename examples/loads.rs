// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Two square meters on a one-meter arm, with a quarter-turn attitude.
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
use principia::frames::{AttitudeProvider, OrientationSample};
struct QuarterTurn(Time<TT>);
impl AttitudeProvider<Body, Space, TT> for QuarterTurn {
    type Error = ();
    fn orientation(&self, _: Time<TT>) -> Result<OrientationSample<Body, Space, TT>, ()> {
        Ok(OrientationSample {
            epoch: self.0,
            body_to_inertial: BasisChange::new(
                Rotation3::try_from_matrix([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).unwrap(),
            ),
        })
    }
}
use affn::cartesian::{Direction, Vector};
use principia::{environment::Incident, loads::evaluate, state::Velocity, surface::*};
use qtty::{
    area::SquareMeters, density::KilogramsPerCubicMeter, pressure::Pascals, DragCoefficient,
    SrpCoefficient,
};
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
    assert_eq!(result.force.x().value(), -6.);
    assert_eq!(result.torque.z().value(), 6.);
    assert_eq!(
        evaluate(t, &a, sun, &[panel(1.), panel(-1.)])
            .unwrap()
            .torque
            .z()
            .value(),
        0.
    );
    for dark in [radiation(0., 1., 0.), radiation(1., 0., 1.)] {
        assert_eq!(
            evaluate(t, &a, dark, &[panel(1.)])
                .unwrap()
                .force
                .x()
                .value(),
            0.
        );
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
        evaluate(t, &a, wind(1.), &[panel(1.)])
            .unwrap()
            .torque
            .z()
            .value(),
        200.
    );
    assert_eq!(
        evaluate(t, &a, wind(0.), &[panel(1.)])
            .unwrap()
            .force
            .x()
            .value(),
        0.
    );
    assert!(evaluate(epoch(1.), &a, sun, &[panel(1.)]).is_err());
}
#[test]
fn pressure() {
    main()
}
