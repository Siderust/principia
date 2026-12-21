// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Equal and opposite engines generate a pure couple and consume fuel.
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
use principia::{
    finite_thrust::{Segment, Thrust},
    mass::Exhaust,
    surface::Arm,
    thrusters::*,
};
use qtty::acceleration::MetersPerSecondSquared;
fn main() {
    let t = epoch(0.);
    let a = QuarterTurn(t);
    let mount = |x, y| Mount::<Body, TT> {
        axis: Direction::new(x, 0., 0.).unwrap(),
        point: Arm::new(Vector::new(0., y, 0.)).unwrap(),
        exhaust: Exhaust::new(Second::new(100.), MetersPerSecondSquared::new(10.)).unwrap(),
        segment: Segment::new(t, epoch(1.), Thrust::new(10.), Thrust::new(10.)).unwrap(),
    };
    let centered = evaluate(t, &a, &[mount(1., 0.)]).unwrap();
    assert_eq!(centered.translation.force.y().value(), 10.);
    assert_eq!(centered.torque.z().value(), 0.);
    let offset = evaluate(t, &a, &[mount(1., 1.)]).unwrap();
    assert_eq!(offset.torque.z().value(), -10.);
    assert_eq!(offset.translation.force.y().value(), 10.);
    let pair = [mount(1., 1.), mount(-1., -1.)];
    let couple = evaluate(t, &a, &pair).unwrap();
    assert_eq!(couple.translation.force.y().value(), 0.);
    assert_eq!(couple.torque.z().value(), -20.);
    assert_eq!(couple.translation.rate.value(), -0.02);
    let mut mixed = pair;
    mixed[1].exhaust = Exhaust::new(Second::new(200.), MetersPerSecondSquared::new(10.)).unwrap();
    let mixed_result = evaluate(t, &a, &mixed).unwrap();
    assert_eq!(mixed_result.translation.force.magnitude().value(), 0.);
    assert!((mixed_result.translation.rate.value() + 0.015).abs() < 1e-16);
    let pair = mixed;
    assert!(evaluate(epoch(1.), &a, &pair).is_err());
    assert_eq!(
        evaluate(epoch(1.), &QuarterTurn(epoch(1.)), &pair)
            .unwrap()
            .translation
            .rate
            .value(),
        0.
    );
    assert!(Arm::<Body>::new(Vector::new(0., f64::INFINITY, 0.)).is_err());
}
#[test]
fn couple() {
    main()
}
