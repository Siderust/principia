// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon

#![allow(clippy::print_stdout)]

//! Collinear differential gravity and SI force references.

use affn::{cartesian::Direction, frames::ReferenceFrame};
use principia::Epoch as Time;
use principia::{
    environment::*,
    state::{Position, Velocity},
    AccelerationModel, DynamicsState,
};
use qtty::{
    area::SquareMeters, density::KilogramsPerCubicMeter, pressure::Pascals, DragCoefficient,
    GravitationalParameter, Second, SrpCoefficient,
};
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
struct Space;
impl ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}

fn main() {
    let t = Time::<TT>::from_raw_j2000_seconds(Second::new(0.)).unwrap();
    let s = DynamicsState::new(
        t,
        Position::<(), Space>::new(1., 0., 0.),
        Velocity::new(0.01, 0., 0.),
    );
    let model = ThirdBody(GravitationalParameter::new(4.));
    let ephemeris = |epoch| {
        Ok(Source {
            epoch,
            position: Position::new(2., 0., 0.),
        })
    };
    assert_eq!(
        model.acceleration(&s, &ephemeris).unwrap().x(),
        qtty::KmPerSecondsSquared::new(3.)
    );
    assert!(model
        .acceleration(&s, &|_| ephemeris(
            principia::epoch::shift(t, Second::new(1.)).unwrap()
        ))
        .is_err());
    assert!(model
        .acceleration(&s, &|epoch| Ok(Source {
            epoch,
            position: s.position
        }))
        .is_err());
    let area = SquareMeters::new(2.);
    let drag =
        |v| Incident::drag(v, KilogramsPerCubicMeter::new(1.), DragCoefficient::new(2.)).unwrap();
    assert_eq!(
        drag(s.velocity).unwrap().force(area).unwrap().x(),
        qtty::force::Newtons::new(-200.)
    );
    assert!(drag(Velocity::new(0., 0., 0.)).is_none());
    let sun = |exposure| {
        Incident::radiation(
            Direction::<Space>::new(0., 1., 0.).unwrap(),
            Pascals::new(2.),
            SrpCoefficient::new(1.5),
            exposure,
        )
    };
    let radiation_y = sun(0.5).unwrap().force(area).unwrap().y();
    assert_eq!(radiation_y, qtty::force::Newtons::new(-3.));
    assert!(sun(1.1).is_err());

    println!("Radiation force along Y at half exposure = {}", radiation_y);
}

#[test]
fn references() {
    main()
}

#[test]
fn pressure_adapter() {
    use principia::mass::{Kg, Mass};
    struct Wind;
    impl Environment<TT, (), Space> for Wind {
        fn incident(
            &self,
            s: &DynamicsState<TT, (), Space>,
        ) -> Result<Option<Incident<Space>>, principia::PrincipiaError> {
            Incident::drag(
                s.velocity,
                KilogramsPerCubicMeter::new(1.),
                DragCoefficient::new(2.),
            )
        }
    }
    let model = Projected {
        area: SquareMeters::new(2.),
        mass: Mass::new(Kg::new(10.), None).unwrap(),
    };
    let mut s = DynamicsState::new(
        Time::<TT>::from_raw_j2000_seconds(Second::new(0.)).unwrap(),
        Position::<(), Space>::new(0., 0., 0.),
        Velocity::new(0.01, 0., 0.),
    );
    assert_eq!(
        model.acceleration(&s, &Wind).unwrap().x(),
        qtty::KmPerSecondsSquared::new(-0.02)
    );
    s.velocity = Velocity::new(0., 0., 0.);
    assert_eq!(
        model.acceleration(&s, &Wind).unwrap().x(),
        qtty::KmPerSecondsSquared::zero()
    );
}

#[test]
fn oblique_wind_and_invalid_coefficients() {
    let wind = Velocity::<Space>::new(0.003, 0.004, 0.);
    let rho = KilogramsPerCubicMeter::new(2.);
    let drag = |cd| Incident::drag(wind, rho, DragCoefficient::new(cd));
    let force = drag(1.)
        .unwrap()
        .unwrap()
        .force(SquareMeters::one())
        .unwrap();
    // 5 m/s gives 25 Pa, resolved against the 3-4-5 velocity direction.
    let tol = qtty::force::Newtons::new(1e-12);
    assert!((force.x() + qtty::force::Newtons::new(15.)).abs() < tol);
    assert!((force.y() + qtty::force::Newtons::new(20.)).abs() < tol);
    assert!(drag(-1.).is_err());
    assert!(drag(f64::NAN).is_err());
}
