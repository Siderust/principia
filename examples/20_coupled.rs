// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! A fixed 1 kg body in free flight with a body-fixed force and feedback torque.

mod common;
use affn::{transform::BasisChange, Rotation3};
use common::{epoch, Body, Space};
use principia::{
    attitude::{Rate, State},
    coupled::*,
    force::Force,
    mass::{Kg, Mass},
    pointing::Fixed,
    rigid::{Inertia, Moment},
    slew::Speed,
    state::{Acceleration, Position, Velocity},
    surface::{Torque, Wrench},
    DynamicsState,
};
use qtty::{angular::Radians, length::Kilometers, KmPerSeconds, Second};
type Motion = DynamicsState<tempoch::TT, (), Space>;
type Attitude = State<Body, Space, tempoch::TT>;

type NewtonMeters = qtty::Quantity<qtty::Prod<qtty::unit::Newton, qtty::unit::Meter>>;

fn main() {
    let basis = BasisChange::new(Rotation3::IDENTITY);
    let vehicle = Vehicle {
        mass: Mass::new(Kg::one(), None).unwrap(),
        inertia: Inertia::<Body>::principal([Moment::one(); 3]).unwrap(),
    };
    let m = Motion::new(
        epoch(0.),
        Position::new(1., 0., 0.),
        Velocity::new(0., 1., 0.),
    );
    let attitude = |t, w| Attitude::new(epoch(t), basis, Some(Rate::new(0., 0., w)), None).unwrap();
    let start = Sample::new(m, attitude(0., 0.)).unwrap();
    let h = Second::new(0.1);
    let coast = |_: &Motion, _: &Attitude| {
        Ok(Loads {
            acceleration: Acceleration::new(0., 0., 0.),
            body: Wrench::zero(),
        })
    };
    let fixed = Fixed(basis);
    let prescribed = Vehicle::prescribed(vehicle.mass, &m, &fixed, h, coast).unwrap();
    let free = vehicle.step(&start, h, coast).unwrap();
    assert_eq!(prescribed.velocity.y(), free.motion().velocity.y());
    assert_eq!(free.motion().velocity.magnitude(), m.velocity.magnitude());
    assert!((free.motion().position.y() - Kilometers::new(0.1)).abs() < Kilometers::new(1e-14));
    let mut stages = 0;
    let driven = vehicle
        .step(&start, h, |motion, a| {
            assert_eq!(motion.epoch, a.epoch());
            stages += 1;
            // 1 N m plus 1 N m per km/s of inertial x speed.
            let z = NewtonMeters::one()
                + (NewtonMeters::one() * motion.velocity.x() / KmPerSeconds::one()).to();
            Ok(Loads {
                acceleration: Acceleration::new(0., 0., 0.),
                body: Wrench {
                    force: Force::new(1000., 0., 0.),
                    torque: Torque::from_array([NewtonMeters::zero(), NewtonMeters::zero(), z]),
                },
            })
        })
        .unwrap();
    assert_eq!(stages, 4);
    assert!(driven.motion().velocity.y() > m.velocity.y());
    assert!((driven.attitude().rate().unwrap().z() - Speed::new(0.105)).abs() < Speed::new(1e-7));
    let scales = Scales {
        position: Kilometers::one(),
        velocity: KmPerSeconds::one(),
        angle: Radians::one(),
        rate: Speed::one(),
    };
    assert_eq!(scales.norm(&free, &free).unwrap(), 0.);
    assert!(scales.norm(&free, &driven).unwrap() > 0.1);
    assert!(scales.norm(&start, &driven).is_err());
    assert!(start.reset(prescribed, attitude(0.1, 0.)).is_err());
    assert!(start.reset(m, attitude(0., 1.)).is_ok());
    assert!(Sample::new(m, attitude(1., 0.)).is_err());

    println!(
        "With feedback, the body Z rate after 0.1 s is {:.6}",
        driven.attitude().rate().unwrap().z()
    );
}

#[test]
fn feedback() {
    main()
}
