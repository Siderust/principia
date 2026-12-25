// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! Circular reference at TT J2000, matching Sinum's 60 s Principia fixture.

use principia::Epoch as Time;
use principia::{
    state::{Position, Velocity},
    *,
};
use qtty::{GravitationalParameter, Second};
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
struct Space;
impl affn::frames::ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}

fn main() {
    let mu = 398_600.441_8_f64;
    let v = (mu / 7000.).sqrt();
    let model = TwoBody::new(GravitationalParameter::new(mu));
    let t = Time::<TT>::from_raw_j2000_seconds(Second::zero()).unwrap();
    let s = DynamicsState::new(
        t,
        Position::<(), Space>::new(7000., 0., 0.),
        Velocity::new(0., v, 0.),
    );
    let h = Second::new(60.);
    let tol = IntegratorTolerances::uniform(1e-4, 1e-6, 1e-9);
    let check = |y: DynamicsState<TT, (), Space>, p: f64, u: f64| {
        let (sin, cos) = (v * 60. / 7000.).sin_cos();
        assert_eq!(y.epoch, principia::epoch::shift(t, h).unwrap());
        for (x, r) in y
            .position
            .as_array()
            .iter()
            .zip([7000. * cos, 7000. * sin, 0.])
        {
            assert!((x.value() - r).abs() < p)
        }
        for (x, r) in y.velocity.as_array().iter().zip([-v * sin, v * cos, 0.]) {
            assert!((x.value() - r).abs() < u)
        }
    };
    check(rk4_step(&model, &s, h, &()).unwrap(), 8e-5, 8e-8);
    check(
        Dopri5::new(tol).step(&model, &s, h, &()).unwrap().0,
        8e-7,
        8e-10,
    );
    let (end, _, _, dense, _) = dop853_step(&model, &s, h, tol, Second::new(1e-6), h, &()).unwrap();
    check(end, 2e-10, 2e-13);
    let mid = principia::epoch::shift(t, h * 0.5).unwrap();
    assert!(
        (dense.interpolate(mid).unwrap().position.x().value() - 6_996.339_383_876_048_5).abs()
            < 1e-6
    );
    #[cfg(feature = "alloc")]
    {
        let cfg = PropagationConfig::new(t, principia::epoch::shift(t, h).unwrap())
            .with_initial_step(h)
            .with_output_every(h / 4.)
            .with_output_at(vec![mid]);
        let result = propagate(&Dop853::new(tol), &model, s, &cfg, &()).unwrap();
        assert_eq!(result.steps_taken, 1);
        assert_eq!(result.samples.len(), 5);
        assert_eq!(result.samples[2].epoch, mid);
    }

    println!("RK4, DOPRI5 and DOP853 match the circular reference at 60 s within their respective tolerances.");
}

#[test]
fn circular_reference() {
    main()
}
