// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! Circular reference at TT J2000, matching Sinum's 60 s Principia fixture.

use principia::Epoch as Time;
use principia::{
    state::{Position, Velocity},
    *,
};
use qtty::{dynamics::GM_EARTH, length::Kilometers, KmPerSecond, KmPerSeconds, Prod, Second};
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
struct Space;
impl affn::frames::ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}

fn main() {
    let radius = Kilometers::new(7000.);
    let speed = (GM_EARTH / radius)
        .to::<Prod<KmPerSecond, KmPerSecond>>()
        .sqrt();
    let model = TwoBody::new(GM_EARTH);
    let t = Time::<TT>::from_raw_j2000_seconds(Second::zero()).unwrap();
    let s = DynamicsState::new(
        t,
        Position::<(), Space>::from_array_origin([radius, Kilometers::zero(), Kilometers::zero()]),
        Velocity::from_array([KmPerSeconds::zero(), speed, KmPerSeconds::zero()]),
    );
    let h = Second::new(60.);
    let tol = IntegratorTolerances::uniform(1e-4, 1e-6, 1e-9);
    let check = |y: DynamicsState<TT, (), Space>, p: Kilometers, u: KmPerSeconds| {
        let (sin, cos) = (qtty::angular::Radians::one() * speed * h / radius)
            .to::<qtty::unit::Radian>()
            .sin_cos();
        assert_eq!(y.epoch, principia::epoch::shift(t, h).unwrap());
        for (x, r) in
            y.position
                .as_array()
                .iter()
                .zip([radius * cos, radius * sin, Kilometers::zero()])
        {
            assert!((*x - r).abs() < p)
        }
        for (x, r) in
            y.velocity
                .as_array()
                .iter()
                .zip([-speed * sin, speed * cos, KmPerSeconds::zero()])
        {
            assert!((*x - r).abs() < u)
        }
    };
    check(
        rk4_step(&model, &s, h, &()).unwrap(),
        Kilometers::new(8e-5),
        KmPerSeconds::new(8e-8),
    );
    check(
        Dopri5::new(tol).step(&model, &s, h, &()).unwrap().0,
        Kilometers::new(8e-7),
        KmPerSeconds::new(8e-10),
    );
    let (end, _, _, dense, _) = dop853_step(&model, &s, h, tol, Second::new(1e-6), h, &()).unwrap();
    check(end, Kilometers::new(2e-10), KmPerSeconds::new(2e-13));
    let mid = principia::epoch::shift(t, h * 0.5).unwrap();
    assert!(
        (dense.interpolate(mid).unwrap().position.x() - Kilometers::new(6_996.339_383_876_048_5))
            .abs()
            < Kilometers::new(1e-6)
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
