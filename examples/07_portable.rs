// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! Same two-body variational kernel as the freestanding link probe.

#[path = "common/portable.rs"]
mod kernel;
use qtty::{dynamics::GM_EARTH, length::Kilometers, KmPerSecond, Prod, Second};

fn main() {
    let dt = Second::new(60.);
    let (end, phi) = kernel::orbit(dt).unwrap();
    let radius = Kilometers::new(7000.);
    let speed = (GM_EARTH / radius)
        .to::<Prod<KmPerSecond, KmPerSecond>>()
        .sqrt();
    let angle = (qtty::angular::Radians::one() * speed * dt / radius).to::<qtty::unit::Radian>();
    let (sin, cos) = angle.sin_cos();
    for (x, r) in
        end.position
            .as_array()
            .iter()
            .zip([radius * cos, radius * sin, Kilometers::zero()])
    {
        assert!((*x - r).abs() < Kilometers::new(1e-8));
    }
    // Out-of-plane linear perturbations obey z'' = -n² z.
    assert!((phi.as_array()[2][2] - cos).abs() < 1e-11);

    println!(
        "After 60 s, x = {:.6} and dz/dz₀ = {:.9}",
        end.position.x(),
        phi.as_array()[2][2]
    );
}

#[test]
fn circular_reference() {
    main()
}
