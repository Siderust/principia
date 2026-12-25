// SPDX-License-Identifier: AGPL-3.0-only

#![allow(clippy::print_stdout)]

//! Same two-body variational kernel as the freestanding link probe.

#[path = "common/portable.rs"]
mod kernel;
use qtty::Second;

fn main() {
    let dt = Second::new(60.);
    let (end, phi) = kernel::orbit(dt).unwrap();
    let angle = (398_600.441_8_f64 / 7000_f64.powi(3)).sqrt() * 60.;
    let (sin, cos) = angle.sin_cos();
    for (x, r) in end
        .position
        .as_array()
        .iter()
        .zip([7000. * cos, 7000. * sin, 0.])
    {
        assert!((x.value() - r).abs() < 1e-8);
    }
    // Out-of-plane linear perturbations obey z'' = -n² z.
    assert!((phi.as_array()[2][2] - cos).abs() < 1e-11);

    println!(
        "After 60 s, x = {:.6} km and dz/dz₀ = {:.9}",
        end.position.x().value(),
        phi.as_array()[2][2]
    );
}

#[test]
fn circular_reference() {
    main()
}
