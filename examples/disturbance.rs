// SPDX-License-Identifier: AGPL-3.0-only
//! External body-frame samples. Basilisk c6470606 reference routines
//! truthGravityGradient and truthMagneticTorque in the GravityGradientEffector
//! and MtbEffector unit tests. Absolute tolerance 1e-17 N m for rounded inputs.
use affn::cartesian::Displacement;
use principia::{
    disturbance::*,
    rigid::{Inertia, Moment},
    surface::Torque,
};
use qtty::GravitationalParameter;
#[derive(Clone, Copy, Debug)]
struct Body;
impl affn::frames::ReferenceFrame for Body {
    fn frame_name() -> &'static str {
        "Body"
    }
}
fn check(t: Torque<Body>, reference: [f64; 3]) {
    for (x, y) in t.as_array().iter().zip(reference) {
        assert!((x.value() - y).abs() < 1e-17)
    }
}
fn main() {
    let inertia = |p: [f64; 3]| Inertia::<Body>::principal(p.map(Moment::new)).unwrap();
    let i = inertia([2., 3., 4.]);
    let mu = GravitationalParameter::new(1.);
    let r = Displacement::new(1., 1., 0.);
    let result = gravity_gradient(&i, r, mu).unwrap();
    assert!((result.z().value() - 3. / (4. * 2f64.sqrt())).abs() < 1e-14);
    check(
        gravity_gradient(&i, Displacement::new(1., 0., 0.), mu).unwrap(),
        [0.; 3],
    );
    check(gravity_gradient(&inertia([2.; 3]), r, mu).unwrap(), [0.; 3]);
    assert!(gravity_gradient(&i, Displacement::new(0., 0., 0.), mu).is_err());
    let m = Dipole::new(0.2, 0.2, 0.2);
    check(magnetic(m, Field::new(0., 0., 0.)).unwrap(), [0.; 3]);
    check(
        magnetic(m, Field::new(2e-5, -3e-5, 4e-5)).unwrap(),
        [1.4e-5, -4e-6, -1e-5],
    );
    // elem2rv(a=7000 km, e=.0001, i=33.3°, Ω=48.2°, ω=347.8°, f=85.3°)
    // rotated with MRP2C([.1,.2,-.3]). No named-body data in the model.
    let body_r = Displacement::new(-6709.79694041021, -950.8562195266306, -1753.1952260801263);
    check(
        gravity_gradient(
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
}
#[test]
fn references() {
    main()
}
