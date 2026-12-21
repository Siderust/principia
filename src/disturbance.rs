// SPDX-License-Identifier: AGPL-3.0-only
//! Independent disturbance torques about a rigid body's center of mass.
//! Supply all vectors in body axes at the evaluation epoch. The gravity
//! gradient retains the first tidal term of a central field, requiring body
//! dimensions small compared with range. The magnetic field is uniform
//! over a point dipole. No field, ephemeris or hardware model is assumed.
//! See Schaub & Junkins, *Analytical Mechanics of Space Systems* and the
//! [Basilisk reference tests](https://github.com/AVSLab/basilisk/tree/c6470606cb74641eeec80c9bd4dae344cdaa9fd6/src/simulation/dynamics).
use crate::{
    rigid::{Inertia, Moment},
    surface::Torque,
    PrincipiaError as Error,
};
use affn::{
    cartesian::{Displacement, Vector},
    frames::ReferenceFrame,
};
use qtty::{
    unit::{Ampere, Kilometer, Meter, Tesla},
    GravitationalParameter, Prod,
};

/// Body magnetic moment in A m².
pub type Dipole<B> = Vector<B, Prod<Ampere, Prod<Meter, Meter>>>;
/// Externally evaluated magnetic field in tesla.
pub type Field<B> = Vector<B, Tesla>;
fn checked<B: ReferenceFrame>(torque: Torque<B>) -> Result<Torque<B>, Error> {
    if torque.is_finite() {
        Ok(torque)
    } else {
        Err(Error::NonFiniteValue {
            context: "disturbance torque",
        })
    }
}
/// Magnetic torque m × B in N m.
pub fn magnetic<B: ReferenceFrame>(dipole: Dipole<B>, field: Field<B>) -> Result<Torque<B>, Error> {
    let [x, y, z] = *dipole.as_array();
    let [a, b, c] = *field.as_array();
    checked(Torque::new(
        (y * c - z * b).to(),
        (z * a - x * c).to(),
        (x * b - y * a).to(),
    ))
}
/// First-order torque 3μ/r³ n × (I n) in N m. The displacement points
/// from the attracting center to the body center of mass in km.
pub fn gravity_gradient<B: ReferenceFrame>(
    inertia: &Inertia<B>,
    position: Displacement<B, Kilometer>,
    mu: GravitationalParameter,
) -> Result<Torque<B>, Error> {
    let r = position.magnitude();
    if !r.is_finite()
        || r <= qtty::length::Kilometers::zero()
        || !mu.is_finite()
        || mu <= GravitationalParameter::zero()
    {
        return Err(Error::InvalidParameter {
            reason: "positive range and gravitational parameter required",
        });
    }
    let n = position.as_array().map(|x| x / r);
    let [x, y, z] = n;
    let [a, b, c] = inertia
        .entries()
        .map(|row| row.into_iter().zip(n).map(|(i, j)| i * j).sum::<Moment>());
    let scale = mu / r / r / r * 3.;
    checked(Torque::new(
        ((c * y - b * z) * scale).to(),
        ((a * z - c * x) * scale).to(),
        ((b * x - a * y) * scale).to(),
    ))
}
