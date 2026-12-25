// SPDX-License-Identifier: AGPL-3.0-only
//! Independent disturbance torques about a rigid body's center of mass.
//! Inputs keep their own frames: environment vectors stay inertial, and
//! each call resolves the body-to-inertial attitude at the evaluation epoch
//! and expresses the torque in body axes. The gravity gradient retains the
//! first tidal term of a central field, requiring body dimensions small
//! compared with range. The magnetic field is uniform over a point dipole.
//! No field, ephemeris or hardware model is assumed.
//! See Schaub & Junkins, *Analytical Mechanics of Space Systems* and the
//! [Basilisk reference tests](https://github.com/AVSLab/basilisk/tree/c6470606cb74641eeec80c9bd4dae344cdaa9fd6/src/simulation/dynamics).
use crate::Epoch as Time;
use crate::{
    frames::{orientation, AttitudeProvider, InertialFrame},
    rigid::{Inertia, Moment},
    state::DynamicsState,
    surface::Torque,
    PrincipiaError as Error,
};
use affn::{
    cartesian::{Displacement, Vector},
    centers::ReferenceCenter,
    frames::ReferenceFrame,
};
use qtty::{
    unit::{Ampere, Kilometer, Meter, Tesla},
    GravitationalParameter, Prod,
};
use tempoch::ContinuousScale;

/// Body magnetic moment in A m².
pub type Dipole<B> = Vector<B, Prod<Ampere, Prod<Meter, Meter>>>;
/// Externally evaluated magnetic field in tesla.
pub type Field<F> = Vector<F, Tesla>;
fn body_axes<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, U: qtty::Unit>(
    epoch: Time<S>,
    attitude: &impl AttitudeProvider<B, F, S>,
    vector: Vector<F, U>,
) -> Result<Vector<B, U>, Error> {
    orientation(epoch, attitude)?
        .inverse()
        .apply_vector(vector)
        .map_err(|_| Error::NonFiniteValue {
            context: "disturbance frame change",
        })
}
fn checked<B: ReferenceFrame>(torque: Torque<B>) -> Result<Torque<B>, Error> {
    if torque.is_finite() {
        Ok(torque)
    } else {
        Err(Error::NonFiniteValue {
            context: "disturbance torque",
        })
    }
}
/// Magnetic torque m × B in N m, in body axes about the center of mass.
/// The caller's field model is evaluated at `epoch` in the inertial frame
/// `F` and rotated into body axes with the attitude at the same epoch.
pub fn magnetic<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    epoch: Time<S>,
    attitude: &impl AttitudeProvider<B, F, S>,
    field: impl FnOnce(Time<S>) -> Result<Field<F>, Error>,
    dipole: Dipole<B>,
) -> Result<Torque<B>, Error> {
    let field = body_axes(epoch, attitude, field(epoch)?)?;
    magnetic_body(dipole, field)
}
fn magnetic_body<B: ReferenceFrame>(
    dipole: Dipole<B>,
    field: Field<B>,
) -> Result<Torque<B>, Error> {
    let [x, y, z] = *dipole.as_array();
    let [a, b, c] = *field.as_array();
    checked(Torque::new(
        (y * c - z * b).to(),
        (z * a - x * c).to(),
        (x * b - y * a).to(),
    ))
}
/// First-order torque 3μ/r³ n × (I n) in N m, in body axes. The
/// attracting body is the state's center `C`, and `mu` must be the
/// gravitational parameter of that body. The state's position is rotated
/// into body axes with the attitude at the state's epoch.
pub fn gravity_gradient<B, F, S, C>(
    inertia: &Inertia<B>,
    state: &DynamicsState<S, C, F>,
    attitude: &impl AttitudeProvider<B, F, S>,
    mu: GravitationalParameter,
) -> Result<Torque<B>, Error>
where
    B: ReferenceFrame,
    F: InertialFrame,
    S: ContinuousScale,
    C: ReferenceCenter,
{
    let position = Displacement::<F, Kilometer>::from_array(*state.position.as_array());
    let position = body_axes(state.epoch, attitude, position)?;
    gravity_gradient_body(inertia, position, mu)
}
fn gravity_gradient_body<B: ReferenceFrame>(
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
