// SPDX-License-Identifier: AGPL-3.0-only
//! Fixed mass and inertia dynamics. Use [crate::rk4_step] for translation
//! alone, [Vehicle::prescribed] for externally supplied orientation and
//! [Vehicle::step] for mutual feedback. All use the same Sinum RK4 kernel.
//! Each callback sees one common stage epoch and returns one set of loads.
//! No mass flow, moving center, inertia evolution or adaptive controller.
//!
//! Use step doubling and [Scales] to assess resolution. For interior samples,
//! integrate a shortened step from the original endpoint. There is no dense
//! polynomial. Split at events, construct the new state with [Sample::reset]
//! and restart. Never reuse samples across an impulse. Quaternion projection
//! and the squared-norm drift limit follow [crate::rigid].
use crate::{
    attitude::{self, Provider, State},
    frames::InertialFrame,
    integrators::adapter::{fixed, Pair, Phase},
    mass::Mass,
    rigid::{Inertia, Spin},
    slew::Speed,
    state::Acceleration,
    surface::Wrench,
    DynamicsState, PrincipiaError as Error, StateDerivative,
};
use affn::{centers::ReferenceCenter, frames::ReferenceFrame};
use qtty::{angular::Radians, length::Kilometers, KmPerSeconds, Second};
use tempoch::ContinuousScale;

/// Fixed mechanical properties at the common center of mass.
pub struct Vehicle<B: ReferenceFrame> {
    /// Total mass held constant throughout the step.
    pub mass: Mass,
    /// Constant body tensor.
    pub inertia: Inertia<B>,
}
/// Inertial acceleration independent of the applied body wrench.
pub struct Loads<B: ReferenceFrame, F: InertialFrame> {
    /// E.g. gravity in km/s².
    pub acceleration: Acceleration<F>,
    /// Body force and torque about the center of mass.
    pub body: Wrench<B>,
}
/// Translation and rotation at the same epoch.
pub struct Sample<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, C: ReferenceCenter> {
    motion: DynamicsState<S, C, F>,
    attitude: State<B, F, S>,
}
const INVALID: Error = Error::InvalidParameter {
    reason: "incompatible coupled state or load",
};
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, C: ReferenceCenter>
    Sample<B, F, S, C>
{
    /// Require a common epoch and a known angular velocity.
    pub fn new(motion: DynamicsState<S, C, F>, attitude: State<B, F, S>) -> Result<Self, Error> {
        if motion.epoch != attitude.epoch() || !motion.is_finite() || attitude.rate().is_none() {
            return Err(INVALID);
        }
        Ok(Self { motion, attitude })
    }
    /// Translational state in inertial coordinates.
    pub fn motion(&self) -> &DynamicsState<S, C, F> {
        &self.motion
    }
    /// Body orientation and body rate.
    pub fn attitude(&self) -> &State<B, F, S> {
        &self.attitude
    }
    /// Install a post-event state atomically at the same instant and center.
    pub fn reset(
        &self,
        motion: DynamicsState<S, C, F>,
        attitude: State<B, F, S>,
    ) -> Result<Self, Error>
    where
        C::Params: PartialEq,
    {
        if motion.epoch != self.motion.epoch
            || motion.position.center_params() != self.motion.position.center_params()
        {
            return Err(INVALID);
        }
        Self::new(motion, attitude)
    }
}
fn translation<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, C: ReferenceCenter>(
    mass: Mass,
    m: &DynamicsState<S, C, F>,
    a: &State<B, F, S>,
    loads: &Loads<B, F>,
) -> Result<StateDerivative<F>, Error> {
    let f = a
        .basis()
        .apply_vector(loads.body.force)
        .map_err(|_| INVALID)?;
    StateDerivative::try_new(m.velocity, mass.acceleration(f, loads.acceleration)?)
}
impl<B: ReferenceFrame> Vehicle<B> {
    /// Advance translation only, sampling the prescribed provider at every stage.
    /// The prescription is externally enforced, so applied torque is ignored.
    pub fn prescribed<F: InertialFrame, S: ContinuousScale, C: ReferenceCenter>(
        mass: Mass,
        motion: &DynamicsState<S, C, F>,
        provider: &impl Provider<B, F, S>,
        h: Second,
        mut loads: impl FnMut(&DynamicsState<S, C, F>, &State<B, F, S>) -> Result<Loads<B, F>, Error>,
    ) -> Result<DynamicsState<S, C, F>, Error> {
        let end = fixed(Phase::from_state(motion), h, |dt, y| {
            let m = y.at(motion, dt);
            let a = attitude::evaluate(provider, m.epoch)?;
            translation(mass, &m, &a, &loads(&m, &a)?)
        })?;
        Ok(end.at(motion, h))
    }
    /// Advance both systems with stage-synchronous translation and rotation.
    /// Torques use body axes, forces are rotated into inertial axes.
    pub fn step<F: InertialFrame, S: ContinuousScale, C: ReferenceCenter>(
        &self,
        start: &Sample<B, F, S, C>,
        h: Second,
        mut loads: impl FnMut(&DynamicsState<S, C, F>, &State<B, F, S>) -> Result<Loads<B, F>, Error>,
    ) -> Result<Sample<B, F, S, C>, Error> {
        let y = Pair(
            Phase::from_state(&start.motion),
            Spin::new(&start.attitude)?,
        );
        let Pair(p, q) = fixed(y, h, |dt, Pair(p, q)| {
            let m = p.at(&start.motion, dt);
            let a = q.sample(m.epoch, false)?;
            let l = loads(&m, &a)?;
            Ok(Pair(
                translation(self.mass, &m, &a, &l)?,
                q.rhs(&self.inertia, l.body.torque)?,
            ))
        })?;
        let m = p.at(&start.motion, h);
        let a = q.sample(m.epoch, true)?;
        Sample::new(m, a)
    }
}
/// Absolute block scales for an endpoint discrepancy. Each must be positive.
pub struct Scales {
    /// Position in km.
    pub position: Kilometers,
    /// Velocity in km/s.
    pub velocity: KmPerSeconds,
    /// Shortest rotation angle in radians.
    pub angle: Radians,
    /// Rate in rad/s.
    pub rate: Speed,
}
impl Scales {
    /// Maximum of the four normalized Euclidean/angle errors at a common epoch.
    pub fn norm<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, C: ReferenceCenter>(
        &self,
        a: &Sample<B, F, S, C>,
        b: &Sample<B, F, S, C>,
    ) -> Result<f64, Error>
    where
        C::Params: PartialEq,
    {
        if a.motion.epoch != b.motion.epoch
            || !self.position.is_finite()
            || !self.velocity.is_finite()
            || !self.angle.is_finite()
            || !self.rate.is_finite()
            || self.position <= Kilometers::zero()
            || self.velocity <= KmPerSeconds::zero()
            || self.angle <= Radians::zero()
            || self.rate <= Speed::zero()
        {
            return Err(INVALID);
        }
        let r = a
            .motion
            .position
            .checked_sub(&b.motion.position)
            .map_err(|_| INVALID)?;
        let angle = a
            .attitude
            .basis()
            .then(b.attitude.basis().inverse())
            .rotation()
            .to_axis_angle()
            .map_err(|_| INVALID)?
            .angle();
        let w = a.attitude.rate().ok_or(INVALID)? - b.attitude.rate().ok_or(INVALID)?;
        let errors = [
            r.magnitude() / self.position,
            (a.motion.velocity - b.motion.velocity).magnitude() / self.velocity,
            angle / self.angle,
            w.magnitude() / self.rate,
        ];
        if errors.iter().any(|e| !e.is_finite()) {
            return Err(INVALID);
        }
        Ok(errors
            .into_iter()
            .fold(qtty::dimensionless::Ratios::zero(), qtty::Quantity::max)
            .value())
    }
}
