// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Attitude kinematics without orbital state. R maps body components to
//! inertial components, so `R' = R [ω]×`. Hamilton scalar-first quaternions
//! satisfy q' = q ⊗ (0,ω)/2. Angular derivatives are expressed in body axes.
//!
//! ```compile_fail
//! use principia::{attitude::Rate,RTN,TNW};
//! fn wrong(w:Rate<RTN>)->Rate<TNW>{w}
//! ```
//!
//! ```compile_fail
//! use principia::{attitude::State,frames::InertialFrame,RTN};
//! fn wrong<F:InertialFrame>(s:State<RTN,F,tempoch::TT>)->State<RTN,F,tempoch::TAI>{s}
//! ```
use crate::{
    frames::{AttitudeProvider, InertialFrame, OrientationSample},
    PrincipiaError as Error,
};
use affn::{cartesian::Vector, frames::ReferenceFrame, transform::BasisChange};
use qtty::{
    unit::{Radian, Second},
    Per,
};
use tempoch::{ContinuousScale, Time};
/// Body relative to the reference, rad/s.
pub type Rate<B> = Vector<B, Per<Radian, Second>>;
/// Time derivative of body components, rad/s².
pub type AngularAcceleration<B> = Vector<B, Per<Per<Radian, Second>, Second>>;

/// A sample at one instant. Absence of derivatives means unknown.
pub struct State<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> {
    epoch: Time<S>,
    map: BasisChange<B, F>,
    rate: Option<Rate<B>>,
    acceleration: Option<AngularAcceleration<B>>,
}
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> State<B, F, S> {
    /// Acceleration requires a rate. Zero must be supplied explicitly.
    pub fn new(
        epoch: Time<S>,
        map: BasisChange<B, F>,
        rate: Option<Rate<B>>,
        acceleration: Option<AngularAcceleration<B>>,
    ) -> Result<Self, Error> {
        let (hi, lo) = epoch.raw_seconds_pair();
        if !hi.value().is_finite()
            || !lo.value().is_finite()
            || (rate.is_none() && acceleration.is_some())
            || rate.is_some_and(|v| v.as_array().iter().any(|x| !x.value().is_finite()))
            || acceleration.is_some_and(|v| v.as_array().iter().any(|x| !x.value().is_finite()))
        {
            return Err(Error::InvalidParameter {
                reason: "invalid epoch or angular derivatives",
            });
        }
        Ok(Self {
            epoch,
            map,
            rate,
            acceleration,
        })
    }
    /// Actual sample epoch.
    pub fn epoch(&self) -> Time<S> {
        self.epoch
    }
    /// Body to inertial coordinate map.
    pub fn basis(&self) -> BasisChange<B, F> {
        self.map
    }
    /// Known body rate, if supplied.
    pub fn rate(&self) -> Option<Rate<B>> {
        self.rate
    }
    /// Known angular acceleration, if supplied.
    pub fn acceleration(&self) -> Option<AngularAcceleration<B>> {
        self.acceleration
    }
}

/// Common evaluation contract for prescribed laws and propagated samples.
/// Providers reject extrapolation and missing coverage. Consumers use
/// [evaluate] to enforce an exact epoch match.
pub trait Provider<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> {
    /// Supply the actual evaluated sample with its own epoch.
    fn sample(&self, epoch: Time<S>) -> Result<State<B, F, S>, Error>;
}
/// Reject stale samples, including differences below a single f64 epoch ulp.
pub fn evaluate<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    provider: &impl Provider<B, F, S>,
    epoch: Time<S>,
) -> Result<State<B, F, S>, Error> {
    let s = provider.sample(epoch)?;
    if s.epoch != epoch {
        return Err(Error::InvalidParameter {
            reason: "stale attitude",
        });
    }
    Ok(s)
}
/// A propagated sample covers exactly one instant. No interpolation.
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> Provider<B, F, S> for State<B, F, S> {
    fn sample(&self, epoch: Time<S>) -> Result<State<B, F, S>, Error> {
        if epoch != self.epoch {
            return Err(Error::InvalidParameter {
                reason: "outside propagated coverage",
            });
        }
        State::new(epoch, self.map, self.rate, self.acceleration)
    }
}
/// Borrow any kinematic provider through the existing orientation-only contract.
pub struct Orientation<'a, P>(pub &'a P);
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale, P: Provider<B, F, S>>
    AttitudeProvider<B, F, S> for Orientation<'_, P>
{
    type Error = Error;
    fn orientation(&self, epoch: Time<S>) -> Result<OrientationSample<B, F, S>, Error> {
        let s = evaluate(self.0, epoch)?;
        Ok(OrientationSample {
            epoch: s.epoch,
            body_to_inertial: s.map,
        })
    }
}
