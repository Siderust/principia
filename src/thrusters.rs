// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Ideal body-fixed engines over one commanded segment per mount.
//! Arm and positive force axis are fixed relative to the center of mass.
//! Split integration at all engine boundaries and stop at depletion.
//! No hardware delays, moving center of mass or inertia evolution.
use crate::Epoch as Time;
use crate::{
    finite_thrust::{Output, Segment},
    frames::{orientation, AttitudeProvider, InertialFrame},
    mass::{Exhaust, MassRate},
    surface::{Arm, Torque, Wrench},
    PrincipiaError as Error,
};
use affn::{cartesian::Direction, frames::ReferenceFrame};
use tempoch::ContinuousScale;
/// A rigid mount and one finite-burn profile.
pub struct Mount<B: ReferenceFrame, S: ContinuousScale> {
    /// Vector from the center of mass.
    pub point: Arm<B>,
    /// Direction of force on the vehicle, opposite the exhaust.
    pub axis: Direction<B>,
    /// Validated effective exhaust speed.
    pub exhaust: Exhaust,
    /// Nonnegative command with explicit activation and cutoff.
    pub segment: Segment<S>,
}
/// Inertial thrust and total signed consumption plus body torque.
pub struct Resultant<B: ReferenceFrame, F: InertialFrame> {
    /// Inertial force in N and total mass rate in kg/s.
    pub translation: Output<F>,
    /// Torque in N m about the center of mass, in body axes.
    pub torque: Torque<B>,
}
/// Evaluate all active engines at the same epoch. Sum individual mass
/// rates before rotating the net force to inertial axes.
pub fn evaluate<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    at: Time<S>,
    attitude: &impl AttitudeProvider<B, F, S>,
    engines: &[Mount<B, S>],
) -> Result<Resultant<B, F>, Error> {
    let map = orientation(at, attitude)?;
    let mut rate = MassRate::zero();
    let mut loads = Wrench::zero();
    for engine in engines {
        let out = engine
            .segment
            .evaluate(at, |_| Ok((engine.axis, engine.exhaust)))?;
        rate += out.rate;
        if !rate.is_finite() {
            return Err(Error::NonFiniteValue {
                context: "total engine flow",
            });
        }
        loads = loads.combine(engine.point.apply(out.force)?)?;
    }
    let force = map
        .apply_vector(loads.force)
        .map_err(|_| Error::NonFiniteValue {
            context: "inertial thrust",
        })?;
    Ok(Resultant {
        translation: Output { force, rate },
        torque: loads.torque,
    })
}
