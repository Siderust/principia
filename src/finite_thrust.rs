// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Finite thrust in newtons. Each engine has a separate exhaust speed.
//! Split integration at all segment endpoints. A dry-mass crossing is a
//! separate event: bracket it before accepting a step with [Mass::advance](crate::mass::Mass::advance).
//! Never infer scalar accumulated delta-v from a net force integral.
use crate::{
    mass::{Exhaust, Force, MassRate},
    PrincipiaError as Error,
};
use affn::{cartesian::Direction, frames::ReferenceFrame};
use qtty::{unit::Newton, Quantity};
use tempoch::{ContinuousScale, Time};
/// A nonnegative commanded thrust in N.
pub type Thrust = Quantity<Newton>;
/// Force and signed mass rate at one epoch.
#[derive(Clone, Copy, Debug)]
pub struct Output<F: ReferenceFrame> {
    /// Resolved thrust vector.
    pub force: Force<F>,
    /// Sum of individual engine consumption rates, kg/s.
    pub rate: MassRate,
}
impl<F: ReferenceFrame> Output<F> {
    /// No thrust or flow.
    pub fn off() -> Self {
        Self {
            force: Force::new(0., 0., 0.),
            rate: MassRate::new(0.),
        }
    }
    /// Ideal single engine, dm/dt = −T/(g₀ Isp).
    pub fn engine(t: Thrust, d: Direction<F>, exhaust: Exhaust) -> Result<Self, Error> {
        if t.value() < 0. || !t.value().is_finite() {
            return Err(Error::InvalidParameter {
                reason: "negative or nonfinite thrust",
            });
        }
        let [x, y, z] = d.as_array().map(|a| a * t.value());
        Self::off().combine(Self {
            force: Force::new(x, y, z),
            rate: MassRate::new(-t.value() / exhaust.speed().value()),
        })
    }
    /// Combine simultaneous contributions without cancelling fuel use.
    pub fn combine(self, other: Self) -> Result<Self, Error> {
        let force = self.force + other.force;
        let rate = self.rate + other.rate;
        if !rate.value().is_finite()
            || rate.value() > 0.
            || force.as_array().iter().any(|a| !a.value().is_finite())
        {
            return Err(Error::InvalidParameter {
                reason: "invalid thrust sum",
            });
        }
        Ok(Self { force, rate })
    }
}

/// A half-open linear thrust segment. Equal endpoints define a constant
/// pulse. Use adjacent segments for throttling, ramps or low-thrust arcs.
pub struct Segment<S: ContinuousScale> {
    start: Time<S>,
    end: Time<S>,
    initial: Thrust,
    final_value: Thrust,
}
impl<S: ContinuousScale> Segment<S> {
    /// The end magnitude is the left limit at cutoff.
    pub fn new(
        start: Time<S>,
        end: Time<S>,
        initial: Thrust,
        final_value: Thrust,
    ) -> Result<Self, Error> {
        let span = (end - start).value();
        if !span.is_finite()
            || span <= 0.
            || [initial, final_value]
                .iter()
                .any(|t| !t.value().is_finite() || t.value() < 0.)
        {
            return Err(Error::InvalidParameter {
                reason: "invalid thrust segment",
            });
        }
        Ok(Self {
            start,
            end,
            initial,
            final_value,
        })
    }
    /// Mandatory integration boundaries independent of depletion.
    pub fn boundaries(&self) -> [Time<S>; 2] {
        [self.start, self.end]
    }
    /// Sample external steering and exhaust conditions at the exact stage
    /// epoch. The provider must reject missing or stale attitude.
    pub fn evaluate<F: ReferenceFrame>(
        &self,
        at: Time<S>,
        command: impl FnOnce(Time<S>) -> Result<(Direction<F>, Exhaust), Error>,
    ) -> Result<Output<F>, Error> {
        if !(at - self.start).value().is_finite() {
            return Err(Error::InvalidParameter {
                reason: "invalid sample time",
            });
        }
        if at < self.start || at >= self.end {
            return Ok(Output::off());
        }
        let u = (at - self.start).value() / (self.end - self.start).value();
        let t = self.initial.value() * (1. - u) + self.final_value.value() * u;
        if t == 0. {
            return Ok(Output::off());
        }
        let (axis, engine) = command(at)?;
        Output::engine(Thrust::new(t), axis, engine)
    }
}
