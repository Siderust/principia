// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Finite thrust in newtons. Each engine has a separate exhaust speed.
//! Split integration at all segment endpoints. A dry-mass crossing is a
//! separate event: bracket it before accepting a step with [Mass::advance](crate::mass::Mass::advance).
//! Never infer scalar accumulated delta-v from a net force integral.
use crate::Epoch as Time;
use crate::{
    force::{along, Force},
    mass::{Exhaust, MassRate},
    PrincipiaError as Error,
};
use affn::{cartesian::Direction, frames::ReferenceFrame};
use qtty::Second;
use tempoch::ContinuousScale;
/// A nonnegative commanded thrust in N.
pub type Thrust = qtty::force::Newtons;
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
        if t < Thrust::zero() || !t.is_finite() {
            return Err(Error::InvalidParameter {
                reason: "negative or nonfinite thrust",
            });
        }
        Self::checked(along(d, t)?, (-t / exhaust.speed()).to())
    }
    /// Combine simultaneous contributions without cancelling fuel use.
    pub fn combine(self, other: Self) -> Result<Self, Error> {
        Self::checked(self.force + other.force, self.rate + other.rate)
    }
    fn checked(force: Force<F>, rate: MassRate) -> Result<Self, Error> {
        if !rate.is_finite() || rate > MassRate::zero() || !force.is_finite() {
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
        let span = end - start;
        if !span.is_finite()
            || span <= Second::zero()
            || [initial, final_value]
                .iter()
                .any(|&t| !t.is_finite() || t < Thrust::zero())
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
        if !(at - self.start).is_finite() {
            return Err(Error::InvalidParameter {
                reason: "invalid sample time",
            });
        }
        if at < self.start || at >= self.end {
            return Ok(Output::off());
        }
        let u = (at - self.start) / (self.end - self.start);
        let t = self.initial * (qtty::dimensionless::Ratios::one() - u) + self.final_value * u;
        if t == Thrust::zero() {
            return Ok(Output::off());
        }
        let (axis, engine) = command(at)?;
        Output::engine(t, axis, engine)
    }
}
