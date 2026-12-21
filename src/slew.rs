// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Rest-to-rest shortest-path turns with a quintic time law.
//! For u = elapsed / duration, h = 10u³ − 15u⁴ + 6u⁵. The peak h'
//! is 15/8 at u=1/2. The extrema of h'' at (3±√3)/6 have absolute
//! value 10/√3. These bounds cover the entire closed interval.
//! C² joins to static holds are possible. No extrapolation or controller.
use crate::{
    attitude::{AngularAcceleration, Provider, Rate, State},
    frames::InertialFrame,
    PrincipiaError as Error,
};
use affn::{frames::ReferenceFrame, transform::BasisChange, Rotation3};
use qtty::{
    angular::Radians,
    unit::{Radian, Second},
    Per, Quantity,
};
use tempoch::{ContinuousScale, Time};
/// Positive angular speed limit in rad/s.
pub type Speed = Quantity<Per<Radian, Second>>;
/// Positive angular acceleration limit in rad/s².
pub type Limit = Quantity<Per<Per<Radian, Second>, Second>>;
/// A validated constant-axis path. Rotation matrices remove the q/−q
/// ambiguity. Half turns within 1e-12 rad require an explicit waypoint.
pub struct Slew<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> {
    start: State<B, F, S>,
    end: State<B, F, S>,
    axis: [f64; 3],
    angle: f64,
}
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> Slew<B, F, S> {
    /// Require explicit rest at both ends and zero acceleration if specified.
    pub fn new(
        start: State<B, F, S>,
        end: State<B, F, S>,
        speed: Speed,
        accel: Limit,
    ) -> Result<Self, Error> {
        let dt = (end.epoch() - start.epoch()).value();
        if [dt, speed.value(), accel.value()]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidParameter {
                reason: "invalid duration or slew limits",
            });
        }
        for s in [&start, &end] {
            if !s
                .rate()
                .is_some_and(|v| v.as_array().iter().all(|x| x.value() == 0.))
                || s.acceleration()
                    .is_some_and(|a| a.as_array().iter().any(|x| x.value() != 0.))
            {
                return Err(Error::InvalidParameter {
                    reason: "rest endpoints required",
                });
            }
        }
        let relative = end
            .basis()
            .then(start.basis().inverse())
            .rotation()
            .to_axis_angle()
            .map_err(|_| Error::DegenerateGeometry {
                reason: "relative rotation",
            })?;
        let angle = relative.angle().value();
        if angle >= core::f64::consts::PI - 1e-12 {
            return Err(Error::DegenerateGeometry {
                reason: "ambiguous half turn",
            });
        }
        if 1.875 * angle / dt > speed.value()
            || (10. / 3_f64.sqrt()) * angle / dt / dt > accel.value()
        {
            return Err(Error::InvalidStepRequest {
                reason: "duration infeasible for quintic slew",
            });
        }
        Ok(Self {
            start,
            end,
            angle,
            axis: relative.axis(),
        })
    }
}
#[cfg(not(feature = "std"))]
use qtty::Real;
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> Provider<B, F, S> for Slew<B, F, S> {
    fn sample(&self, t: Time<S>) -> Result<State<B, F, S>, Error> {
        let from = self.start.epoch();
        let to = self.end.epoch();
        if t < from || t > to {
            return Err(Error::InvalidParameter {
                reason: "outside slew interval",
            });
        }
        let dt = (to - from).value();
        let u = (t - from).value() / dt;
        let h = u * u * u * (10. + u * (-15. + 6. * u));
        let v = 30. * u * u * (1. - u) * (1. - u) * self.angle / dt;
        let a = 60. * u * (1. - u) * (1. - 2. * u) * self.angle / dt / dt;
        let map = if t == to {
            self.end.basis()
        } else if t == from || self.angle == 0. {
            self.start.basis()
        } else {
            let step = Rotation3::from_axis_angle(self.axis, Radians::new(h * self.angle))
                .map_err(|_| Error::DegenerateGeometry {
                    reason: "invalid slew rotation",
                })?;
            BasisChange::new(self.start.basis().rotation() * step)
        };
        let [x, y, z] = self.axis;
        State::new(
            t,
            map,
            Some(Rate::new(x * v, y * v, z * v)),
            Some(AngularAcceleration::new(x * a, y * a, z * a)),
        )
    }
}
