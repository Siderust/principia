// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Inertially fixed and two-vector attitudes (TRIAD construction).
//! The primary is exact. The secondary fixes roll via its projection
//! perpendicular to the primary. No arbitrary roll or fallback axis.
use crate::Epoch as Time;
use crate::{
    attitude::{AngularAcceleration, Provider, Rate, State},
    frames::InertialFrame,
    PrincipiaError as Error,
};
use affn::{cartesian::Direction, frames::ReferenceFrame, transform::BasisChange, Rotation3};
use tempoch::ContinuousScale;
/// Constant inertial orientation for all finite epochs.
pub struct Fixed<B: ReferenceFrame, F: InertialFrame>(pub BasisChange<B, F>);
impl<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale> Provider<B, F, S> for Fixed<B, F> {
    fn sample(&self, t: Time<S>) -> Result<State<B, F, S>, Error> {
        State::new(
            t,
            self.0,
            Some(Rate::new(0., 0., 0.)),
            Some(AngularAcceleration::new(0., 0., 0.)),
        )
    }
}
/// Primary and secondary unit axes expressed in the same frame.
pub struct Pair<F: ReferenceFrame>(pub Direction<F>, pub Direction<F>);
/// How to resolve inconsistent included angles.
#[derive(Clone, Copy)]
pub enum Alignment {
    /// Align only the projection of the secondary.
    Projected,
    /// Require both unit vectors to agree within 1e-12 in Euclidean norm.
    Exact,
}
const DEGENERATE: Error = Error::DegenerateGeometry {
    reason: "two independent pointing axes required",
};
// Both pairs map into the same canonical primary/roll axes. The frame
// parameter prevents reversing either leg of the composition.
#[derive(Clone, Copy, Debug)]
struct Triad;
impl ReferenceFrame for Triad {
    fn frame_name() -> &'static str {
        "Pointing triad"
    }
}
impl<F: ReferenceFrame> Pair<F> {
    fn triad(&self) -> Result<BasisChange<F, Triad>, Error> {
        // Bound conditioning on either side of parallel and antiparallel.
        if 1. - self.0.dot(&self.1).abs() <= 1e-12 {
            return Err(DEGENERATE);
        }
        let z = self.0.cross(&self.1).ok_or(DEGENERATE)?;
        let y = z.cross(&self.0).ok_or(DEGENERATE)?;
        Rotation3::try_from_matrix([self.0.as_array(), y.as_array(), z.as_array()])
            .map(BasisChange::new)
            .map_err(|_| DEGENERATE)
    }
}
/// Solve at a single epoch. Target derivatives cannot be inferred from
/// these samples. Parallel and near-parallel pairs fail under both policies.
pub fn align<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    t: Time<S>,
    body: Pair<B>,
    target: Pair<F>,
    policy: Alignment,
) -> Result<State<B, F, S>, Error> {
    let map = body.triad()?.then(target.triad()?.inverse());
    if matches!(policy, Alignment::Exact) {
        let residual: f64 = map
            .apply_direction(body.1)
            .as_array()
            .into_iter()
            .zip(target.1.as_array())
            .map(|(x, y)| (x - y) * (x - y))
            .sum();
        if residual > 1e-24 {
            return Err(Error::InvalidParameter {
                reason: "incompatible secondary pointing constraint",
            });
        }
    }
    State::new(t, map, None, None)
}
