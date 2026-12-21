// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Rigid geometry, SI units. All arms point from the same center of mass
//! to the application point. A body marker identifies the vehicle and its
//! axes. Rebuild geometry when the center of mass moves.
//! Facets are planar and one-sided. The caller determines mutual occlusion.
//! No self-shadowing, multiple scattering or changing geometry is inferred.
use crate::{mass::Force, PrincipiaError as Error};
use affn::{
    cartesian::{Direction, Vector},
    frames::ReferenceFrame,
};
use qtty::{
    area::SquareMeters,
    unit::{Meter, Newton},
    Prod,
};
/// Torque (N m) about the vehicle's center of mass.
pub type Torque<B> = Vector<B, Prod<Newton, Meter>>;
/// Offset in meters, in body axes.
#[derive(Clone, Copy, Debug)]
pub struct Arm<B: ReferenceFrame>(Vector<B, Meter>);
impl<B: ReferenceFrame> Arm<B> {
    /// Bind a finite displacement from the center of mass.
    pub fn new(offset: Vector<B, Meter>) -> Result<Self, Error> {
        if offset.as_array().iter().any(|q| !q.value().is_finite()) {
            return Err(Error::NonFiniteValue {
                context: "lever arm",
            });
        }
        Ok(Self(offset))
    }
    /// Apply a force at this point, computing τ = r × F.
    pub fn apply(self, force: Force<B>) -> Result<Wrench<B>, Error> {
        let [x, y, z] = self.0.as_array().map(|q| q.value());
        let [a, b, c] = force.as_array().map(|q| q.value());
        Wrench::checked(
            force,
            Torque::new(y * c - z * b, z * a - x * c, x * b - y * a),
        )
    }
}
/// Force and torque expressed in the same body frame about the same origin.
#[derive(Clone, Copy, Debug)]
pub struct Wrench<B: ReferenceFrame> {
    /// Total force, N.
    pub force: Force<B>,
    /// Moment about the center of mass, N m.
    pub torque: Torque<B>,
}
impl<B: ReferenceFrame> Wrench<B> {
    fn checked(force: Force<B>, torque: Torque<B>) -> Result<Self, Error> {
        if force.as_array().iter().any(|q| !q.value().is_finite())
            || torque.as_array().iter().any(|q| !q.value().is_finite())
        {
            return Err(Error::NonFiniteValue {
                context: "force or moment",
            });
        }
        Ok(Self { force, torque })
    }
    /// Neutral contribution.
    pub fn zero() -> Self {
        Self {
            force: Force::new(0., 0., 0.),
            torque: Torque::new(0., 0., 0.),
        }
    }
    /// Add contributions with a common reference point.
    pub fn combine(self, other: Self) -> Result<Self, Error> {
        Self::checked(self.force + other.force, self.torque + other.torque)
    }
}
/// A prescribed projected area or a one-sided planar facet.
#[derive(Clone, Copy, Debug)]
pub struct Surface<B: ReferenceFrame> {
    area: SquareMeters,
    normal: Option<Direction<B>>,
    arm: Arm<B>,
}
/// Explicit line-of-sight policy for each environmental source.
#[derive(Clone, Copy)]
pub enum Visibility {
    /// Unobstructed.
    Visible,
    /// Fully blocked.
    Blocked,
}
impl<B: ReferenceFrame> Surface<B> {
    /// None selects a constant projected area. Otherwise supply an outward
    /// unit normal. Optical and drag coefficients belong to the force laws.
    pub fn new(
        area: SquareMeters,
        normal: Option<Direction<B>>,
        arm: Arm<B>,
    ) -> Result<Self, Error> {
        if !area.value().is_finite() || area.value() <= 0. {
            return Err(Error::InvalidParameter {
                reason: "nonpositive or invalid surface area",
            });
        }
        Ok(Self { area, normal, arm })
    }
    /// Project toward the source, excluding the back face.
    pub fn projected(self, toward: Direction<B>, visibility: Visibility) -> SquareMeters {
        let cosine = match visibility {
            Visibility::Blocked => 0.,
            Visibility::Visible => self.normal.map_or(1., |n| n.dot(&toward).clamp(0., 1.)),
        };
        SquareMeters::new(self.area.value() * cosine)
    }
    /// Apply a model's resultant at its declared center of pressure.
    pub fn apply(self, force: Force<B>) -> Result<Wrench<B>, Error> {
        self.arm.apply(force)
    }
}

/// Resolve a body-to-inertial free-vector map at exactly the stage epoch.
/// Provider errors and stale samples both mean there is no usable attitude.
pub fn orientation<
    B: ReferenceFrame,
    F: crate::frames::InertialFrame,
    S: tempoch::ContinuousScale,
>(
    at: tempoch::Time<S>,
    provider: &impl crate::frames::AttitudeProvider<B, F, S>,
) -> Result<affn::transform::BasisChange<B, F>, Error> {
    let sample = provider
        .orientation(at)
        .map_err(|_| Error::InvalidParameter {
            reason: "attitude unavailable",
        })?;
    if sample.epoch != at {
        return Err(Error::InvalidParameter {
            reason: "stale attitude",
        });
    }
    Ok(sample.body_to_inertial)
}
