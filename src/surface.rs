// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Rigid geometry, SI units. All arms point from the same center of mass
//! to the application point. A body marker identifies the vehicle and its
//! axes. Rebuild geometry when the center of mass moves.
//! Facets are planar and one-sided. The caller determines mutual occlusion.
//! No self-shadowing, multiple scattering or changing geometry is inferred.
use crate::{force::Force, PrincipiaError as Error};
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
        if !offset.is_finite() {
            return Err(Error::NonFiniteValue {
                context: "lever arm",
            });
        }
        Ok(Self(offset))
    }
    /// Apply a force at this point, computing τ = r × F.
    pub fn apply(self, force: Force<B>) -> Result<Wrench<B>, Error> {
        let [x, y, z] = *self.0.as_array();
        let [a, b, c] = *force.as_array();
        Wrench::checked(
            force,
            Torque::new(c * y - b * z, a * z - c * x, b * x - a * y),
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
        if !force.is_finite() || !torque.is_finite() {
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
        if !area.is_finite() || area <= SquareMeters::zero() {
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
        self.area * cosine
    }
    /// Apply a model's resultant at its declared center of pressure.
    pub fn apply(self, force: Force<B>) -> Result<Wrench<B>, Error> {
        self.arm.apply(force)
    }
}

pub use crate::frames::orientation;
