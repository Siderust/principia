// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Variable mass in kg. Fixed-mass integrators remain unchanged.
//! The derivative order is position, velocity, total mass. A signed mass
//! rate includes all streams. Forces already include any exhaust momentum.
//!
//! ```compile_fail
//! use principia::mass::Mass;
//! Mass::new(qtty::Second::new(1.), None).unwrap();
//! ```
use crate::{
    state::{Acceleration, StateDerivative},
    DynamicsState, PrincipiaError as Error,
};
use affn::{centers::ReferenceCenter, frames::ReferenceFrame};
use qtty::{length::Kilometers, unit::Kilogram, KmPerSeconds, Per, Quantity, Second};
use tempoch::ContinuousScale;

/// Signed kg/s, negative for consumption.
pub type MassRate = Quantity<Per<Kilogram, qtty::unit::Second>>;
/// Total or dry mass in kilograms.
pub type Kg = Quantity<Kilogram>;
pub use crate::force::Force;

/// Strictly positive total mass with an optional inclusive dry floor.
#[derive(Clone, Copy, Debug)]
pub struct Mass {
    total: Kg,
    dry: Option<Kg>,
}
impl Mass {
    /// An exact dry endpoint is valid. Crossing it fails, without clamping.
    pub fn new(total: Kg, dry: Option<Kg>) -> Result<Self, Error> {
        if !total.is_finite()
            || total <= Kg::zero()
            || dry.is_some_and(|m| !m.is_finite() || m < Kg::zero() || m > total)
        {
            return Err(Error::InvalidParameter {
                reason: "invalid mass or propellant exhausted",
            });
        }
        Ok(Self { total, dry })
    }
    /// Current total mass.
    pub fn total(self) -> Kg {
        self.total
    }
    /// Inclusive floor if supplied.
    pub fn dry(self) -> Option<Kg> {
        self.dry
    }
    /// Exact constant-rate segment. Split discontinuities before advancing.
    pub fn advance(self, rate: MassRate, dt: Second) -> Result<Self, Error> {
        Self::new(self.total + rate * dt, self.dry)
    }
    /// Convert N/kg into km/s² and add independent acceleration.
    pub fn acceleration<F: ReferenceFrame>(
        self,
        force: Force<F>,
        base: Acceleration<F>,
    ) -> Result<Acceleration<F>, Error> {
        let a = base
            + force
                .div_quantity(self.total)
                .to_unit::<qtty::KmPerSecondSquared>();
        if !a.is_finite() {
            return Err(Error::NonFiniteValue {
                context: "net acceleration",
            });
        }
        Ok(a)
    }
}

/// A mechanical sample with total mass evaluated at the same epoch.
pub struct MassiveState<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> {
    /// Translation in km and km/s.
    pub motion: DynamicsState<S, C, F>,
    /// Current mass and bounds.
    pub mass: Mass,
}
/// Instantaneous derivative for variable-mass integrator adapters.
pub struct Derivative<F: ReferenceFrame> {
    /// Velocity and acceleration.
    pub motion: StateDerivative<F>,
    /// Total signed flow.
    pub rate: MassRate,
}
impl<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> MassiveState<S, C, F> {
    /// Fail at depletion for a continuing forward burn. Re-evaluate the mass
    /// bound on each proposed stage using [Mass::new] or [Mass::advance].
    pub fn derivative(
        &self,
        base: Acceleration<F>,
        force: Force<F>,
        rate: MassRate,
    ) -> Result<Derivative<F>, Error> {
        if !self.motion.is_finite()
            || !rate.is_finite()
            || (rate < MassRate::zero() && self.mass.dry() == Some(self.mass.total()))
        {
            return Err(Error::InvalidParameter {
                reason: "invalid state, flow or depleted tank",
            });
        }
        Ok(Derivative {
            motion: StateDerivative::try_new(
                self.motion.velocity,
                self.mass.acceleration(force, base)?,
            )?,
            rate,
        })
    }
}

/// Maximum absolute component error normalized by positive scales
/// (km, km/s, kg). Supply infinity norms for position and velocity.
pub fn error_norm(
    error: (Kilometers, KmPerSeconds, Kg),
    scale: (Kilometers, KmPerSeconds, Kg),
) -> Result<f64, Error> {
    if scale.0 <= Kilometers::zero()
        || scale.1 <= KmPerSeconds::zero()
        || scale.2 <= Kg::zero()
        || !scale.0.is_finite()
        || !scale.1.is_finite()
        || !scale.2.is_finite()
    {
        return Err(Error::InvalidTolerance {
            context: "mechanical error scales",
        });
    }
    let ratios = [error.0 / scale.0, error.1 / scale.1, error.2 / scale.2];
    if ratios.iter().any(|r| !r.is_finite()) {
        return Err(Error::InvalidTolerance {
            context: "mechanical error scales",
        });
    }
    Ok(ratios
        .into_iter()
        .map(Quantity::abs)
        .fold(Quantity::zero(), Quantity::max)
        .value())
}

/// Positive effective exhaust speed for the ideal rocket model.
#[derive(Clone, Copy, Debug)]
pub struct Exhaust(qtty::velocity::Velocity<qtty::unit::Meter, qtty::unit::Second>);
impl Exhaust {
    /// Multiply explicit reference gravity in m/s² by specific impulse in s.
    pub fn new(
        isp: Second,
        gravity: qtty::acceleration::MetersPerSecondSquared,
    ) -> Result<Self, Error> {
        let speed = (gravity * isp).to::<Per<qtty::unit::Meter, qtty::unit::Second>>();
        if isp <= Second::zero() || !speed.is_finite() || speed <= Quantity::zero() {
            return Err(Error::InvalidParameter {
                reason: "expected positive finite Isp and reference gravity",
            });
        }
        Ok(Self(speed))
    }
    /// Effective speed in m/s.
    pub fn speed(self) -> Quantity<Per<qtty::unit::Meter, qtty::unit::Second>> {
        self.0
    }
}
