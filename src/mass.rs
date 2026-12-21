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
use affn::{cartesian::Vector, centers::ReferenceCenter, frames::ReferenceFrame};
use qtty::{
    length::Kilometers,
    unit::{Kilogram, Newton},
    KmPerSeconds, Per, Quantity, Second,
};
use tempoch::ContinuousScale;

/// Signed kg/s, negative for consumption.
pub type MassRate = Quantity<Per<Kilogram, qtty::unit::Second>>;
/// Total or dry mass in kilograms.
pub type Kg = Quantity<Kilogram>;
/// Applied force in newtons in frame F.
pub type Force<F> = Vector<F, Newton>;

/// Strictly positive total mass with an optional inclusive dry floor.
#[derive(Clone, Copy, Debug)]
pub struct Mass {
    total: Kg,
    dry: Option<Kg>,
}
impl Mass {
    /// An exact dry endpoint is valid. Crossing it fails, without clamping.
    pub fn new(total: Kg, dry: Option<Kg>) -> Result<Self, Error> {
        if !total.value().is_finite()
            || total.value() <= 0.
            || dry.is_some_and(|m| !m.value().is_finite() || m.value() < 0. || m > total)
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
        Self::new(
            Kg::new(self.total.value() + rate.value() * dt.value()),
            self.dry,
        )
    }
    /// Convert N/kg into km/s² and add independent acceleration.
    pub fn acceleration<F: ReferenceFrame>(
        self,
        force: Force<F>,
        base: Acceleration<F>,
    ) -> Result<Acceleration<F>, Error> {
        let mut a = *base.as_array();
        for (x, f) in a.iter_mut().zip(force.as_array()) {
            *x = Quantity::new(x.value() + f.value() / self.total.value() / 1000.);
            if !x.value().is_finite() {
                return Err(Error::NonFiniteValue {
                    context: "net acceleration",
                });
            }
        }
        Ok(Acceleration::from_array(a))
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
            || !rate.value().is_finite()
            || (rate.value() < 0. && self.mass.dry() == Some(self.mass.total()))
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
    let mut norm = 0.0_f64;
    for (x, s) in [
        (error.0.value(), scale.0.value()),
        (error.1.value(), scale.1.value()),
        (error.2.value(), scale.2.value()),
    ] {
        let r = (x / s).abs();
        if s <= 0. || !s.is_finite() || !r.is_finite() {
            return Err(Error::InvalidTolerance {
                context: "mechanical error scales",
            });
        }
        norm = norm.max(r);
    }
    Ok(norm)
}

/// Positive effective exhaust speed for the ideal rocket model.
#[derive(Clone, Copy, Debug)]
pub struct Exhaust(qtty::Quantity<qtty::Per<qtty::unit::Meter, qtty::unit::Second>>);
impl Exhaust {
    /// Multiply explicit reference gravity in m/s² by specific impulse in s.
    pub fn new(
        isp: Second,
        gravity: qtty::acceleration::MetersPerSecondSquared,
    ) -> Result<Self, Error> {
        let speed = isp.value() * gravity.value();
        if isp.value() <= 0. || !speed.is_finite() || speed <= 0. {
            return Err(Error::InvalidParameter {
                reason: "expected positive finite Isp and reference gravity",
            });
        }
        Ok(Self(Quantity::new(speed)))
    }
    /// Effective speed in m/s.
    pub fn speed(self) -> Quantity<Per<qtty::unit::Meter, qtty::unit::Second>> {
        self.0
    }
}
