// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Instantaneous perturbations, without averaging or named-body constants.
//! For central harmonics use [crate::gravity::GravityFieldProvider] with
//! fully normalized Stokes coefficients and body-fixed km coordinates.
//! Rotate the resulting free acceleration back at the evaluation epoch.
//! Point perturbers use differential gravity relative to the state center.
//! The direct difference loses relative accuracy for tiny tidal terms.
//! Drag and radiation are incident momentum fluxes in Pa. Environment
//! data (including shadow geometry) must be evaluated at the stage epoch.
use crate::Epoch as Time;
use crate::{
    force::{along, Force},
    state::{Acceleration, Position, Velocity},
    AccelerationModel, DynamicsState, PrincipiaError as Error,
};
use affn::{cartesian::Direction, centers::ReferenceCenter, frames::ReferenceFrame};
use qtty::{
    area::SquareMeters, density::KilogramsPerCubicMeter, pressure::Pascals, DragCoefficient,
    GravitationalParameter, SrpCoefficient,
};
use tempoch::ContinuousScale;

/// Position relative to the same origin in km, and sample epoch.
pub struct Source<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> {
    /// Actual epoch.
    pub epoch: Time<S>,
    /// Perturber position.
    pub position: Position<C, F>,
}
/// External ephemeris supplied as the model context. μ is in km³/s².
pub struct ThirdBody(pub GravitationalParameter);
impl<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame, P> AccelerationModel<P, S, C, F>
    for ThirdBody
where
    P: Fn(Time<S>) -> Result<Source<S, C, F>, Error>,
    C::Params: PartialEq,
{
    fn name(&self) -> &'static str {
        "third_body"
    }
    fn acceleration(
        &self,
        state: &DynamicsState<S, C, F>,
        provider: &P,
    ) -> Result<Acceleration<F>, Error> {
        let sample = provider(state.epoch)?;
        if sample.epoch != state.epoch
            || !self.0.is_finite()
            || self.0 <= GravitationalParameter::zero()
        {
            return Err(Error::InvalidParameter {
                reason: "incompatible third-body epoch or gravity",
            });
        }
        let separation =
            sample
                .position
                .checked_sub(&state.position)
                .map_err(|_| Error::InvalidParameter {
                    reason: "incompatible third-body center",
                })?;
        let field = |r: affn::cartesian::Displacement<F, qtty::unit::Kilometer>| {
            let d = r.magnitude();
            if d <= qtty::length::Kilometers::zero() || !d.is_finite() {
                return Err(Error::DegenerateGeometry {
                    reason: "singular third-body separation",
                });
            }
            let strength = (self.0 / d / d).to::<qtty::KmPerSecondSquared>();
            Ok(Acceleration::<F>::from_array(
                r.as_array().map(|x| strength * (x / d)),
            ))
        };
        let origin_to_source =
            affn::cartesian::Displacement::from_array(*sample.position.as_array());
        let acceleration = field(separation)? - field(origin_to_source)?;
        if !acceleration.is_finite() {
            return Err(Error::NonFiniteValue {
                context: "third-body acceleration",
            });
        }
        Ok(acceleration)
    }
}

/// Pressure after scalar material response. No transverse lift or specular
/// component. Supply environment through [Environment] or explicit samples.
#[derive(Clone, Copy, Debug)]
pub struct Incident<F: ReferenceFrame> {
    source: Direction<F>,
    pressure: Pascals,
}
/// Caller-owned environment. Compute relative winds, illumination and
/// material response using the supplied stage state or return an error.
pub trait Environment<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame> {
    /// None denotes a zero flux with no defined direction (e.g. zero flow).
    fn incident(&self, state: &DynamicsState<S, C, F>) -> Result<Option<Incident<F>>, Error>;
}
fn valid<U: qtty::Unit>(x: qtty::Quantity<U>) -> Result<(), Error> {
    if x.is_finite() && x >= qtty::Quantity::zero() {
        Ok(())
    } else {
        Err(Error::InvalidParameter {
            reason: "expected nonnegative finite load parameter",
        })
    }
}
impl<F: ReferenceFrame> Incident<F> {
    /// Drag opposite spacecraft minus medium velocity (km/s).
    /// Dynamic pressure = ρ |v|²/2 using SI density and m/s.
    pub fn drag(
        relative: Velocity<F>,
        density: KilogramsPerCubicMeter,
        cd: DragCoefficient,
    ) -> Result<Option<Self>, Error> {
        valid(density)?;
        let cd = qtty::dimensionless::Ratios::new(cd.value());
        valid(cd)?;
        let speed = relative.magnitude();
        valid(speed)?;
        if speed == qtty::Quantity::zero() {
            return Ok(None);
        }
        // Affn accepts scalar direction components. Remove units only after
        // forming dimensionless ratios in the original velocity frame.
        let source =
            Direction::from_array((relative / speed).as_array().map(qtty::Quantity::value))
                .map_err(|_| Error::DegenerateGeometry {
                    reason: "invalid wind",
                })?;
        let speed = speed.to::<qtty::Per<qtty::unit::Meter, qtty::unit::Second>>();
        let p = (density * 0.5 * speed * speed * cd).to::<qtty::unit::Pascal>();
        valid(p)?;
        Ok(Some(Self {
            source,
            pressure: p,
        }))
    }
    /// Radiation pressure away from the source. Exposure is the externally
    /// computed unocculted fraction `[0,1]`, independent of facet visibility.
    pub fn radiation(
        source: Direction<F>,
        flux: Pascals,
        cr: SrpCoefficient,
        exposure: f64,
    ) -> Result<Self, Error> {
        valid(flux)?;
        let cr = qtty::dimensionless::Ratios::new(cr.value());
        valid(cr)?;
        if !(0. ..=1.).contains(&exposure) {
            return Err(Error::InvalidParameter {
                reason: "invalid illumination fraction",
            });
        }
        let p = flux * exposure * cr;
        valid(p)?;
        Ok(Self {
            source,
            pressure: p,
        })
    }
    /// Express this incident flux in another frame at the same epoch.
    /// Pressure is scalar. Only the source direction rotates.
    pub fn in_frame<B: ReferenceFrame>(
        self,
        map: affn::transform::BasisChange<F, B>,
    ) -> Incident<B> {
        Incident {
            source: map.apply_direction(self.source),
            pressure: self.pressure,
        }
    }
    /// Unit direction toward the source, used for projection.
    pub fn toward_source(self) -> Direction<F> {
        self.source
    }
    /// Resultant in newtons away from the source.
    pub fn force(self, projected: SquareMeters) -> Result<Force<F>, Error> {
        valid(projected)?;
        along(self.source, -(self.pressure * projected).to())
    }
}

/// Constant projected-area adapter for existing translational propagators.
/// For a changing mass use [Incident::force] with the current stage mass.
pub struct Projected {
    /// Orientation-independent cross section in m².
    pub area: SquareMeters,
    /// Fixed mass for this model.
    pub mass: crate::mass::Mass,
}
impl<S: ContinuousScale, C: ReferenceCenter, F: ReferenceFrame, E: Environment<S, C, F>>
    AccelerationModel<E, S, C, F> for Projected
{
    fn name(&self) -> &'static str {
        "projected_pressure"
    }
    fn acceleration(
        &self,
        state: &DynamicsState<S, C, F>,
        environment: &E,
    ) -> Result<Acceleration<F>, Error> {
        valid(self.area)?;
        let zero = Acceleration::new(0., 0., 0.);
        match environment.incident(state)? {
            Some(incident) => self.mass.acceleration(incident.force(self.area)?, zero),
            None => Ok(zero),
        }
    }
}
