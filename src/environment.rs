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
use crate::{
    mass::Force,
    state::{Acceleration, Position, Velocity},
    AccelerationModel, DynamicsState, PrincipiaError as Error,
};
use affn::{cartesian::Direction, centers::ReferenceCenter, frames::ReferenceFrame};
#[cfg(not(feature = "std"))]
use qtty::Real;
use qtty::{
    area::SquareMeters, density::KilogramsPerCubicMeter, pressure::Pascals, DragCoefficient,
    GravitationalParameter, SrpCoefficient,
};
use tempoch::{ContinuousScale, Time};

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
            || sample.position.center_params() != state.position.center_params()
            || !self.0.value().is_finite()
            || self.0.value() <= 0.
        {
            return Err(Error::InvalidParameter {
                reason: "incompatible third-body epoch, center or gravity",
            });
        }
        let field = |r: [f64; 3]| {
            let d = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            if d <= 0. || !d.is_finite() {
                return Err(Error::DegenerateGeometry {
                    reason: "singular third-body separation",
                });
            }
            Ok(r.map(|x| self.0.value() / d / d * (x / d)))
        };
        let q = sample.position.as_array().map(|x| x.value());
        let r = state.position.as_array().map(|x| x.value());
        let direct = field(core::array::from_fn(|i| q[i] - r[i]))?;
        let origin = field(q)?;
        let [x, y, z]: [f64; 3] = core::array::from_fn(|i| direct[i] - origin[i]);
        if ![x, y, z].iter().all(|v| v.is_finite()) {
            return Err(Error::NonFiniteValue {
                context: "third-body acceleration",
            });
        }
        Ok(Acceleration::new(x, y, z))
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
fn valid(x: f64) -> Result<(), Error> {
    if x.is_finite() && x >= 0. {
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
        valid(density.value())?;
        valid(cd.value())?;
        let speed = relative.magnitude().value() * 1000.;
        valid(speed)?;
        if speed == 0. {
            return Ok(None);
        }
        let source =
            Direction::from_array(relative.as_array().map(|x| x.value())).map_err(|_| {
                Error::DegenerateGeometry {
                    reason: "invalid wind",
                }
            })?;
        let p = 0.5 * density.value() * speed * speed * cd.value();
        valid(p)?;
        Ok(Some(Self {
            source,
            pressure: Pascals::new(p),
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
        valid(flux.value())?;
        valid(cr.value())?;
        if !(0. ..=1.).contains(&exposure) {
            return Err(Error::InvalidParameter {
                reason: "invalid illumination fraction",
            });
        }
        let p = flux.value() * exposure * cr.value();
        valid(p)?;
        Ok(Self {
            source,
            pressure: Pascals::new(p),
        })
    }
    /// Unit direction toward the source, used for projection.
    pub fn toward_source(self) -> Direction<F> {
        self.source
    }
    /// Resultant in newtons away from the source.
    pub fn force(self, projected: SquareMeters) -> Result<Force<F>, Error> {
        valid(projected.value())?;
        let magnitude = self.pressure.value() * projected.value();
        valid(magnitude)?;
        let [x, y, z] = self.source.as_array().map(|v| -v * magnitude);
        Ok(Force::new(x, y, z))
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
        valid(self.area.value())?;
        let zero = Acceleration::new(0., 0., 0.);
        match environment.incident(state)? {
            Some(incident) => self.mass.acceleration(incident.force(self.area)?, zero),
            None => Ok(zero),
        }
    }
}
