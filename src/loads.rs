// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Attitude-dependent free-molecular drag in the scalar drag approximation
//! and direct solar pressure. Evaluate each source independently. The
//! scalar C_D or C_R multiplies projected area. No lift, specular reflection,
//! thermal recoil, mutual shadowing or secondary rays. Supply eclipse fraction
//! to [Incident::radiation] and per-facet blocking separately.
use crate::{
    environment::Incident,
    frames::{AttitudeProvider, InertialFrame},
    surface::{orientation, Surface, Visibility, Wrench},
    PrincipiaError as Error,
};
use affn::frames::ReferenceFrame;
use tempoch::{ContinuousScale, Time};

/// Evaluate the caller's incident pressure at the same epoch as attitude.
/// Each facet receives the same material coefficient in this call. Group
/// by material and sum wrenches for heterogeneous surfaces. Output force
/// and torque are expressed in body axes about the center of mass.
pub fn evaluate<B: ReferenceFrame, F: InertialFrame, S: ContinuousScale>(
    epoch: Time<S>,
    attitude: &impl AttitudeProvider<B, F, S>,
    environment: impl FnOnce(Time<S>) -> Result<Option<Incident<F>>, Error>,
    facets: &[(Surface<B>, Visibility)],
) -> Result<Wrench<B>, Error> {
    let map = orientation(epoch, attitude)?.inverse();
    let Some(load) = environment(epoch)? else {
        return Ok(Wrench::zero());
    };
    let source = map.apply_direction(load.toward_source());
    let mut total = Wrench::zero();
    for &(panel, visible) in facets {
        let area = panel.projected(source, visible);
        let force = map
            .apply_vector(load.force(area)?)
            .map_err(|_| Error::NonFiniteValue {
                context: "body force",
            })?;
        total = total.combine(panel.apply(force)?)?;
    }
    Ok(total)
}
