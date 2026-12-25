// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
use crate::common::{Body, Space};
use affn::{transform::BasisChange, Rotation3};
use principia::frames::{AttitudeProvider, OrientationSample};
use principia::Epoch as Time;
use tempoch::TT;
pub(crate) struct QuarterTurn(pub(crate) Time<TT>);
impl AttitudeProvider<Body, Space, TT> for QuarterTurn {
    type Error = ();
    fn orientation(&self, _: Time<TT>) -> Result<OrientationSample<Body, Space, TT>, ()> {
        Ok(OrientationSample {
            epoch: self.0,
            body_to_inertial: BasisChange::new(
                Rotation3::try_from_matrix([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]).unwrap(),
            ),
        })
    }
}
