// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
//! Circular Earth orbit in an inertial frame at TT J2000.

use affn::centers::ReferenceCenter;
use affn::frames::ReferenceFrame;
use principia::{DynamicsState, PrincipiaError};
use qtty::unit::Kilometer;
use qtty::{dynamics::GM_EARTH, length::Kilometers, KmPerSecond, KmPerSeconds, Prod, Second};
use std::f64::consts::TAU;
use tempoch::{Time, TT};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Inertial;
impl ReferenceFrame for Inertial {
    fn frame_name() -> &'static str {
        "Inertial"
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Center;
impl ReferenceCenter for Center {
    type Params = ();

    fn center_name() -> &'static str {
        "Center"
    }
}

/// Start on +X with tangential velocity along +Y. The period is circumference / speed.
pub(crate) fn initial_state_and_period(
    radius: Kilometers,
) -> Result<(DynamicsState<TT, Center, Inertial>, Second), PrincipiaError> {
    let circular_speed = (GM_EARTH / radius)
        .to::<Prod<KmPerSecond, KmPerSecond>>()
        .sqrt();
    let initial = DynamicsState::try_new(
        Time::<TT>::from_raw_j2000_seconds(Second::new(0.0)).unwrap(),
        affn::cartesian::Position::<Center, Inertial, Kilometer>::from_array_origin([
            radius,
            Kilometers::zero(),
            Kilometers::zero(),
        ]),
        affn::cartesian::Velocity::<Inertial, KmPerSecond>::from_array([
            KmPerSeconds::zero(),
            circular_speed,
            KmPerSeconds::zero(),
        ]),
    )?;

    let period = (radius * TAU / circular_speed).to();
    Ok((initial, period))
}
