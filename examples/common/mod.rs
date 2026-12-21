// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Vallés Puig, Ramon
use affn::frames::ReferenceFrame;
use principia::frames::InertialFrame;
use principia::Epoch as Time;
use qtty::Second;
use tempoch::TT;
#[derive(Clone, Copy, Debug)]
pub(crate) struct Space;
impl ReferenceFrame for Space {
    fn frame_name() -> &'static str {
        "Space"
    }
}
impl InertialFrame for Space {}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Body;
impl ReferenceFrame for Body {
    fn frame_name() -> &'static str {
        "Body"
    }
}
pub(crate) fn epoch(t: f64) -> Time<TT> {
    Time::from_raw_j2000_seconds(Second::new(t)).unwrap()
}
