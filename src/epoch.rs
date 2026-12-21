// SPDX-License-Identifier: AGPL-3.0-only
//! Continuous epochs. Keep the full Tempoch API when allocation is available.
use crate::error::PrincipiaError;
use qtty::Second;
use tempoch::ContinuousScale;
#[cfg(feature = "alloc")]
pub use tempoch::Time as Epoch;

/// Allocation-free split seconds from JD 2451545.0 on scale S.
#[cfg(not(feature = "alloc"))]
#[derive(Clone, Copy, Debug)]
pub struct Epoch<S: ContinuousScale>(pub tempoch::portable::Coordinate<S>);

const INVALID: PrincipiaError = PrincipiaError::NonFiniteValue { context: "epoch" };

#[cfg(not(feature = "alloc"))]
mod portable {
    use super::*;
    impl<S: ContinuousScale> Epoch<S> {
        /// Construct a coordinate on S without any time-scale conversion.
        pub fn from_raw_j2000_seconds(seconds: Second) -> Result<Self, PrincipiaError> {
            tempoch::portable::Coordinate::new(seconds)
                .map(Self)
                .map_err(|_| INVALID)
        }
        /// High and low parts in seconds from J2000.
        pub fn raw_seconds_pair(self) -> (Second, Second) {
            self.0.raw_seconds_pair()
        }
    }
    impl<S: ContinuousScale> core::ops::Sub for Epoch<S> {
        type Output = Second;
        fn sub(self, rhs: Self) -> Second {
            let (a, b) = self.raw_seconds_pair();
            let (c, d) = rhs.raw_seconds_pair();
            (a - c) + (b - d)
        }
    }
    impl<S: ContinuousScale> PartialEq for Epoch<S> {
        fn eq(&self, rhs: &Self) -> bool {
            *self - *rhs == Second::zero()
        }
    }
    impl<S: ContinuousScale> PartialOrd for Epoch<S> {
        fn partial_cmp(&self, rhs: &Self) -> Option<core::cmp::Ordering> {
            (*self - *rhs).partial_cmp(&Second::zero())
        }
    }
}

/// Shift a continuous epoch, rejecting nonfinite results on every profile.
pub fn shift<S: ContinuousScale>(t: Epoch<S>, dt: Second) -> Result<Epoch<S>, PrincipiaError> {
    #[cfg(feature = "alloc")]
    {
        let end = t + dt;
        let (hi, lo) = end.raw_seconds_pair();
        if hi.value().is_finite() && lo.value().is_finite() {
            Ok(end)
        } else {
            Err(INVALID)
        }
    }
    #[cfg(not(feature = "alloc"))]
    t.0.shifted_by(dt).map(Epoch).map_err(|_| INVALID)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempoch::TT;
    #[test]
    fn split_epoch_preserves_sub_ulp_steps() {
        let start = Epoch::<TT>::from_raw_j2000_seconds(Second::new(1e9)).unwrap();
        let delta = Second::new(1.0 / 1_073_741_824.);
        let end = shift(start, delta).unwrap();
        assert!(end > start);
        assert_eq!(end - start, delta);
        assert_eq!(shift(end, -delta).unwrap(), start);
        assert!(shift(start, Second::new(f64::NAN)).is_err());
    }
}
