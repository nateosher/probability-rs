use crate::dist::{Continuous, DistError, Distribution, Moments};
use crate::rng::RngCore;

/// Pareto (Type I) distribution on `[x_m, ∞)`.
///
/// Equivalent to `scipy.stats.pareto(b = alpha, scale = x_m)`: a power-law
/// distribution whose density falls off as `x ** -(alpha + 1)` above the scale.
///
/// All functions are closed form. The mean is defined only for `alpha > 1`, the
/// variance for `alpha > 2`, the skewness for `alpha > 3`, and the excess kurtosis
/// for `alpha > 4`; outside those ranges the corresponding moment returns `NaN`,
/// matching scipy's convention for undefined moments.
#[derive(Debug, Clone, Copy)]
pub struct Pareto {
    alpha: f64,
    x_m: f64,
}

impl Pareto {
    /// Build a Pareto distribution with shape `alpha > 0` and scale `x_m > 0`.
    pub fn new(alpha: f64, x_m: f64) -> Result<Self, DistError> {
        if !(alpha > 0.0 && x_m > 0.0 && alpha.is_finite() && x_m.is_finite()) {
            return Err(DistError::InvalidParameter);
        }
        Ok(Self { alpha, x_m })
    }

    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    #[inline]
    pub fn x_m(&self) -> f64 {
        self.x_m
    }
}

impl Distribution for Pareto {
    type Value = f64;

    fn cdf(&self, x: f64) -> f64 {
        if x < self.x_m {
            0.0
        } else {
            1.0 - (self.x_m / x).powf(self.alpha)
        }
    }

    fn in_support(&self, x: f64) -> bool {
        x >= self.x_m && x.is_finite()
    }

    fn sample<R: RngCore>(&self, rng: &mut R) -> f64 {
        self.inv_cdf(rng.next_f64())
    }
}

impl Continuous for Pareto {
    fn pdf(&self, x: f64) -> f64 {
        if !self.in_support(x) {
            0.0
        } else {
            let a = self.alpha;
            let x_m = self.x_m;
            a * x_m.powf(a) / x.powf(a + 1.0)
        }
    }

    fn inv_cdf(&self, p: f64) -> f64 {
        debug_assert!(p > 0.0 && p < 1.0);
        self.x_m / (1.0 - p).powf(1.0 / self.alpha)
    }
}

impl Moments for Pareto {
    fn mean(&self) -> f64 {
        if self.alpha > 1.0 {
            self.alpha * self.x_m / (self.alpha - 1.0)
        } else {
            f64::NAN
        }
    }

    fn variance(&self) -> f64 {
        if self.alpha > 2.0 {
            let a = self.alpha;
            a * self.x_m * self.x_m / ((a - 1.0) * (a - 1.0) * (a - 2.0))
        } else {
            f64::NAN
        }
    }

    fn skewness(&self) -> f64 {
        if self.alpha > 3.0 {
            let a = self.alpha;
            2.0 * (a + 1.0) / (a - 3.0) * ((a - 2.0) / a).sqrt()
        } else {
            f64::NAN
        }
    }

    fn kurtosis(&self) -> f64 {
        if self.alpha > 4.0 {
            let a = self.alpha;
            6.0 * (a * a * a + a * a - 6.0 * a - 2.0) / (a * (a - 4.0) * (a - 3.0))
        } else {
            f64::NAN
        }
    }

    fn entropy(&self) -> f64 {
        // Differential entropy: ln(x_m / alpha) + 1 + 1/alpha.
        (self.x_m / self.alpha).ln() + 1.0 + 1.0 / self.alpha
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construction_rejects_invalid() {
        assert!(Pareto::new(0.0, 1.0).is_err());
        assert!(Pareto::new(-1.0, 1.0).is_err());
        assert!(Pareto::new(2.0, 0.0).is_err());
        assert!(Pareto::new(2.0, 1.0).is_ok());
    }

    #[test]
    fn pdf_cdf_basic() {
        let d = Pareto::new(2.0, 1.0).unwrap();
        // pdf at the scale equals the shape.
        assert!((d.pdf(1.0) - 2.0).abs() < 1e-12);
        // cdf at 2 is 1 - (1/2)^2 = 0.75.
        assert!((d.cdf(2.0) - 0.75).abs() < 1e-12);
        // Zero density below the scale.
        assert_eq!(d.pdf(0.5), 0.0);
        assert_eq!(d.cdf(0.5), 0.0);
    }

    #[test]
    fn inverse_cdf_round_trips() {
        let d = Pareto::new(3.0, 1.5).unwrap();
        for p in [0.01, 0.1, 0.25, 0.5, 0.9, 0.99] {
            let x = d.inv_cdf(p);
            assert!((d.cdf(x) - p).abs() < 1e-12, "p={p}, cdf={}", d.cdf(x));
        }
    }

    #[test]
    fn moments_defined() {
        let d = Pareto::new(3.0, 1.5).unwrap();
        assert!((d.mean() - 2.25).abs() < 1e-12);
        assert!((d.variance() - 1.6875).abs() < 1e-12);
        // Skewness for alpha=3 is undefined (NaN); kurtosis undefined.
        assert!(d.skewness().is_nan());
        assert!(d.kurtosis().is_nan());
    }

    #[test]
    fn moments_higher() {
        // alpha = 4: mean = 4/3, var = 4/((3^2)*2) = 2/9,
        // skewness = 2*(alpha+1)/(alpha-3) * sqrt((alpha-2)/alpha) = 10 * sqrt(1/2) ≈ 7.0711.
        // (Excess kurtosis is undefined for alpha = 4, so it is NaN here.)
        let d = Pareto::new(4.0, 1.0).unwrap();
        assert!((d.mean() - 4.0 / 3.0).abs() < 1e-12);
        assert!((d.variance() - 2.0 / 9.0).abs() < 1e-12);
        assert!((d.skewness() - 10.0 * 2.0f64.sqrt() / 2.0).abs() < 1e-10);
        assert!(d.kurtosis().is_nan());
    }

    #[test]
    fn kurtosis_defined_above_four() {
        // alpha = 5: excess kurtosis = 6*(a^3+a^2-6a-2)/(a(a-4)(a-3))
        //        = 6*(125+25-30-2)/(5*1*2) = 708/10 = 70.8.
        let d = Pareto::new(5.0, 1.0).unwrap();
        assert!((d.kurtosis() - 70.8).abs() < 1e-9, "kurt={}", d.kurtosis());
        // Skewness for alpha = 5: 2*6/2 * sqrt(3/5) = 6*sqrt(0.6) ≈ 4.6476.
        assert!((d.skewness() - 6.0 * (3.0f64 / 5.0).sqrt()).abs() < 1e-10);
    }

    #[test]
    fn entropy_defined() {
        let d = Pareto::new(2.0, 1.0).unwrap();
        // ln(1/2) + 1 + 1/2 = -ln2 + 1.5 ≈ 0.80685.
        assert!((d.entropy() - (2.0f64.ln().neg() + 1.5)).abs() < 1e-12);
    }
}
