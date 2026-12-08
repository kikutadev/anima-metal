// ER-SDE solver for rectified-flow sigma, with a separate deterministic noise stream.
// Coefficients use f64; latent/history arithmetic is f32 in Metal.
pub fn sigmas(steps: usize) -> Vec<f32> {
    let mut s = super::simple_sigmas(steps);
    s[0] = 3.0 * 0.9999f32 / (1.0 + 2.0 * 0.9999f32);
    s
}
pub fn coefficients(sigmas: &[f32], i: usize) -> [f32; 8] {
    let s = sigmas[i] as f64;
    let t = sigmas[i + 1] as f64;
    if t == 0.0 {
        return [s as f32, 0., 1., 0., 0., 0., 0., 0.];
    }
    let ls = s / (1. - s);
    let lt = t / (1. - t);
    let scale = |x: f64| x * (x.powf(0.3).exp() + 10.);
    let r = scale(lt) / scale(ls);
    let at = 1. - t;
    let mut c = [
        s as f32,
        (at / (1. - s) * r) as f32,
        (at * (1. - r)) as f32,
        0.,
        0.,
        0.,
        0.,
        (at * (lt * lt - ls * ls * r * r).max(0.).sqrt()) as f32,
    ];
    if i >= 1 {
        let prev = sigmas[i - 1] as f64;
        let lp = prev / (1. - prev);
        let dt = lt - ls;
        let step = -dt / 200.;
        let (mut integ, mut integ_u) = (0., 0.);
        for j in 0..200 {
            let x = lt + j as f64 * step;
            integ += 1. / scale(x);
            integ_u += (x - ls) / scale(x);
        }
        c[3] = (1. / (ls - lp)) as f32;
        c[4] = (at * (dt + integ * step * scale(lt))) as f32;
        if i >= 2 {
            let prev2 = sigmas[i - 2] as f64;
            let lp2 = prev2 / (1. - prev2);
            c[5] = (2. / (ls - lp2)) as f32;
            c[6] = (at * (dt * dt / 2. + integ_u * step * scale(lt))) as f32;
        }
    }
    c
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coefficients_finite() {
        for steps in [1, 4, 8, 100] {
            let s = sigmas(steps);
            assert!(s[0] < 1.);
            for i in 0..steps {
                assert!(coefficients(&s, i).iter().all(|v| v.is_finite()));
            }
            assert_eq!(coefficients(&s, steps - 1)[2], 1.);
        }
    }
}
