//! Small solvers for a handful of unknowns.

/// The minimum of a function that has one in `[a, b]`, to within `tol`, or as near as two numbers can lie together.
pub fn golden_min(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    const G: f64 = 0.618_033_988_749_894_9;
    let (mut c, mut d) = (b - G * (b - a), a + G * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    // Far from zero numbers lie so wide apart that the interval stops shrinking before it is as short as was asked.
    while (b - a).abs() > tol && c != a && d != b && c != d {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - G * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + G * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Gaussian elimination with partial pivoting. None if the matrix is singular.
fn solve_linear(a: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let n = y.len();
    let mut m: Vec<Vec<f64>> = a.iter().zip(y).map(|(row, &v)| [row.as_slice(), &[v]].concat()).collect();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[p][c].abs() < 1e-300 {
            return None;
        }
        m.swap(c, p);
        for i in c + 1..n {
            let f = m[i][c] / m[c][c];
            for j in c..=n {
                m[i][j] -= f * m[c][j];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let tail: f64 = (i + 1..n).map(|j| m[i][j] * x[j]).sum();
        x[i] = (m[i][n] - tail) / m[i][i];
    }
    Some(x)
}

fn size(f: &[f64]) -> f64 {
    f.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The step `du` with `jac du = y`. With more unknowns than equations it is the smallest there is, with fewer the one
/// that comes nearest.
fn step_for(jac: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let (m, n) = (jac.len(), jac.first()?.len());
    if m == n {
        return solve_linear(jac, y);
    }
    // Products of rows, or of columns: whichever are fewer.
    let square = |k: usize, along: usize, at: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
        (0..k).map(|i| (0..k).map(|l| (0..along).map(|j| at(i, j) * at(l, j)).sum()).collect()).collect()
    };
    if m < n {
        // du = J' (J J')^-1 y
        let z = solve_linear(&square(m, n, &|i, j| jac[i][j]), y)?;
        return Some((0..n).map(|j| (0..m).map(|i| jac[i][j] * z[i]).sum()).collect());
    }
    // du = (J' J)^-1 J' y
    let down: Vec<f64> = (0..n).map(|j| (0..m).map(|i| jac[i][j] * y[i]).sum()).collect();
    solve_linear(&square(n, m, &|j, i| jac[i][j]), &down)
}

/// Drives `f(u)` to zero, taking at each turn the smallest change in `u` that does it to first order (or, with more
/// equations than unknowns, the one that comes nearest) and halving a step that makes things worse. `f` may refuse a
/// point with None. Returns the best `u` and `f(u)` there.
pub fn newton(
    mut f: impl FnMut(&[f64]) -> Option<Vec<f64>>,
    start: &[f64],
    steps: &[f64],
    tol: f64,
    max_iter: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut u = start.to_vec();
    let mut now = f(&u)?;
    for _ in 0..max_iter {
        if size(&now) <= tol {
            break;
        }
        // Slopes by a small step forward, or backward where forward is refused.
        let (m, n) = (now.len(), u.len());
        let mut jac = vec![vec![0.0; n]; m];
        for j in 0..n {
            let probe = [steps[j], -steps[j]].into_iter().find_map(|h| {
                let mut up = u.clone();
                up[j] += h;
                f(&up).map(|v| (h, v))
            });
            let Some((h, v)) = probe else { return Some((u, now)) };
            for i in 0..m {
                jac[i][j] = (v[i] - now[i]) / h;
            }
        }
        let minus: Vec<f64> = now.iter().map(|x| -x).collect();
        let Some(du) = step_for(&jac, &minus) else { break };
        let before = size(&now);
        let mut lam = 1.0;
        let mut moved = false;
        for _ in 0..10 {
            let next: Vec<f64> = u.iter().zip(&du).map(|(a, d)| a + lam * d).collect();
            if let Some(v) = f(&next)
                && size(&v) < before
            {
                (u, now, moved) = (next, v, true);
                break;
            }
            lam *= 0.5;
        }
        if !moved {
            break;
        }
    }
    Some((u, now))
}

/// Minimises `f` over a few variables from `start`, with a first simplex of sides `steps`.
pub fn nelder_mead(mut f: impl FnMut(&[f64]) -> f64, start: &[f64], steps: &[f64], max_eval: usize) -> (Vec<f64>, f64) {
    let n = start.len();
    let mut pts: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    pts.push((start.to_vec(), f(start)));
    for i in 0..n {
        let mut p = start.to_vec();
        p[i] += steps[i];
        let v = f(&p);
        pts.push((p, v));
    }
    let mut evals = n + 1;
    while evals < max_eval {
        pts.sort_by(|a, b| a.1.total_cmp(&b.1));
        let centre: Vec<f64> = (0..n).map(|j| pts[..n].iter().map(|p| p.0[j]).sum::<f64>() / n as f64).collect();
        let along =
            |k: f64, worst: &[f64]| -> Vec<f64> { centre.iter().zip(worst).map(|(c, w)| c + k * (c - w)).collect() };
        let worst = pts[n].0.clone();
        let far = along(1.0, &worst);
        let v = f(&far);
        evals += 1;
        if v < pts[0].1 {
            let further = along(2.0, &worst);
            let v2 = f(&further);
            evals += 1;
            pts[n] = if v2 < v { (further, v2) } else { (far, v) };
        } else if v < pts[n - 1].1 {
            pts[n] = (far, v);
        } else {
            let near = along(-0.5, &worst);
            let v = f(&near);
            evals += 1;
            if v < pts[n].1 {
                pts[n] = (near, v);
            } else {
                let best = pts[0].0.clone();
                for p in &mut pts[1..] {
                    for (x, b) in p.0.iter_mut().zip(&best) {
                        *x = b + 0.5 * (*x - b);
                    }
                    p.1 = f(&p.0);
                    evals += 1;
                }
            }
        }
    }
    pts.sort_by(|a, b| a.1.total_cmp(&b.1));
    pts.swap_remove(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solvers_find_what_they_should() {
        let x = golden_min(|x| (x - 2.0).powi(2), 0.0, 5.0, 1e-7);
        assert!((x - 2.0).abs() < 1e-6);
        let (u, f) =
            newton(|u| Some(vec![u[0] * u[0] + u[1] - 3.0, u[0] - u[1] + 1.0]), &[2.0, 0.5], &[1e-6, 1e-6], 1e-10, 30)
                .unwrap();
        assert!(size(&f) < 1e-10 && (u[0] - 1.0).abs() < 1e-6 && (u[1] - 2.0).abs() < 1e-6, "{u:?}");
        let (p, v) = nelder_mead(|p| (p[0] - 1.0).powi(2) + (p[1] + 2.0).powi(2), &[0.0, 0.0], &[0.5, 0.5], 300);
        assert!(v < 1e-8 && (p[0] - 1.0).abs() < 1e-3);
    }
}
